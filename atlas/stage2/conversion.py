"""Progressively replace retrieval and readout between binding architectures."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from safetensors.torch import save_model
import torch
from torch.nn import functional as F

from ..binding import MODELS, features
from ..mechanisms import counterfactuals, mlp_interventions, transformer_interventions
from .common import (DEFAULT_OUTPUT, DEFAULT_RUN, DIRECTIONS, atlas_config, cpu_setup, matrix_flops,
                     readout_flops, specialist, specialist_flops, write_results)


CONDITIONS = ("scratch", "output_distill", "representation_distill", "progressive_not",
              "causal_not", "untrained_guide_not")


def replacement_probabilities(fraction):
    retrieval = min(1.0, 0.25 + 2.25 * fraction)
    readout = min(1.0, max(0.0, 3 * fraction - 1))
    return retrieval, readout


def checkpoint_path(output, donor, recipient, condition, seed):
    return output / "conversion_checkpoints" / f"{donor}_to_{recipient}" / condition / f"seed-{seed}.safetensors"


def loss_and_flops(student, guide, inputs, labels, condition, fraction, recipient, donor, width, rng):
    tokens = features(inputs)
    learned_state = student.represent(tokens)
    length = inputs.shape[1]
    unit = readout_flops(width)
    work = 3 * matrix_flops(recipient, width, length)
    if condition == "scratch":
        return F.cross_entropy(student.output(learned_state), labels), len(inputs) * (work + 3 * unit)

    if condition.endswith("distill"):
        with torch.no_grad():
            guide_state = guide.represent(tokens)
        work += matrix_flops(donor, width, length) + 3 * unit
        logits = student.output(learned_state)
        loss = F.cross_entropy(logits, labels)
        if condition == "representation_distill":
            loss = loss + F.mse_loss(learned_state, guide_state)
        else:
            temperature = 2
            loss = loss + temperature**2 * F.kl_div(
                F.log_softmax(logits / temperature, dim=-1),
                F.softmax(guide.output(guide_state) / temperature, dim=-1), reduction="batchmean",
            )
            work += unit
        return loss, len(inputs) * work

    p_retrieval, p_readout = replacement_probabilities(fraction)
    guide_state = None
    if p_retrieval < 1 or condition == "causal_not":
        with torch.no_grad():
            guide_state = guide.represent(tokens)
        work += matrix_flops(donor, width, length)

    mixed = learned_state
    if p_retrieval < 1:
        mask = torch.from_numpy(rng.random((len(inputs), 1)) < p_retrieval)
        mixed = torch.where(mask, learned_state, guide_state)

    if p_readout == 1:
        logits = student.output(mixed)
        work += 3 * unit
    elif p_readout == 0:
        logits = guide.output(mixed)
        work += 2 * unit
    else:
        mask = torch.from_numpy(rng.random((len(inputs), 1)) < p_readout)
        logits = torch.where(mask, student.output(mixed), guide.output(mixed))
        work += 5 * unit

    loss = F.cross_entropy(logits, labels)
    if condition == "causal_not":
        clean, edited = learned_state.chunk(2)
        guide_clean, guide_edited = guide_state.chunk(2)
        loss = loss + 0.5 * F.mse_loss(clean, guide_clean) + 0.5 * F.mse_loss(edited - clean, guide_edited - guide_clean)
    return loss, len(inputs) * work


@torch.inference_mode()
def score(model, name, cases, include_interventions):
    model.eval()
    baseline = model(cases.original)
    yield "clean", baseline.argmax(1).eq(cases.target).sum().item()
    if not include_interventions:
        return
    targets = {"original": cases.target, "alternate": cases.alternate_target, "replacement": cases.replacement_target}
    interventions = mlp_interventions(model, cases) if name == "set_mlp" else transformer_interventions(model, cases, baseline)
    for probe in interventions:
        yield probe.condition, probe.logits.argmax(1).eq(targets[probe.target]).sum().item()


def trial(args, config, donor, recipient, seed, condition, source, source_seconds, probes):
    width = config["width"]
    torch.manual_seed(seed + 30000)
    model = MODELS[recipient](width)
    guide = source
    if condition == "untrained_guide_not":
        torch.manual_seed(seed + 31000)
        guide = MODELS[donor](width).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    guide_flops = specialist_flops(config, donor, seed) if condition not in ("scratch", "untrained_guide_not") else 0
    guide_seconds = source_seconds if guide_flops else 0
    cumulative_flops, seconds = 0, 0.0
    for step in range(1, args.steps + 1):
        start = perf_counter()
        model.train()
        rng = np.random.default_rng([32000, seed, step])
        length = int(rng.choice(config["train_lengths"]))
        cases = counterfactuals(rng, args.batch_size, length)
        inputs = torch.cat((cases.original, cases.changed_binding))
        labels = torch.cat((cases.target, cases.replacement_target))
        optimizer.zero_grad(set_to_none=True)
        loss, work = loss_and_flops(model, guide, inputs, labels, condition, step / args.steps,
                                    recipient, donor, width, rng)
        loss.backward()
        optimizer.step()
        cumulative_flops += work
        seconds += perf_counter() - start
        if step % 50 and step != args.steps:
            continue
        for length, cases in probes.items():
            for intervention, correct in score(model, recipient, cases, step == args.steps):
                yield {"donor": donor, "recipient": recipient, "seed": seed, "condition": condition,
                       "step": step, "length": length, "intervention": intervention, "correct": correct,
                       "examples": args.examples, "accuracy": correct / args.examples,
                       "train_examples": step * args.batch_size * 2,
                       "integration_flops": cumulative_flops, "source_flops": guide_flops,
                       "total_flops": cumulative_flops + guide_flops, "integration_seconds": seconds,
                       "source_seconds": guide_seconds, "total_seconds": seconds + guide_seconds}

    checkpoint = checkpoint_path(args.output, donor, recipient, condition, seed)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=checkpoint.parent) as folder:
        temporary = Path(folder) / checkpoint.name
        save_model(model, temporary)
        temporary.replace(checkpoint)


def run(args):
    cpu_setup()
    config, source_costs = atlas_config(args.run)
    probes = {length: counterfactuals(np.random.default_rng([33000, length]), args.examples, length)
              for length in (max(config["train_lengths"]), max(config["ood_lengths"]))}
    rows = []
    for donor, recipient in DIRECTIONS:
        for seed in config["seeds"]:
            source = specialist(args.run, config, donor, seed)
            for condition in CONDITIONS:
                results = list(trial(args, config, donor, recipient, seed, condition,
                                     source, source_costs[donor, seed], probes))
                rows.extend(results)
                longest = next(row for row in results if row["step"] == args.steps and row["length"] == max(probes)
                               and row["intervention"] == "clean")
                print(f"{donor} -> {recipient} {condition} seed={seed}: OOD {longest['accuracy']:.1%}", flush=True)
    write_results(args.output / "conversion.parquet", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=64, help="Original cases per step, each paired with an edit")
    parser.add_argument("--examples", type=int, default=512, help="Evaluation cases per length")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.examples) < 1:
        parser.error("Use positive step and example counts")
    run(args)


if __name__ == "__main__":
    main()

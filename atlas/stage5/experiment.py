"""Compare algebra transfer methods on new equations and retained host tasks."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from safetensors.torch import save_model
import torch
from torch.nn import functional as F

from ..stage2.common import cpu_setup, write_results
from ..stage2.conversion import replacement_probabilities
from .algebra import FORWARD, INVERSE, RESIDUAL, SPLITS, TEST_DOMAINS, episode, sample_transitions
from .controller import WeightSketch, load_controller, permute_donor, ridge_update, source_costs, write_delta
from .models import AlgebraHost, evaluate_equation, matrix_flops, tables_for
from .train import OUTPUT, SEEDS, load_source


METHODS = ("A_finetune", "B_distill", "D_convert", "G_integrate_then_tune")


def new_host(seed):
    """Recover the common initialization used by each independently trained host."""
    torch.manual_seed(74000 + seed)
    return AlgebraHost()


@torch.no_grad()
def integrate_conversion(host, converted, initialization):
    merged = deepcopy(host)
    for p, adapted, origin in zip(merged.parameters(), converted.parameters(), initialization.parameters()):
        p.add_(adapted - origin)
    return merged


def distillation_loss(student, teacher):
    temperature = 2.0
    return temperature**2 * F.kl_div(F.log_softmax(student / temperature, dim=-1),
                                     F.softmax(teacher / temperature, dim=-1), reduction="batchmean")


def conversion_loss(host, donor, data, mode, prime, fraction, rng):
    retrieval_probability, readout_probability = replacement_probabilities(fraction)
    learned = host.represent(data.inputs)
    with torch.no_grad():
        guide = donor.represent(data.inputs)
        targets = donor.readout(guide)[:, :prime]
    hidden = learned
    if retrieval_probability < 1:
        mask = torch.from_numpy(rng.random((len(data.inputs), 1)) < retrieval_probability)
        hidden = torch.where(mask, learned, guide)
    if readout_probability == 0:
        logits = donor.readout(hidden)
    elif readout_probability == 1:
        logits = host.logits(hidden, mode)
    else:
        mask = torch.from_numpy(rng.random((len(data.inputs), 1)) < readout_probability)
        logits = torch.where(mask, host.logits(hidden, mode), donor.readout(hidden))
    # Include the guide and allowance for the frozen and trainable readouts during replacement.
    readout = 2 * host.readouts[mode].weight.numel()
    work = len(data.inputs) * (3 * matrix_flops("host") + matrix_flops("specialist") + 2 * readout)
    return distillation_loss(logits[:, :prime], targets), work


def train_transfer(args, host, donor, domain, seed, method, stop):
    """Yield checkpoints with matched inverse inputs, plus native-task rehearsal when applicable."""
    optimizer = torch.optim.AdamW(host.parameters(), lr=0.005)
    flops, seconds = 0, 0.0
    donor.eval().requires_grad_(False)
    for step in range(1, stop + 1):
        began = perf_counter()
        host.train()
        rng = np.random.default_rng([77000, domain.prime, seed, step])
        data = sample_transitions(rng, domain, args.batch, INVERSE)
        optimizer.zero_grad(set_to_none=True)
        if method == "D_convert":
            loss, work = conversion_loss(host, donor, data, INVERSE, domain.prime, step / stop, rng)
        else:
            logits = host(data.inputs, INVERSE)[:, :domain.prime]
            work = 3 * args.batch * matrix_flops("host")
            if method == "B_distill":
                with torch.no_grad():
                    teacher = donor(data.inputs)[:, :domain.prime]
                loss = distillation_loss(logits, teacher)
                work += args.batch * matrix_flops("specialist")
            else:
                loss = F.cross_entropy(logits, data.target)
            # Equal rehearsal for all host-based gradient updates.
            rehearsal = sample_transitions(rng, domain, args.batch // 2, step % 2)
            scores = host(rehearsal.inputs, step % 2)[:, :domain.prime]
            loss = loss + 0.5 * F.cross_entropy(scores, rehearsal.target)
            work += 3 * len(rehearsal.inputs) * matrix_flops("host")
        loss.backward()
        optimizer.step()
        flops += work
        seconds += perf_counter() - began
        if step in (10, 30, 60, 120, 240, 480, stop):
            yield step, flops, seconds


def allocation(folder):
    return {row["condition"]: sum(row[key] for key in ("source_training_flops", "target_building_flops",
                                                      "sketch_training_flops", "controller_training_flops"))
            for row in pq.read_table(folder / "controller_training.parquet").to_pylist()}


@torch.inference_mode()
def measure(domain, host, expert, tests, condition, seed, step, marginal, seconds, host_cost, donor_cost, upstream):
    if host is not None:
        host.eval()
    if expert is not None:
        expert.eval()
    modes = (INVERSE,) if host is None else (INVERSE, FORWARD, RESIDUAL)
    tables = tables_for(host, expert, domain, modes)
    for split, data in tests.items():
        if not all(mode in tables for mode in data.modes):
            continue
        predicted = evaluate_equation(tables, data, domain.prime).argmax(-1)
        count = len(data.target)
        correct = predicted.eq(data.target).sum().item()
        deploy_flops = sum(domain.prime * matrix_flops("specialist" if expert is not None and mode == INVERSE else "host")
                           + 2 * domain.prime**2 for mode in data.modes)
        yield {"domain": domain.name, "prime": domain.prime, "seed": seed, "condition": condition, "step": step,
               "split": split, "accuracy": correct / count, "correct": correct, "examples": count, "seconds": seconds,
               "host_prior_flops": host_cost, "specialist_prior_flops": donor_cost, "controller_prior_flops": upstream,
               "integration_flops": marginal, "additional_total_flops": marginal + donor_cost + upstream,
               "full_total_flops": host_cost + marginal + donor_cost + upstream,
               "parameters": sum(p.numel() for module in (host, expert) if module is not None for p in module.parameters()),
               "separate_specialist_at_inference": expert is not None,
               "uncached_inference_flops": deploy_flops}


def run_case(args, domain, seed, costs, upstream, sketch, controllers):
    test = {split: episode(np.random.default_rng([78000, domain.prime, index]), domain, args.examples, split)
            for index, split in enumerate(SPLITS)}
    host = load_source(args.output, domain, "host", seed)
    donor = load_source(args.output, domain, "specialist", seed)
    host_cost, donor_cost = (costs[domain.name, kind, seed] for kind in ("host", "specialist"))

    def score(condition, model, expert=None, step=0, work=0, seconds=0.0, teacher=0, learning=0):
        return measure(domain, model, expert, test, condition, seed, step, work, seconds,
                       host_cost if model is not None else 0, teacher, learning)

    yield from score("host_before", host)
    yield from score("specialist_alone", None, donor, teacher=donor_cost)
    yield from score("C_frozen_implant", host, donor, teacher=donor_cost)

    began = perf_counter()
    ridge = deepcopy(host)
    write_delta(ridge, ridge_update(host, donor, domain))
    # This oracle queries the donor at integration time, unlike the hypernetwork.
    cases = domain.prime * (2 * domain.prime - 1)
    width = host.readouts[INVERSE].in_features + 1
    ridge_work = cases * (matrix_flops("host") + matrix_flops("specialist") + 2 * (width**2 + width * 11)) + 2 * width**3
    yield from score("queried_donor_readout_oracle", ridge, work=ridge_work, seconds=perf_counter() - began, teacher=donor_cost)

    integrated = None
    for condition, controller_name in (("F_weight_only", "matched"), ("F_wrong_symbol_donor", "matched"),
                                       ("F_donor_blind", "donor_blind")):
        started = perf_counter()
        guide = donor
        if condition == "F_wrong_symbol_donor":
            guide = permute_donor(donor, domain.prime, 79000 + seed)
        if condition == "F_donor_blind":
            guide = None
        with torch.no_grad():
            update = controllers[controller_name](sketch.feature(host, guide, domain.prime))
            combined = deepcopy(host)
            write_delta(combined, update)
        work = sketch.work(guide is not None) + controllers[controller_name].work() + update.numel()
        elapsed = perf_counter() - started
        source = donor_cost if guide is not None else 0
        yield from score(condition, combined, work=work, seconds=elapsed, teacher=source, learning=upstream[controller_name])
        if condition == "F_weight_only":
            integrated = combined, work, elapsed

    for method in METHODS:
        student = new_host(seed) if method == "D_convert" else deepcopy(host)
        setup_work, setup_seconds, prior = 0, 0.0, 0
        limit = args.steps
        if method == "G_integrate_then_tune":
            student, setup_work, setup_seconds = integrated
            student = deepcopy(student)
            prior = upstream["matched"]
            limit = args.brief
        teacher = donor_cost if method != "A_finetune" else 0
        for step, work, seconds in train_transfer(args, student, donor, domain, seed, method, limit):
            yield from score(method, student, step=step, work=work + setup_work, seconds=seconds + setup_seconds,
                             teacher=teacher, learning=prior)
        path = args.output / "native" / domain.name / f"{method}-{seed}.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_model(student.eval(), path)
        if method == "D_convert":
            began = perf_counter()
            merged = integrate_conversion(host, student, new_host(seed))
            merge_work = 2 * sum(param.numel() for param in host.parameters())
            yield from score("E_convert_then_integrate", merged, step=step, work=work + merge_work,
                             seconds=seconds + perf_counter() - began, teacher=donor_cost)
            save_model(merged.eval(), path.with_name(f"E_convert_then_integrate-{seed}.safetensors"))
    path = args.output / "native" / domain.name / f"F_weight_only-{seed}.safetensors"
    save_model(integrated[0], path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--steps", type=int, default=720)
    parser.add_argument("--brief", type=int, default=30)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--examples", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if min(args.steps, args.brief, args.examples) < 1 or args.batch < 2 or args.brief > args.steps:
        parser.error("Require positive counts, a batch of at least two, and brief tuning within the full budget")
    cpu_setup()
    costs, upstream, sketch = source_costs(args.output), allocation(args.output), WeightSketch()
    controllers = {name: load_controller(args.output, name) for name in ("matched", "donor_blind")}
    rows = []
    for domain in TEST_DOMAINS:
        for seed in args.seeds:
            case = list(run_case(args, domain, seed, costs, upstream, sketch, controllers))
            rows.extend(case)
            final = {row["condition"]: row["accuracy"] for row in case if row["split"] == "solve_deep"}
            print(f"{domain.name} seed={seed}: " + ", ".join(f"{name}={value:.1%}" for name, value in final.items()), flush=True)
        write_results(args.output / "transfer.parquet", rows)


if __name__ == "__main__":
    main()

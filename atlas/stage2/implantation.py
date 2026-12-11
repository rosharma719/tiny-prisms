"""Compare frozen, trainable and converted specialists on binding chains."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from safetensors.torch import load_model
import torch
from torch.nn import functional as F

from ..binding import SetMLP, VOCABULARY
from .chains import HELD_OUT_PATTERN, LOOKUP, SUBSTITUTE, TRAIN_PATTERNS, ChainHost, chain_batch
from .common import (DEFAULT_OUTPUT, DEFAULT_RUN, atlas_config, cpu_setup, matrix_flops,
                     readout_flops, specialist, specialist_flops, write_results)
from .conversion import checkpoint_path


CONDITIONS = (
    "scratch", "random_frozen", "random_adaptable", "frozen_specialist", "adaptable_specialist",
    "pretrained_host_random_frozen", "conversion_data_specialist", "converted_specialist",
)
FROZEN = {"random_frozen", "frozen_specialist", "pretrained_host_random_frozen",
          "conversion_data_specialist", "converted_specialist"}


def make_model(args, config, seed, condition):
    width = config["width"]
    torch.manual_seed(seed + 40000)
    # Reset the seed afterward so the freshly initialized host is paired across conditions.
    expert = None if condition == "scratch" else SetMLP(width)
    if condition in ("frozen_specialist", "adaptable_specialist"):
        expert.load_state_dict(specialist(args.run, config, "set_mlp", seed).state_dict())
    if condition in ("converted_specialist", "conversion_data_specialist"):
        source = "causal_not" if condition == "converted_specialist" else "scratch"
        load_model(expert, checkpoint_path(args.output, "transformer", "set_mlp", source, seed))
    if condition in FROZEN:
        expert.requires_grad_(False)
    torch.manual_seed(seed + 41000)
    model = ChainHost(width, expert)
    if condition == "pretrained_host_random_frozen":
        model.host.load_state_dict(specialist(args.run, config, "transformer", seed).state_dict())
    return model


def prior_costs(args, config, source_times):
    path = args.output / "conversion.parquet"
    if not path.is_file():
        raise ValueError(f"Run atlas.stage2.conversion first to produce {path}")
    conversion = pq.read_table(path).to_pylist()
    costs = {}
    for seed in config["seeds"]:
        for condition in ("frozen_specialist", "adaptable_specialist", "pretrained_host_random_frozen"):
            model = "transformer" if condition == "pretrained_host_random_frozen" else "set_mlp"
            costs[seed, condition] = specialist_flops(config, model, seed), source_times[model, seed]
        for condition, training in (("converted_specialist", "causal_not"), ("conversion_data_specialist", "scratch")):
            row = max((row for row in conversion if row["recipient"] == "set_mlp" and row["condition"] == training
                       and row["seed"] == seed), key=lambda row: row["step"])
            costs[seed, condition] = row["total_flops"], row["total_seconds"]
    return costs


def training_flops(condition, width, pairs, batch, hops):
    readout = readout_flops(width)
    host = 3 * (matrix_flops("transformer", width, pairs + 1) + readout)
    if condition == "scratch":
        return 2 * batch * hops * host
    expert_passes = 2 if condition in FROZEN else 3
    expert = expert_passes * (matrix_flops("set_mlp", width, pairs + 1) + readout)
    adapters = 3 * 4 * VOCABULARY**2
    return 2 * batch * hops * (host + expert + adapters)


@torch.inference_mode()
def evaluate(model, batches):
    model.eval()
    for name, data in batches.items():
        prediction = model(data.start, data.tables, data.operations).argmax(dim=-1)
        yield name, prediction.eq(data.answers[:, -1]).sum().item()


def trial(args, config, seed, condition, batches, prior):
    model = make_model(args, config, seed, condition)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.006)
    parameters = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    for step in range(args.steps + 1):
        if step == 0:
            work, seconds = 0, 0.0
        else:
            start = perf_counter()
            model.train()
            rng = np.random.default_rng([42000, seed, step])
            pairs = int(rng.choice((5, 7)))
            data = chain_batch(rng, args.batch_size, pairs, TRAIN_PATTERNS)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(data.start, data.tables, data.operations)
            F.nll_loss(prediction.clamp_min(1e-12).log(), data.answers[:, -1]).backward()
            optimizer.step()
            work += training_flops(condition, config["width"], pairs, args.batch_size, hops=2)
            seconds += perf_counter() - start
        if step % 25 and step != args.steps:
            continue
        for split, correct in evaluate(model, batches):
            yield {"condition": condition, "seed": seed, "step": step, "split": split,
                   "correct": correct, "examples": args.examples, "accuracy": correct / args.examples,
                   "train_examples": step * args.batch_size, "parameters": parameters, "trainable_parameters": trainable,
                   "integration_flops": work, "prior_flops": prior[0], "total_flops": work + prior[0],
                   "integration_seconds": seconds, "prior_seconds": prior[1], "total_seconds": seconds + prior[1]}


def run(args):
    cpu_setup()
    config, source_times = atlas_config(args.run)
    costs = prior_costs(args, config, source_times)
    evaluation = {
        "lookup_twice": (7, ((LOOKUP, LOOKUP),)),
        "substitute_twice": (7, ((SUBSTITUTE, SUBSTITUTE),)),
        "held_out_composition": (7, HELD_OUT_PATTERN),
        "longer_chain": (7, ((LOOKUP, SUBSTITUTE, LOOKUP), (SUBSTITUTE, LOOKUP, SUBSTITUTE))),
        "larger_tables": (15, HELD_OUT_PATTERN),
    }
    batches = {name: chain_batch(np.random.default_rng([43000, index]), args.examples, pairs, operations)
               for index, (name, (pairs, operations)) in enumerate(evaluation.items())}
    rows = []
    for seed in config["seeds"]:
        for condition in args.conditions:
            results = list(trial(args, config, seed, condition, batches, costs.get((seed, condition), (0, 0.0))))
            rows.extend(results)
            held_out = next(row for row in results if row["step"] == args.steps and row["split"] == "held_out_composition")
            print(f"{condition} seed={seed}: held-out composition {held_out['accuracy']:.1%}", flush=True)
        write_results(args.results or args.output / "implantation.parquet", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Contains conversion results and weights")
    parser.add_argument("--results", type=Path, help="Override the implantation Parquet path")
    parser.add_argument("--conditions", choices=CONDITIONS, nargs="+", default=CONDITIONS)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--examples", type=int, default=512)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.examples) < 1:
        parser.error("Use positive step and example counts")
    if len(set(args.conditions)) != len(args.conditions):
        parser.error("Conditions must be distinct")
    if set(args.conditions) != set(CONDITIONS) and args.results is None:
        parser.error("Set --results for a subset of conditions to preserve the full comparison")
    run(args)


if __name__ == "__main__":
    main()

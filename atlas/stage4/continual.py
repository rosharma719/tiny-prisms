"""Controlled retention and subsequent learning after supervised concept acquisition."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from safetensors.torch import load_model
import torch
from torch import nn

from ..stage2.common import cpu_setup, write_results
from .experiment import local_examples, metrics
from .models import ConceptHead, Encoder, balanced_loss, encoder_work, head_work
from .tasks import concept_examples
from .train import OUTPUT, SEEDS


METHODS = ("primitive_only", "local_prior", "partition_prior", "partition_replay")


def build_predecessors(folder, seed, source_steps, source_batch):
    torch.manual_seed(63000 + seed)
    primitive = nn.ModuleDict({"encoder": Encoder(), "head": ConceptHead()})
    load_model(primitive["encoder"], folder / "checkpoints" / f"primitive-{seed}.safetensors")
    partition = deepcopy(primitive)
    load_model(partition, folder / "checkpoints" / f"capacity-{seed}.safetensors")
    local = deepcopy(primitive)
    optimizer = torch.optim.AdamW(local.parameters(), lr=0.003)
    rng = np.random.default_rng([68000, seed])
    for _ in range(source_steps):
        raw = concept_examples(rng, source_batch, 8, "graph", 0)
        data = local_examples(raw, 0, "graph")
        optimizer.zero_grad(set_to_none=True)
        balanced_loss(local["head"](local["encoder"](data.inputs)), data.labels).backward()
        optimizer.step()
    return primitive, local, partition, deepcopy(partition)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 4:
        parser.error("Use positive step counts and a batch of at least four for rehearsal")
    cpu_setup()
    root = args.output
    capacity = pq.read_table(root / "capacity.parquet").to_pylist()
    primitive_cost = {row["seed"]: row["estimated_flops"] for row in pq.read_table(root / "training.parquet").to_pylist()
                      if row["method"] == "primitive"}
    tests = {(concept, n): concept_examples(np.random.default_rng([70000, index, n]), 128, n, "graph", 0, concept)
             for index, concept in enumerate(("equivalence", "quotient")) for n in (8, 12)}
    rows = []
    flops_per_scene = 3 * (encoder_work(8) + head_work(8))
    for seed in args.seeds:
        prerequisite = max((row for row in capacity if row["seed"] == seed and row["primitive_pretrained"]),
                           key=lambda row: row["step"])
        steps = prerequisite["step"]
        batch = prerequisite["labeled_partitions"] // steps
        models = build_predecessors(root, seed, steps, batch)
        replay = concept_examples(np.random.default_rng([68000, seed]), batch, 8, "graph", 0)
        for method, model in zip(METHODS, models):
            rng = np.random.default_rng([71000, seed])
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
            replay_size = args.batch // 4 if method == "partition_replay" else 0
            if replay_size > len(replay.inputs):
                raise ValueError("Rehearsal batch exceeds the stored early examples")
            prior_flops = primitive_cost[seed] + (0 if method == "primitive_only" else prerequisite["estimated_marginal_flops"])
            started = perf_counter()
            for step in range(args.steps + 1):
                if step:
                    fresh = concept_examples(rng, args.batch, 8, "graph", 0, "quotient")
                    count = args.batch - replay_size
                    data = torch.cat((fresh.inputs[:count], replay.inputs[:replay_size]))
                    target = torch.cat((fresh.labels[:count], replay.labels[:replay_size]))
                    optimizer.zero_grad(set_to_none=True)
                    balanced_loss(model["head"](model["encoder"](data)), target).backward()
                    optimizer.step()
                if step not in (0, 5, 10, 25, 50, 100, args.steps):
                    continue
                with torch.no_grad():
                    for (concept, n), test in tests.items():
                        result = metrics(model["head"](model["encoder"](test.inputs)) > 0, test.labels)
                        rows.append({"seed": seed, "method": method, "step": step, "concept": concept, "entities": n,
                                     **result, "new_labels": step * (args.batch - replay_size), "replayed_labels": step * replay_size,
                                     "source_flops": prior_flops, "marginal_flops": step * args.batch * flops_per_scene,
                                     "total_flops": prior_flops + step * args.batch * flops_per_scene,
                                     "elapsed_seconds": perf_counter() - started})
            print(f"Supervised continual seed {seed} {method}", flush=True)
    write_results(root / "supervised_continual.parquet", rows)


if __name__ == "__main__":
    main()

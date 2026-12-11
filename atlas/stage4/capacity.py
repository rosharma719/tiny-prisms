"""Positive control with abundant partition supervision and a fixed evidence slot."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import load_model
import torch
from torch import nn

from ..stage2.common import cpu_setup, write_results
from .experiment import metrics
from .models import ConceptHead, Encoder, balanced_loss, encoder_work, head_work
from .tasks import concept_examples
from .train import OUTPUT, SEEDS, save_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if min(args.steps, args.batch) < 1:
        parser.error("Training counts must be positive")
    cpu_setup()
    tests = {n: concept_examples(np.random.default_rng([67000, n]), 128, n, "graph", 0) for n in (8, 12)}
    rows = []
    for seed in args.seeds:
        for primitive in (False, True):
            torch.manual_seed(63000 + seed)
            encoder, head = Encoder(), ConceptHead()
            if primitive:
                load_model(encoder, args.output / "checkpoints" / f"primitive-{seed}.safetensors")
            optimizer = torch.optim.AdamW([*encoder.parameters(), *head.parameters()], lr=0.003)
            rng = np.random.default_rng([68000, seed])
            seconds = 0.0
            for step in range(1, args.steps + 1):
                start = perf_counter()
                data = concept_examples(rng, args.batch, 8, "graph", 0)
                optimizer.zero_grad(set_to_none=True)
                balanced_loss(head(encoder(data.inputs)), data.labels).backward()
                optimizer.step()
                seconds += perf_counter() - start
                if step not in (1, 5, 10, 25, 50, 100, 200, args.steps):
                    continue
                with torch.no_grad():
                    for n, test in tests.items():
                        result = metrics(head(encoder(test.inputs)) > 0, test.labels)
                        rows.append({"seed": seed, "primitive_pretrained": primitive, "step": step,
                                     "labeled_partitions": step * args.batch, "entities": n, **result,
                                     "estimated_marginal_flops": step * args.batch * 3 * (encoder_work(8) + head_work(8)),
                                     "train_seconds": seconds})
            print(f"Capacity seed {seed} prior={primitive}: {rows[-2]['balanced_accuracy']:.1%} at 8 entities, "
                  f"{rows[-1]['balanced_accuracy']:.1%} at 12", flush=True)
            if primitive:
                save_checkpoint(nn.ModuleDict({"encoder": encoder, "head": head}), args.output / "checkpoints", "capacity", seed)
    write_results(args.output / "capacity.parquet", rows)


if __name__ == "__main__":
    main()

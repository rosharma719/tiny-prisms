"""Train the five specialists and a dense model on the same primitive curriculum."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import save_model
import torch
from torch.nn import functional as F

from ..stage2.common import cpu_setup, write_results
from .models import DenseTransformer, FieldMatchedTransformer, Library, bank_work
from .tasks import ENTITIES, OPERATIONS, scenes


OUTPUT = Path("runs/stage3")
SEEDS = (0, 1, 2)
KINDS = {"modular": (Library, 19), "dense": (DenseTransformer, 32), "field_matched": (FieldMatchedTransformer, 14)}


def primitive_batch(seed, count):
    cards, exact = scenes(np.random.default_rng(seed), count)
    return torch.from_numpy(cards), torch.from_numpy(exact[:, :len(OPERATIONS)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--kinds", choices=tuple(KINDS), nargs="+", default=tuple(KINDS))
    parser.add_argument("--archive", action="store_true", help="Save weights at each audited pretraining checkpoint")
    args = parser.parse_args()
    if min(args.steps, args.batch) < 1:
        parser.error("Steps and batch must be positive")
    cpu_setup()
    checkpoints = args.output / "primitives"
    checkpoints.mkdir(parents=True, exist_ok=True)
    test_cards, test_exact = primitive_batch(51000, 512)
    rows = []
    for seed in args.seeds:
        for kind in args.kinds:
            constructor, width = KINDS[kind]
            torch.manual_seed(50000 + seed)
            model = constructor(width)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
            seconds = 0.0
            for step in range(1, args.steps + 1):
                model.train()
                start = perf_counter()
                cards, exact = primitive_batch([50000, seed, step], args.batch)
                optimizer.zero_grad(set_to_none=True)
                logits = model(cards)
                F.cross_entropy(logits.reshape(-1, ENTITIES), exact.reshape(-1)).backward()
                optimizer.step()
                seconds += perf_counter() - start
                if step % 50 and step != args.steps:
                    continue
                with torch.inference_mode():
                    model.eval()
                    correct = model(test_cards).argmax(-1).eq(test_exact).sum(dim=(0, 2))
                if args.archive:
                    save_model(model, checkpoints / f"{kind}-{seed}-step-{step:06d}.safetensors")
                examples = len(test_cards) * ENTITIES
                for operation, matches in zip(OPERATIONS, correct.tolist()):
                    rows.append({"architecture": kind, "seed": seed, "step": step, "operation": operation,
                                 "accuracy": matches / examples, "correct": matches, "examples": examples,
                                 "train_scenes": step * args.batch, "wall_seconds": seconds,
                                 "width": width, "estimated_flops": 3 * step * args.batch * bank_work(kind, width)})
            save_model(model, checkpoints / f"{kind}-{seed}.safetensors")
            print(kind, seed, " ".join(f"{operation}={matches / examples:.1%}"
                                       for operation, matches in zip(OPERATIONS, correct.tolist())), flush=True)
    write_results(args.output / "primitives.parquet", rows)


if __name__ == "__main__":
    main()

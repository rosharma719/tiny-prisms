"""Evaluate downstream threshold crossings across primitive-pretraining checkpoints."""

import argparse
from pathlib import Path

import pyarrow.parquet as pq
from safetensors.torch import load_model

from ..stage2.common import cpu_setup, write_results
from .experiment import evaluate, evaluate_batches
from .models import DemonstrationRouter
from .pretrain import KINDS, OUTPUT
from .tasks import ECONOMICS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "source_curve")
    parser.add_argument("--examples", type=int, default=192)
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("Evaluation count must be positive")
    cpu_setup()
    records = pq.read_table(args.output / "primitives.parquet").to_pylist()
    audits = {split: evaluate_batches([58000, index], args.examples, split)
              for index, split in enumerate(("composition", *ECONOMICS))}
    rows = []
    for record in records:
        if record["operation"] != "binding":
            continue
        kind, seed, step = record["architecture"], record["seed"], record["step"]
        constructor, width = KINDS[kind]
        bank = constructor(width)
        artifact = args.output / "primitives" / f"{kind}-{seed}-step-{step:06d}.safetensors"
        load_model(bank, artifact)
        router = DemonstrationRouter()
        for split, batches in audits.items():
            correct = evaluate(bank, router, batches)
            rows.append({"architecture": kind, "seed": seed, "step": step, "split": split, "correct": correct,
                         "accuracy": correct / args.examples, "examples": args.examples,
                         "total_flops": record["estimated_flops"], "source_seconds": record["wall_seconds"]})
    write_results(args.output / "downstream_curve.parquet", rows)


if __name__ == "__main__":
    main()

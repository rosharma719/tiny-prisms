"""Measure whether the extra trained width contributes to the exported model."""

import argparse
from pathlib import Path

import pyarrow.parquet as pq
from safetensors.torch import load_model
import torch

from ..stage2.common import cpu_setup, write_results
from ..stage5.algebra import TEST_DOMAINS
from ..stage6.train import tests_for
from .model import DenseHost, layout
from .train import OUTPUT, evidence, gate, trial_name, validation_for


def run(folder, domain):
    cpu_setup()
    rows = pq.read_table(folder / "trials.parquet").to_pylist()
    results = []
    for row in rows:
        method, ratio, seed = (row[key] for key in ("method", "ratio", "seed"))
        directory = folder / "trials" / trial_name(seed, method, ratio)
        history = pq.read_table(directory / "metrics.parquet").to_pylist()
        examples = history[0]["examples"]
        tests = {"validation": validation_for(domain, examples), "test": tests_for(domain, examples, extras=True)}
        baseline = {split: {r["split"]: (r["correct"], r["examples"]) for r in history
                            if r["step"] == 0 and r["set"] == split} for split in tests}
        model = DenseHost().eval()
        small = row["width"] if ratio else layout(sum(p.numel() for p in model.backbone.parameters()))[0][8]
        for checkpoint in ("first_gate", "final") if row["passed"] else ("final",):
            load_model(model, directory / f"{checkpoint}.safetensors")
            full = evidence(model, domain, tests)
            with torch.no_grad():
                model.down.weight[:, small:].zero_()
            sliced = evidence(model, domain, tests)
            for view, result in (("full", full), ("tail_zeroed", sliced)):
                passed = all(gate(result[x], baseline[x], 2) for x in tests)
                for name, (correct, count) in result["test"].items():
                    results.append({"method": method, "ratio": ratio, "seed": seed, "checkpoint": checkpoint,
                                    "view": view, "split": name, "prefix_width": small, "accuracy": correct / count,
                                    "correct": correct, "examples": count, "joint_gate": passed})
    write_results(folder / "prefix_audit.parquet", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--domain", choices=tuple(domain.name for domain in TEST_DOMAINS), default=TEST_DOMAINS[0].name)
    args = parser.parse_args()
    run(args.output, next(domain for domain in TEST_DOMAINS if args.domain == domain.name))


if __name__ == "__main__":
    main()

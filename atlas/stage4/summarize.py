"""Aggregate concept scores and paired prior-learning contrasts."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import pyarrow.parquet as pq

from ..stage2.common import write_results
from .experiment import LIGHT_METHODS
from .train import OUTPUT


GROUP = ("method", "phase", "format", "concept", "prior", "entities", "stage")
PAIR_TARGET = 0.90
EXACT_TARGET = 0.50


def grouped(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in (*GROUP, "shots"))].append(row)
    for key, values in groups.items():
        evaluated = [row for row in values if row["balanced_accuracy"] is not None]
        modeled = [row for row in values if row["estimated_total_flops"] is not None]
        yield {**dict(zip((*GROUP, "shots"), key)), "trials": len(values),
               "coverage": sum(row["covered"] for row in values) / sum(row["examples"] for row in values),
               "mean_balanced_accuracy": mean(row["balanced_accuracy"] for row in evaluated) if evaluated else None,
               "mean_exact_rate": mean(row["exact"] / row["examples"] for row in evaluated) if evaluated else None,
               "mean_valid_partition_rate": mean(row["valid_partitions"] / row["examples"] for row in evaluated)
               if evaluated and values[0]["concept"] == "equivalence" else None,
               "mean_marginal_flops": mean(row["estimated_marginal_flops"] for row in modeled) if modeled else None,
               "mean_total_flops": mean(row["estimated_total_flops"] for row in modeled) if modeled else None,
               "mean_update_seconds": mean(row["adapt_seconds"] for row in values)}


def thresholds(summary):
    groups = defaultdict(list)
    for row in summary:
        groups[tuple(row[key] for key in GROUP)].append(row)
    for key, values in groups.items():
        by_budget = sorted(values, key=lambda row: row["shots"])
        crossed = next((row for row in by_budget if row["coverage"] == 1 and row["mean_balanced_accuracy"] is not None
                        and row["mean_balanced_accuracy"] >= PAIR_TARGET and row["mean_exact_rate"] >= EXACT_TARGET), None)
        yield {**dict(zip(GROUP, key)), "crossed": crossed is not None,
               "first_shots": crossed["shots"] if crossed else None, "max_shots": by_budget[-1]["shots"],
               "balanced_target": PAIR_TARGET, "exact_target": EXACT_TARGET,
               "mean_total_flops_at_threshold": crossed["mean_total_flops"] if crossed else None}


def paired_difference(rows, phase, method, first, second, shots, stage=None):
    by_key = {(row["seed"], row["trial"], row["format"], row["prior"]): row["balanced_accuracy"]
              for row in rows if row["phase"] == phase and row["method"] == method and row["shots"] == shots
              and row["stage"] == stage and row["entities"] == 12}
    differences = defaultdict(list)
    for (seed, trial, fmt, prior), score in by_key.items():
        if prior == first:
            differences[seed, trial].append(score - by_key[seed, trial, fmt, second])
    seeds = sorted({seed for seed, _ in differences})
    trials = sorted({trial for _, trial in differences})
    grid = np.array([[mean(differences[seed, trial]) for trial in trials] for seed in seeds])
    rng = np.random.default_rng(69000)
    # Resample training seeds and task trials independently, preserving all within-trial pairs.
    sample_seeds = rng.integers(len(seeds), size=(4000, len(seeds), 1))
    sample_trials = rng.integers(len(trials), size=(4000, 1, len(trials)))
    bootstrap = grid[sample_seeds, sample_trials].mean(axis=(1, 2))
    lower, upper = np.quantile(bootstrap, (0.025, 0.975))
    return {"phase": phase, "method": method, "condition": first, "control": second, "shots": shots, "stage": stage,
            "seeds": len(seeds), "trials": len(trials), "mean_difference": grid.mean(),
            "bootstrap_lower_95": lower, "bootstrap_upper_95": upper}


def contrasts(rows):
    for method in LIGHT_METHODS:
        for shots in (0, 2, 8):
            for phase in ("transfer", "learning_to_learn"):
                for control in ("none", "local"):
                    yield paired_difference(rows, phase, method, "partition", control, shots)
            for stage in range(1, 5):
                yield paired_difference(rows, "trajectory", method, "partition_sequence", "local_sequence", shots, stage)
        yield paired_difference(rows, "retention", method, "partition_replay", "partition", 8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    rows = pq.read_table(args.output / "concepts.parquet").to_pylist()
    summary = list(grouped(rows))
    write_results(args.output / "summary.parquet", summary)
    write_results(args.output / "thresholds.parquet", list(thresholds(summary)))
    write_results(args.output / "contrasts.parquet", list(contrasts(rows)))


if __name__ == "__main__":
    main()

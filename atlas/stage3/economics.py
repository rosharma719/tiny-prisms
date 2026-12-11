"""Measure amortization while the same model works through three reasoning families."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from ..stage2.common import cpu_setup, write_results
from .experiment import CONDITIONS, evaluate, evaluate_batches, fit_step, prior_costs, setup, work
from .pretrain import OUTPUT, SEEDS
from .tasks import ECONOMICS, episodes


ECONOMIC_CONDITIONS = ("dense_scratch", "dense_pretrained", "field_matched_pretrained", "field_matched_frozen",
                       "frozen_specialists")


def run(args):
    cpu_setup()
    costs = prior_costs(args.output)
    validation = {family: evaluate_batches([56000, index], args.examples, family)
                  for index, family in enumerate(ECONOMICS)}
    tests = {family: evaluate_batches([56010, index], args.examples, family)
             for index, family in enumerate(ECONOMICS)}
    ledger, retention = [], []
    for seed in args.seeds:
        for condition in ECONOMIC_CONDITIONS:
            bank, router, optimizer = setup(condition, seed, args.output)
            kind, pretrained, _ = CONDITIONS[condition]
            source, source_seconds = costs[kind, seed] if pretrained else (0, 0.0)
            cumulative_work, cumulative_seconds = 0, 0.0
            completed = 0
            for index, family in enumerate(ECONOMICS):
                train_seconds = 0.0
                for step in range(args.steps + 1):
                    if step:
                        start = perf_counter()
                        data = episodes(np.random.default_rng([57000, seed, index, step]), args.batch, family)
                        fit_step(bank, router, optimizer, data)
                        train_seconds += perf_counter() - start
                    if step % 10 and step != args.steps:
                        continue
                    validated = evaluate(bank, router, validation[family])
                    validation_accuracy = validated / args.examples
                    if validation_accuracy >= args.threshold:
                        completed += 1
                        break
                correct = evaluate(bank, router, tests[family])
                accuracy = correct / args.examples
                marginal = step * work(condition, args.batch, 2, True)
                cumulative_work += marginal
                cumulative_seconds += train_seconds
                ledger.append({"condition": condition, "seed": seed, "family": family,
                               "families_seen": index + 1, "families_at_threshold": completed,
                               "threshold": args.threshold, "step": step, "examples": args.examples, "correct": correct,
                               "accuracy": accuracy, "validation_accuracy": validation_accuracy,
                               "reached": validation_accuracy >= args.threshold, "test_reached": accuracy >= args.threshold,
                               "marginal_flops": marginal,
                               "source_flops": source, "cumulative_marginal_flops": cumulative_work,
                               "cumulative_total_flops": cumulative_work + source,
                               "mean_total_flops_per_family_seen": (cumulative_work + source) / (index + 1),
                               "train_seconds": train_seconds, "cumulative_train_seconds": cumulative_seconds,
                               "source_seconds": source_seconds})
                print(f"{condition} seed={seed} {family}: validation={validation_accuracy:.1%} test={accuracy:.1%} "
                      f"at step {step}", flush=True)
                for previous in ECONOMICS[:index + 1]:
                    correct = evaluate(bank, router, tests[previous])
                    retention.append({"condition": condition, "seed": seed, "after_family": family,
                                      "evaluated_family": previous, "correct": correct, "examples": args.examples,
                                      "accuracy": correct / args.examples})
        write_results(args.output / "economics.parquet", ledger)
        write_results(args.output / "retention.parquet", retention)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--examples", type=int, default=192)
    parser.add_argument("--threshold", type=float, default=0.90)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if min(args.steps, args.batch, args.examples) < 1 or not 0 < args.threshold <= 1:
        parser.error("Use positive counts and an accuracy threshold in (0, 1]")
    run(args)


if __name__ == "__main__":
    main()

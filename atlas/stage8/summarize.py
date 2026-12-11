"""Audit the complete paired matrix and compare failure-inclusive compute."""

import argparse
from pathlib import Path
from statistics import mean, median

import pyarrow.parquet as pq

from ..stage2.common import write_results
from ..stage5.train import SEEDS
from .model import FULL_WIDTH, RATIOS, forward_flops, representation_flops
from .train import METHODS, OUTPUT, TASKS, trial_name, width_at


SPLITS = ("solve_deep", "solve_alternating", "solve_substitute", "logic_chain", "quadratic_chain",
          "retain_forward", "retain_residual")


def check_ledger(final, method):
    phase_steps = final["phase_budget"]
    budget = phase_steps * len(TASKS)
    examples_per_step = final["batch"] + final["replay"]
    widths = [width_at(method, final["small_width"], step, budget * 3 // 4, final["cadence"])
              for step in range(1, budget + 1)]
    full = widths.count(FULL_WIDTH)
    teacher = full if method == "E_consistency" else 0
    expected = examples_per_step * (3 * sum(map(forward_flops, widths))
                                    + teacher * representation_flops(final["small_width"]))
    if (full, teacher, budget * examples_per_step, expected) != (final["full_steps"], final["teacher_steps"],
                                                                  final["training_examples"], final["training_flops"]):
        raise ValueError(f"The trace for {method} disagrees with the planned widths, examples, or FLOP count")


def trial(folder, method, ratio, seed):
    directory = folder / "trials" / trial_name(seed, method, ratio)
    rows = pq.read_table(directory / "metrics.parquet").to_pylist()
    completion = pq.read_table(directory / "audit.parquet").to_pylist()[0]
    dense = [row for row in rows if row["view"] == "dense"]
    endpoint = max(row["step"] for row in dense)
    final = {row["split"]: row for row in dense if row["step"] == endpoint and row["set"] == "test"}
    final_reference = final["solve_deep"]
    check_ledger(final_reference, method)
    reference = {(row["step"], row["set"]): row for row in dense if row["split"] == "solve_deep"}
    possible = sorted({row["step"] for row in dense if row["phase"] == 2})
    passes = [point for point in possible if reference[point, "validation"]["gate"] and reference[point, "test"]["gate"]]
    first = passes[0] if passes else None
    if first != completion["first_joint_gate"]:
        raise ValueError("The saved threshold checkpoint disagrees with the paired split gates")

    phases = []
    for phase in range(len(TASKS)):
        matches = [row for row in dense if row["phase"] == phase and row["phase_step"] == row["phase_budget"]
                   and row["split"] == "solve_deep"]
        phases.append(all(row["gate"] for row in matches))
    return {"method": method, "ratio": ratio, "seed": seed, "passed": first is not None, "first_step": first,
            "first_total": reference[first, "test"]["total_flops"] if first is not None else None,
            "final_gate": phases[-1], "after_algebra_gate": phases[0], "after_logic_gate": phases[1],
            "source_flops": final_reference["source_flops"], "training_flops": final_reference["training_flops"],
            "total_flops": final_reference["total_flops"], "cpu_seconds": final_reference["train_cpu_seconds"],
            "growth_logit_max_error": completion["growth_logit_max_error"],
            "export_logit_max_error": completion["export_logit_max_error"],
            "width": final_reference["small_width"], "small_parameters": final_reference["small_parameters"],
            "full_parameters": final_reference["full_parameters"], "full_steps": final_reference["full_steps"],
            "teacher_steps": final_reference["teacher_steps"],
            **{split: final[split]["accuracy"] for split in SPLITS}}, final_reference


def aggregate(folder, ratios):
    rows, settings = [], set()
    for method in METHODS:
        for ratio in (0,) if method == "A_full" else ratios:
            for seed in SEEDS:
                result, reference = trial(folder, method, ratio, seed)
                rows.append(result)
                settings.add(tuple(reference[key] for key in ("phase_budget", "batch", "replay", "cadence", "examples")))
    if len(settings) != 1:
        raise ValueError("Training or evaluation settings differ across matrix cells")
    baselines = {row["seed"]: row for row in rows if row["method"] == "A_full"}
    write_results(folder / "trials.parquet", rows)
    comparison = []
    for row in rows:
        baseline = baselines[row["seed"]]
        cap = baseline["total_flops"]
        measured = row["first_total"] if row["passed"] else cap
        baseline_cost = baseline["first_total"] if baseline["passed"] else cap
        cost = min(measured, cap)
        fallback = measured if row["passed"] else row["training_flops"] + baseline_cost
        comparison.append({**row, "baseline_passed": baseline["passed"], "baseline_capped_total": baseline_cost,
                           "capped_total": cost, "total_with_fallback": fallback, "paired_difference": cost - baseline_cost,
                           "paired_win": row["passed"] and baseline["passed"] and measured < baseline_cost})
    write_results(folder / "paired_costs.parquet", comparison)
    summary = []
    for method in METHODS:
        for ratio in (0,) if method == "A_full" else ratios:
            group = [row for row in comparison if row["method"] == method and row["ratio"] == ratio]
            robust = all(row["baseline_passed"] and row["passed"] for row in group)
            difference = median(row["paired_difference"] for row in group)
            summary.append({"method": method, "ratio": ratio, "seeds": len(group), "joint_passes": sum(row["passed"] for row in group),
                            "final_passes": sum(row["final_gate"] for row in group),
                            "algebra_phase_passes": sum(row["after_algebra_gate"] for row in group),
                            "logic_phase_passes": sum(row["after_logic_gate"] for row in group),
                            "paired_wins": sum(row["paired_win"] for row in group),
                            "median_paired_capped_difference": difference,
                            "meets_comparison": robust and difference < 0,
                            "small_parameters": group[0]["small_parameters"], "full_parameters": group[0]["full_parameters"],
                            "full_steps": group[0]["full_steps"], "teacher_steps": group[0]["teacher_steps"],
                            **{f"median_{key}": median(row[key] for row in group) for key in ("training_flops", "total_flops",
                                                  "capped_total", "total_with_fallback", "cpu_seconds")},
                            **{f"mean_{key}": mean(row[key] for row in group) for key in SPLITS}})
    write_results(folder / "summary.parquet", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--ratios", nargs="+", type=int, choices=RATIOS, default=RATIOS)
    args = parser.parse_args()
    for row in aggregate(args.output, args.ratios):
        print(f"{row['method']} r{row['ratio']}: {row['joint_passes']}/{row['seeds']} joint passes, "
              f"{row['median_capped_total']/1e9:.2f} capped total GFLOPs, {row['paired_wins']} paired wins")


if __name__ == "__main__":
    main()

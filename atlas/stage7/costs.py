"""Compare paired cost to the gate with explicit treatment of failed attempts."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq

from ..stage2.common import write_results
from ..stage5.algebra import INVERSE
from .data import OUTPUT, STAGE6


def read(folder, name):
    return pq.read_table(folder / f"{name}.parquet").to_pylist()


def cost_to_gate(control, observations, share):
    first = None
    cumulative_write = 0
    for row in observations:
        cumulative_write += row["integration_flops"]
        cold = row["donor_flops"] + cumulative_write + row["controller_flops"]
        warm = row["donor_flops"] + cumulative_write + row["controller_flops"] / share
        if first is None and row["gate"]:
            first = cold, warm, row["step"]
    common, cap, fallback = control
    cold_gate, warm_gate, step = first if first is not None else (None, None, None)
    return {"passed": first is not None, "first_step": step,
            "cold_passed_in_budget": cold_gate is not None and cold_gate <= cap,
            "amortized_passed_in_budget": warm_gate is not None and warm_gate <= cap,
            "cold_capped_total": common + min(cap, cold_gate if cold_gate is not None else cap),
            "amortized_capped_total": common + min(cap, warm_gate if warm_gate is not None else cap),
            "cold_with_fallback": common + (cold_gate if cold_gate is not None else cold + fallback),
            "amortized_with_fallback": common + (warm_gate if warm_gate is not None else warm + fallback)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--stage6", type=Path, default=STAGE6)
    args = parser.parse_args()
    original = read(args.stage6, "compatibility")
    baseline = {(row["domain"], row["seed"], row["split"]): row["accuracy"] for row in original
                if row["condition"] == "expanded_before" and row["divergence"] == 360}
    data = read(args.stage6, "late_controls") + read(args.output, "finetune_f11")
    blocks = defaultdict(dict)
    for row in data:
        if row["condition"] == "matched_finetune_360":
            blocks[row["domain"], row["seed"], row["step"]][row["split"]] = row
    fine = defaultdict(list)
    for (domain, seed, step), scores in blocks.items():
        solve = scores["solve_deep"]
        gate = solve["accuracy"] >= 0.95 and all(scores[split]["accuracy"] >= baseline[domain, seed, split] - 0.05
                                                for split in ("retain_forward", "retain_residual"))
        fine[domain, seed].append((step, solve, gate))
    if len(fine) != 9:
        raise ValueError("Expected all nine paired Stage 5 domain/seed combinations")
    limits, results = {}, []
    for (domain, seed), points in fine.items():
        points.sort(key=lambda row: row[0])
        first = next((row for row in points if row[2]), None)
        latest = points[-1][1]
        common = latest["shared_flops"] + latest["host_divergence_flops"]
        cap = latest["integration_flops"]
        fallback = first[1]["integration_flops"] if first is not None else cap
        limits[domain, seed] = common, cap, fallback, latest["host_divergence_flops"]
        results.append({"method": "fine_tune", "domain": domain, "seed": seed, "passed": first is not None,
                        "first_step": first[0] if first is not None else None, "cold_passed_in_budget": first is not None,
                        "amortized_passed_in_budget": first is not None, **dict.fromkeys(("cold_capped_total",
                        "amortized_capped_total", "cold_with_fallback", "amortized_with_fallback"), common + fallback)})
    cases = defaultdict(list)
    candidates = read(args.output, "transport") + read(args.output, "theta_eval") + read(args.output, "receptive_trajectory")
    for row in candidates:
        if row["mode"] == INVERSE and row["split"] == "solve_deep":
            cases[row["condition"], row["domain"], row["seed"]].append(row)
    for (method, domain, seed), rows in cases.items():
        standard, cap, fallback, native_training = limits[domain, seed]
        host_cost = rows[0]["scaffold_flops"] + rows[0]["divergence_flops"]
        # A compatibility objective can itself change the price of pretraining.
        # Apply the same total cap, and charge a conventional restart if it fails.
        credit = standard - host_cost
        restart = native_training if method.startswith("recipient_") else 0
        compared = cost_to_gate((host_cost, max(0, cap + credit), fallback + restart),
                                sorted(rows, key=lambda row: row["step"]), len(fine))
        results.append({"method": method, "domain": domain, "seed": seed, **compared})
    write_results(args.output / "paired_costs.parquet", results)
    fields = ("cold_capped_total", "amortized_capped_total", "cold_with_fallback", "amortized_with_fallback")
    paired = {(row["domain"], row["seed"]): row["cold_capped_total"] for row in results if row["method"] == "fine_tune"}
    summary = []
    for method in dict.fromkeys(row["method"] for row in results):
        group = [row for row in results if row["method"] == method]
        summary.append({"method": method, "pairs": len(group), "passes": sum(row["passed"] for row in group),
                        "cold_passes_within_budget": sum(row["cold_passed_in_budget"] for row in group),
                        "amortized_passes_within_budget": sum(row["amortized_passed_in_budget"] for row in group),
                        **{f"median_{key}": median(row[key] for row in group) for key in fields},
                        "median_paired_capped_difference": median(row["cold_capped_total"] - paired[row["domain"], row["seed"]]
                                                                  for row in group)})
    write_results(args.output / "cost_summary.parquet", summary)


if __name__ == "__main__":
    main()

"""Check matched compute at early thresholds and raw endpoint replacement."""

import argparse
from pathlib import Path

import pyarrow.parquet as pq

from ..stage2.common import cpu_setup, write_results
from ..stage5.algebra import INVERSE, TEST_DOMAINS
from ..stage5.train import SEEDS
from .experiment import allocated, record, shift_norm, training_rows, weight_delta_prefix
from .models import integrate
from .train import DIVERGENCE, OUTPUT, evaluate, load, save, specialize, tests_for


def run(args):
    cpu_setup()
    ledger = training_rows(args.output)
    compatibility = pq.read_table(args.output / "compatibility.parquet").to_pylist()
    rows, endpoints, matched_benchmark = [], [], []
    for domain in TEST_DOMAINS:
        tests = tests_for(domain, args.examples)
        stage5_tests = tests_for(domain, 256)
        for seed in SEEDS:
            ancestor = load(args.output, domain, "scaffold", seed)
            donor = load(args.output, domain, "donor_solve", seed)
            source = allocated(ledger, domain, seed, "donor_solve")
            for divergence in DIVERGENCE:
                host = load(args.output, domain, f"host_{divergence}", seed, expanded=True)
                native = allocated(ledger, domain, seed, "host", divergence)["flops"]
                observed = [r for r in compatibility if r["domain"] == domain.name and r["seed"] == seed
                            and r["divergence"] == divergence]
                baseline = {r["split"]: r["accuracy"] for r in observed if r["condition"] == "expanded_before"}
                matched_benchmark.extend(record(host, domain, seed, stage5_tests, "expanded_before", 0, divergence,
                                                source["scaffold_flops"], native))
                merged_steps = sorted({r["step"] for r in observed if r["condition"] == "nested_shared"})
                saved_endpoint = False
                for step in merged_steps:
                    trained = donor if step == source["step"] else load(args.output, domain, f"donor_solve_{step}", seed)
                    endpoint = {name: -change for name, change in weight_delta_prefix(host, trained).items()}
                    merged = integrate(host, endpoint)
                    costs = allocated(ledger, domain, seed, "donor_solve", step)
                    measurement = list(record(merged, domain, seed, tests, "replace_donor_prefix", step, divergence,
                                              source["scaffold_flops"], native, costs["flops"],
                                              2 * sum(p.numel() for p in endpoint.values()), donor_seed=seed,
                                              drift=shift_norm(host, ancestor)))
                    endpoints.extend(measurement)
                    if step == source["step"]:
                        rows.extend(measurement)
                    scores = {r["split"]: r["accuracy"] for r in measurement}
                    if (not saved_endpoint and scores["solve_deep"] >= 0.95
                            and all(scores[split] >= baseline[split] - 0.05 for split in ("retain_forward", "retain_residual"))):
                        checkpoint = f"endpoint_gate_{divergence}_{step}"
                        save(args.output, domain, checkpoint, seed, merged)
                        reloaded = load(args.output, domain, checkpoint, seed, expanded=True)
                        native_check = evaluate(reloaded, domain, tests)
                        if any(correct / count != scores[split] for split, (correct, count) in native_check.items()):
                            raise RuntimeError(f"Endpoint checkpoint changed evaluation results for {domain.name} seed={seed}")
                        matched_benchmark.extend(record(reloaded, domain, seed, stage5_tests, "replace_donor_prefix", step,
                                                        divergence, source["scaffold_flops"], native, costs["flops"],
                                                        2 * sum(p.numel() for p in endpoint.values()), donor_seed=seed))
                        saved_endpoint = True
                for step in merged_steps:
                    scores = {r["split"]: r["accuracy"] for r in observed if r["condition"] == "nested_shared" and r["step"] == step}
                    if scores["solve_deep"] < 0.95 or any(scores[split] < baseline[split] - 0.05
                                                         for split in ("retain_forward", "retain_residual")):
                        continue
                    trained = donor if step == source["step"] else load(args.output, domain, f"donor_solve_{step}", seed)
                    updated = {name: -change for name, change in weight_delta_prefix(ancestor, trained).items()}
                    checkpoint = f"native_gate_{divergence}_{step}"
                    save(args.output, domain, checkpoint, seed, integrate(host, updated))
                    loaded = load(args.output, domain, checkpoint, seed, expanded=True)
                    reloaded = evaluate(loaded, domain, tests)
                    if any(correct / count != scores[split] for split, (correct, count) in reloaded.items()):
                        raise RuntimeError(f"Native checkpoint changed evaluation results for {domain.name} seed={seed}")
                    matching = allocated(ledger, domain, seed, "donor_solve", step)
                    matched_benchmark.extend(record(loaded, domain, seed, stage5_tests, "nested_shared", step, divergence,
                                                    source["scaffold_flops"], native, matching["flops"],
                                                    sum(p.numel() for p in updated.values()), donor_seed=seed))
                    break
                if args.endpoints_only or domain not in TEST_DOMAINS[:2] or divergence != args.fine_divergence:
                    continue
                schedule = (15, 30, 45, 56, 57, 60, 75, 90, 105, 120, 150, 170, 171, 180, 240, 360, 480, 720)
                for step, flops, seconds in specialize(host, domain, seed, INVERSE, source["step"], args.batch, schedule):
                    rows.extend(record(host, domain, seed, tests, f"matched_finetune_{divergence}", step, divergence,
                                       source["scaffold_flops"], native, integration=flops, seconds=seconds))
        if not args.endpoints_only:
            write_results(args.output / ("controls.parquet" if args.fine_divergence == 120 else "late_controls.parquet"), rows)
        write_results(args.output / "endpoints.parquet", endpoints)
        write_results(args.output / "stage5_size_audit.parquet", matched_benchmark)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--examples", type=int, default=192)
    parser.add_argument("--batch", type=int, default=84)
    parser.add_argument("--endpoints-only", action="store_true", help="Update endpoint trajectories without rerunning fine-tuning")
    parser.add_argument("--fine-divergence", type=int, choices=DIVERGENCE[1:], default=120)
    args = parser.parse_args()
    if args.examples < 1 or args.batch < 2:
        parser.error("Use positive counts and a batch of at least two")
    run(args)


if __name__ == "__main__":
    main()

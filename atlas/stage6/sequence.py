"""Measure interference as one native host acquires three independent updates."""

import argparse
from pathlib import Path

import pyarrow.parquet as pq
from safetensors.torch import load_model
import torch

from ..stage2.common import cpu_setup, write_results
from ..stage5.algebra import TEST_DOMAINS
from ..stage5.train import SEEDS
from .controller import GainPredictor, Pair, describe
from .experiment import allocated, record, shift_norm, training_rows
from .models import integrate, weight_delta
from .train import DIVERGENCE, OUTPUT, load, save, tests_for


CAPABILITIES = ("solve", "logic_chain", "quadratic_chain")


def run(args):
    cpu_setup()
    domain = TEST_DOMAINS[0]
    tests = tests_for(domain, args.examples, extras=True)
    ledger = training_rows(args.output)
    controller = GainPredictor().eval()
    load_model(controller, args.output / "controllers" / "task_delta.safetensors")
    fit = next(row for row in pq.read_table(args.output / "controller_training.parquet").to_pylist()
               if row["condition"] == "task_delta")
    controller_prior = sum(fit[name] for name in ("source_flops", "feature_flops", "training_flops"))
    rows = []
    for seed in SEEDS:
        origin = load(args.output, domain, "scaffold", seed)
        donors = {name: load(args.output, domain, f"donor_{name}", seed) for name in CAPABILITIES}
        costs = {name: allocated(ledger, domain, seed, f"donor_{name}") for name in CAPABILITIES}
        shared = costs["solve"]["scaffold_flops"]
        for divergence in (0, DIVERGENCE[-1]):
            initial = load(args.output, domain, f"host_{divergence}", seed, expanded=True)
            continued = allocated(ledger, domain, seed, "host", divergence)["flops"]
            rows.extend({**r, "acquired": "none", "controller_prior_flops": 0, "cold_total_flops": r["total_flops"]}
                        for r in record(initial, domain, seed, tests, "before", 0, divergence,
                                                                 shared, continued, drift=shift_norm(initial, origin)))
            for method in ("individual_delta", "sequential_delta", "sequential_controller"):
                host = initial
                spent, integration = 0, 0
                for round_number, (name, donor) in enumerate(donors.items(), 1):
                    if method == "individual_delta":
                        host, spent, integration = initial, 0, 0
                    spent += costs[name]["flops"]
                    direction = weight_delta(donor, origin)
                    gains = None
                    if method == "sequential_controller":
                        pair = Pair(domain, seed, divergence, host, donor, origin, origin)
                        direction, features, prepare = describe(pair, "task_delta", None)
                        with torch.no_grad():
                            gains = controller(features)
                        integration += prepare + controller.work()
                    integration += 2 * sum(value.numel() for value in direction.values())
                    host = integrate(host, direction, gains)
                    prior = controller_prior if method == "sequential_controller" else 0
                    rows.extend({**r, "acquired": name, "controller_prior_flops": prior,
                                 "cold_total_flops": r["total_flops"] + prior}
                                for r in record(host, domain, seed, tests, method, round_number,
                                                                         divergence, shared, continued, spent, integration,
                                                                         donor_seed=seed, drift=shift_norm(host, origin)))
                if method != "individual_delta":
                    save(args.output, domain, f"{method}_{divergence}", seed, host)
            print(f"Sequential acquisition seed={seed}, divergence={divergence}", flush=True)
    write_results(args.output / "sequence.parquet", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--examples", type=int, default=192)
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("Examples must be positive")
    run(args)


if __name__ == "__main__":
    main()

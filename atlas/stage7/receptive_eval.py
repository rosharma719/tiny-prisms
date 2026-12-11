"""Measure early donor transfers into recipients trained for compatibility."""

import argparse
from pathlib import Path

import pyarrow.parquet as pq

from ..stage2.common import cpu_setup, write_results
from ..stage5.algebra import TEST_DOMAINS
from ..stage5.train import SEEDS
from ..stage6.experiment import training_rows
from ..stage6.train import evaluate, load, save, tests_for
from .data import DONOR_STEPS, NATIVE, OUTPUT, STAGE6, SPLIT, make_case, passed
from .experiment import record
from .transport import compile_host


POLICIES = ("freeze_shared", "activation_anchor", "meta_receptive")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--stage6", type=Path, default=STAGE6)
    parser.add_argument("--examples", type=int, default=192)
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("Examples must be positive")
    cpu_setup()
    ledger = training_rows(args.stage6)
    learned = pq.read_table(args.output / "pretraining.parquet").to_pylist()
    fits = {(row["policy"], row["domain"], row["seed"]): row for row in learned if row["split"] == "solve_deep"}
    output = []
    for domain in TEST_DOMAINS:
        tests = tests_for(domain, args.examples)
        for seed in SEEDS:
            standard = evaluate(load(args.stage6, domain, "host_360", seed, expanded=True), domain, tests)
            for policy in POLICIES:
                host = load(args.output, domain, f"recipient_{policy}", seed, expanded=True)
                own = evaluate(host, domain, tests)
                fit = fits[policy, domain.name, seed]
                saved = False
                for step in DONOR_STEPS:
                    case = make_case(args.stage6, ledger, domain, seed, snapshot=step, host=host)
                    compiled = compile_host(case, "plain_delta", NATIVE)
                    scores = evaluate(compiled.model, domain, tests)
                    eligible = fit["native_floor"] and passed(scores, own) and passed(scores, standard)
                    readings = record(case, f"recipient_{policy}", compiled, scores, standard,
                                      evaluate(case.donor, domain, tests), 0.0, controller=fit["meta_flops"])
                    output.extend({**row, "gate": eligible, "divergence_flops": fit["native_training_flops"],
                                   "own_pretransfer": own[row["split"]][0] / own[row["split"]][1]} for row in readings)
                    if eligible and not saved:
                        save(args.output, domain, f"native_{policy}_{step}", seed, compiled.model)
                        saved = True
    write_results(args.output / "receptive_trajectory.parquet", output)


if __name__ == "__main__":
    main()

"""Complete the matched fine-tuning cohort for the held-out F11 field."""

import argparse
from pathlib import Path

from ..stage2.common import cpu_setup, write_results
from ..stage5.algebra import INVERSE, TEST_DOMAINS
from ..stage5.train import SEEDS
from ..stage6.experiment import record, training_rows
from ..stage6.train import specialize, tests_for
from .data import DIVERGENCE, OUTPUT, STAGE6, make_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--stage6", type=Path, default=STAGE6)
    parser.add_argument("--examples", type=int, default=192)
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("Examples must be positive")
    cpu_setup()
    domain = TEST_DOMAINS[-1]
    ledger = training_rows(args.stage6)
    tests = tests_for(domain, args.examples)
    rows = []
    schedule = (15, 30, 45, 56, 57, 60, 75, 90, 105, 120, 150, 170, 171, 180, 240, 360, 480, 720)
    for seed in SEEDS:
        case = make_case(args.stage6, ledger, domain, seed)
        for step, flops, seconds in specialize(case.host, domain, seed, INVERSE, case.donor_step, 84, schedule):
            rows.extend(record(case.host, domain, seed, tests, "matched_finetune_360", step, DIVERGENCE,
                               case.shared_flops, case.divergence_flops, integration=flops, seconds=seconds))
        print(f"Paired F11 fine-tuning seed={seed}", flush=True)
        write_results(args.output / "finetune_f11.parquet", rows)


if __name__ == "__main__":
    main()

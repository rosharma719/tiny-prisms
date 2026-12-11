"""Check sequential transport with retention of previously integrated tasks."""

import argparse
from dataclasses import replace
from pathlib import Path

import pyarrow.parquet as pq
from safetensors.torch import load_model
import torch

from ..stage2.common import cpu_setup, write_results
from ..stage5.algebra import INVERSE, TEST_DOMAINS
from ..stage5.train import SEEDS
from ..stage6.experiment import training_rows
from ..stage6.models import LOGIC, QUADRATIC
from ..stage6.train import evaluate, load, save, tests_for
from .data import NATIVE, OUTPUT, SPLIT, STAGE6, make_case, passed
from .theta import TransportPredictor, compile_theta
from .transport import compile_host


ORDER = (INVERSE, LOGIC, QUADRATIC)
METHODS = ("plain_delta", "prefix_replace", "prefix_keep_prior_heads", "fisher", "jacobian_endpoint",
           "jacobian_prefix_repair", "theta_nonlinear", "receptive_plain_delta")


@torch.no_grad()
def preserve_heads(compiled, old_model, acquired):
    for mode in acquired:
        compiled.readouts[mode].load_state_dict(old_model.readouts[mode].state_dict())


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
    theta = TransportPredictor().eval()
    load_model(theta, args.output / "controllers" / "theta_nonlinear.safetensors")
    learned = next(row for row in pq.read_table(args.output / "theta_training.parquet").to_pylist()
                   if row["condition"] == "theta_nonlinear")
    policy = pq.read_table(args.output / "plasticity_policy.parquet").to_pylist()[0]
    domain = TEST_DOMAINS[0]
    tests = tests_for(domain, args.examples, extras=True)
    rows = []
    for seed in SEEDS:
        cases = {mode: make_case(args.stage6, ledger, domain, seed, mode) for mode in ORDER}
        standard = evaluate(cases[INVERSE].host, domain, tests)
        for method in METHODS:
            host = (load(args.output, domain, "recipient_meta_receptive", seed, expanded=True)
                    if method == "receptive_plain_delta" else cases[INVERSE].host)
            initial = evaluate(host, domain, tests)
            old, prior_flops, integration_flops = [], 0, 0
            upstream = 0
            if method == "theta_nonlinear":
                upstream = learned["source_flops"] + learned["fit_flops"]
            if method == "receptive_plain_delta":
                upstream = policy["source_flops"] + policy["meta_flops"]
            for phase, mode in enumerate(ORDER, 1):
                case = replace(cases[mode], host=host)
                before = evaluate(host, domain, tests)
                retained = (*NATIVE, *old)
                if method == "theta_nonlinear":
                    compiled = compile_theta(case, theta)
                else:
                    rule = {"prefix_keep_prior_heads": "prefix_replace", "receptive_plain_delta": "plain_delta"}.get(method, method)
                    compiled = compile_host(case, rule, retained)
                    if method == "prefix_keep_prior_heads":
                        preserve_heads(compiled.model, host, old)
                host = compiled.model
                current = evaluate(host, domain, tests)
                prior_flops += case.donor_flops
                integration_flops += compiled.flops
                gate = (passed(current, before, mode, retained)
                        and all(current[SPLIT[key]][0] / current[SPLIT[key]][1] >= standard[SPLIT[key]][0] / standard[SPLIT[key]][1] - 0.05
                                for key in NATIVE))
                all_acquired = all(current[SPLIT[key]][0] / current[SPLIT[key]][1] >= 0.95 for key in (*old, mode))
                donor_score = evaluate(case.donor, domain, {SPLIT[mode]: tests[SPLIT[mode]]})[SPLIT[mode]]
                for split, (correct, count) in current.items():
                    rows.append({"seed": seed, "condition": method, "sequence_step": phase, "mode": mode,
                                 "split": split, "correct": correct, "examples": count, "accuracy": correct / count,
                                 "before": before[split][0] / before[split][1], "initial": initial[split][0] / initial[split][1],
                                 "donor": donor_score[0] / donor_score[1], "gate": gate, "all_acquired": all_acquired,
                                 "donor_flops": prior_flops, "integration_flops": integration_flops, "controller_flops": upstream,
                                 "cold_total_flops": prior_flops + integration_flops + upstream + case.shared_flops + case.divergence_flops})
                old.append(mode)
            save(args.output, domain, f"sequence_{method}", seed, host)
        print(f"Sequential transport evaluated on F7 seed={seed}", flush=True)
    write_results(args.output / "sequence.parquet", rows)


if __name__ == "__main__":
    main()

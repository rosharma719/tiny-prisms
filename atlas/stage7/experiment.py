"""Evaluate transport on diverged hosts and held-out mathematical families."""

import argparse
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch

from ..stage2.common import cpu_setup, write_results
from ..stage5.algebra import INVERSE, TEST_DOMAINS
from ..stage5.train import SEEDS
from ..stage6.experiment import training_rows
from ..stage6.models import LOGIC, QUADRATIC
from ..stage6.train import evaluate, save, tests_for
from .alignment import permute
from .data import DONOR_STEPS, NATIVE, OUTPUT, SPLIT, STAGE6, make_case, passed
from .transport import METHODS, Transport, compile_host


def record(case, method, compiled, scores, before, donor_scores, seconds, controller=0, retained=NATIVE):
    success = passed(scores, before, case.mode, retained)
    capability, examples = donor_scores[SPLIT[case.mode]]
    for split, (correct, count) in scores.items():
        yield {"domain": case.domain.name, "seed": case.seed, "mode": case.mode, "step": case.donor_step,
               "condition": method, "split": split, "examples": count, "correct": correct, "accuracy": correct / count,
               "before": before[split][0] / before[split][1], "donor": capability / examples, "gate": success,
               "unlabeled_calibration": compiled.unlabeled, "retention_labels": compiled.retention_labels,
               "scaffold_flops": case.shared_flops, "divergence_flops": case.divergence_flops,
               "donor_flops": case.donor_flops, "integration_flops": compiled.flops,
               "controller_flops": controller, "seconds": seconds, "calibration_initial_error": compiled.initial_error,
               "calibration_final_error": compiled.final_error}


def gauge_probe(args, ledger):
    rows = []
    domain = TEST_DOMAINS[0]
    tests = tests_for(domain, args.examples)
    for seed in SEEDS:
        clean = make_case(args.stage6, ledger, domain, seed, divergence=0)
        gauge = deepcopy(clean.host)
        generator = torch.Generator().manual_seed(90100 + seed)
        ff = torch.randperm(gauge.encoder.linear1.out_features, generator=generator)
        heads = torch.tensor([1, 0])
        gauge.load_state_dict(permute(gauge.state_dict(), ff, heads))
        case = replace(clean, host=gauge.eval())
        before = evaluate(clean.host, domain, tests)
        gauge_before = evaluate(gauge, domain, tests)
        if gauge_before != before:
            raise RuntimeError("The synthetic parameter permutation changed the unadapted function")
        donor = evaluate(case.donor, domain, tests)
        for method in ("plain_delta", "weight_permutation", "activation_alignment"):
            start = perf_counter()
            native = compile_host(case, method, NATIVE)
            rows.extend(record(case, method, native, evaluate(native.model, domain, tests), before, donor, perf_counter() - start))
    return rows


def run(args):
    cpu_setup()
    ledger = training_rows(args.stage6)
    rows = []
    for domain in TEST_DOMAINS:
        extras = domain == TEST_DOMAINS[0]
        tests = tests_for(domain, args.examples, extras=extras)
        for seed in SEEDS:
            for mode in ((INVERSE, LOGIC, QUADRATIC) if extras else (INVERSE,)):
                checkpoints = DONOR_STEPS if mode == INVERSE else (DONOR_STEPS[-1],)
                best = set()
                for step in checkpoints:
                    case = make_case(args.stage6, ledger, domain, seed, mode, step)
                    initial, donor = (evaluate(model, domain, tests) for model in (case.host, case.donor))
                    for method in METHODS:
                        start = perf_counter()
                        compiled = compile_host(case, method, NATIVE)
                        seconds = perf_counter() - start
                        scores = evaluate(compiled.model, domain, tests)
                        rows.extend(record(case, method, compiled, scores, initial, donor, seconds))
                        if method not in best and passed(scores, initial, mode):
                            save(args.output, domain, f"native_{method}_{mode}_{step}", seed, compiled.model)
                            best.add(method)
                print(f"{domain.name} seed={seed} mode={mode}: {', '.join(sorted(best)) or 'no gate pass'}", flush=True)
        write_results(args.output / "transport.parquet", rows)
    write_results(args.output / "gauge.parquet", gauge_probe(args, ledger))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--stage6", type=Path, default=STAGE6)
    parser.add_argument("--examples", type=int, default=192)
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("Examples must be positive")
    run(args)


if __name__ == "__main__":
    main()

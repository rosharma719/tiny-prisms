"""Reload a single native host and separate readout changes from shared body changes."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from safetensors.torch import load_model
import torch

from ..stage2.common import cpu_setup, write_results
from .algebra import INVERSE, TEST_DOMAINS, episode
from .models import AlgebraHost, evaluate_equation, tables_for
from .train import OUTPUT, SEEDS, load_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--examples", type=int, default=256)
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("Examples must be positive")
    cpu_setup()
    domain = TEST_DOMAINS[0]
    cases = episode(np.random.default_rng([78000, domain.prime, 1]), domain, args.examples, "solve_deep")
    rows = []
    methods = ("A_finetune", "B_distill", "E_convert_then_integrate", "F_weight_only", "G_integrate_then_tune",
               "A_extended", "B_extended", "E_host_anchored_NoT")
    with torch.inference_mode():
        for seed in SEEDS:
            base = load_source(args.output, domain, "host", seed)
            for method in methods:
                adapted = AlgebraHost().eval()
                load_model(adapted, args.output / "native" / domain.name / f"{method}-{seed}.safetensors")
                head_only = deepcopy(base)
                head_only.readouts[INVERSE].load_state_dict(adapted.readouts[INVERSE].state_dict())
                body_only = deepcopy(adapted)
                body_only.readouts[INVERSE].load_state_dict(base.readouts[INVERSE].state_dict())
                for intervention, model in (("complete_host", adapted), ("keep_only_solver_readout_update", head_only),
                                            ("revert_solver_readout_update", body_only)):
                    tables = tables_for(model, None, domain, (INVERSE,))
                    predicted = evaluate_equation(tables, cases, domain.prime).argmax(-1)
                    correct = predicted.eq(cases.target).sum().item()
                    rows.append({"domain": domain.name, "method": method, "seed": seed, "intervention": intervention,
                                 "correct": correct, "examples": len(cases.target), "accuracy": correct / len(cases.target)})
    write_results(args.output / "internal_audit.parquet", rows)


if __name__ == "__main__":
    main()

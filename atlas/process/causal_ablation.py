"""Separate the effect of causal support evidence from intervention training losses."""

import argparse
import json
from pathlib import Path

import torch

from .experiment import fit, fit_per_program, scores
from .models import ARCHITECTURES
from .tasks import Lab


def run(args):
    torch.set_num_threads(1)
    lab = Lab()
    results = []
    for seed in args.seeds:
        rng = torch.Generator().manual_seed(seed + 100_000)
        programs = lab.pairs[torch.randperm(len(lab.pairs), generator=rng)[:args.pairs]].flatten(0, 1)
        support, trace, interventions, _ = lab.sample(
            programs, args.shots, args.eval_queries, rng, evaluation=True, paired=True
        )
        conditions = {}
        for evidence in ("trace", "causal"):
            for objective in (False, True):
                name = f"{evidence}_evidence_{'with' if objective else 'without'}_causal_loss"
                print(f"seed {seed}: {name}", flush=True)
                model = fit(lab, evidence, args, seed, causal_loss=objective)
                with torch.no_grad():
                    code = model.encoder(support, evidence)
                    conditions[name] = {
                        arch.name: scores(lab, arch.transition, model.weights(code, index),
                                          programs, trace, interventions, True)
                        for index, arch in enumerate(ARCHITECTURES)
                    }
        conditions["causal_distillation"] = {
            arch.name: scores(
                lab, arch.transition,
                fit_per_program(arch, support, args.adapt_steps, True, seed, True, causal=True),
                programs, trace, interventions, True,
            )
            for arch in ARCHITECTURES
        }
        results.append({"seed": seed, "conditions": conditions})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--adapt-steps", type=int, default=80)
    parser.add_argument("--seeds", type=int, nargs="+", default=[44])
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--eval-queries", type=int, default=32)
    parser.add_argument("--out", type=Path, default=Path("runs/process/causal-ablation.json"))
    parser.set_defaults(shots=12, train_queries=6, batch=24)
    args = parser.parse_args()
    if min(args.steps, args.adapt_steps, args.pairs, args.eval_queries) < 1 or args.eval_queries > 125:
        parser.error("use positive budgets and at most 125 evaluation queries")
    results = run(args)
    settings = {key: value for key, value in vars(args).items() if key != "out"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"settings": settings, "runs": results}, indent=2) + "\n")
    print(args.out, flush=True)


if __name__ == "__main__":
    main()

"""Condition both scales on local witnesses to localize the qualification failure."""

import argparse
from pathlib import Path
from time import perf_counter

from safetensors.torch import load_model, save_model
import torch
from torch.nn import functional as F

from ..stage2.common import cpu_setup, write_results
from ..stage5.algebra import INVERSE, TEST_DOMAINS, transition_grid
from ..stage5.models import tables_for
from ..stage5.train import OUTPUT as STAGE5, load_source
from .model import WitnessReasoner, matmul_flops
from .tasks import PRIME, algebra_grid
from .train import OUTPUT, SEEDS, WIDTHS, balanced_loss, score, suite, train_data


THRESHOLDS = (-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0)


@torch.inference_mode()
def arithmetic_table(stage5, seed, exact):
    domain = TEST_DOMAINS[-1]
    cases, expected = algebra_grid()
    a, b, y = cases.T
    table = torch.zeros((PRIME,) * 4)
    if exact:
        prediction = F.one_hot(expected, PRIME).float()
    else:
        model = load_source(stage5, domain, "specialist", seed)
        transitions = tables_for(None, model, domain, (INVERSE,))[INVERSE]
        # Apply the specialist's two learned atomic moves to each affine equation.
        shifted = transitions[torch.ones_like(a), b, y]
        prediction = torch.bmm(shifted.unsqueeze(1), transitions[a, torch.zeros_like(b)]).squeeze(1)
    table[a, b, y] = prediction
    accuracy = prediction.argmax(-1).eq(expected).float().mean().item()
    # The training graph has to gather rows from this table during autograd.
    return table, accuracy


def threshold_choice(rows):
    choices = {key: [row for row in rows if row["threshold"] == key] for key in THRESHOLDS}
    threshold = max(choices, key=lambda key: (min(row["paired_accuracy"] for row in choices[key]),
                                               sum(row["accuracy"] for row in choices[key])))
    return threshold, min(row["paired_accuracy"] for row in choices[threshold])


def fit(args, width, seed, method, valid, test):
    table, local = arithmetic_table(args.stage5, seed, method == "exact_witness")
    table = table.clone()

    def evidence(inputs):
        a, b, y = inputs.unbind(dim=-1)
        return table[a, b, y]

    torch.manual_seed(92400 + seed)
    model = WitnessReasoner(width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.rate)
    folder = args.output / "checkpoints"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{method}-w{width}-s{seed}.safetensors"
    trace = []
    best, threshold = -1, 0.0
    best_step, best_flops, seconds, flops = 0, 0, 0.0, 0
    for step in range(1, args.steps + 1):
        start = perf_counter()
        model.train()
        data = train_data("C", step, seed, args.batch)
        optimizer.zero_grad(set_to_none=True)
        balanced_loss(model.prove_from_witnesses(data, evidence(data.equations)), data.proof, data.source).backward()
        optimizer.step()
        seconds += perf_counter() - start
        flops += 3 * matmul_flops(model, "witness", len(data.goal), data.edges.shape[1])
        if step % 100 and step != args.steps:
            continue
        sampled = score(model, valid, "C", evidence=evidence, thresholds=THRESHOLDS)
        response, value = threshold_choice(sampled)
        if value > best:
            threshold, best, best_step, best_flops = response, value, step, flops
            save_model(model.eval(), path)
        trace.extend({"method": method, "width": width, "seed": seed, "step": step, "set": "validation",
                      "local_affine_accuracy": local, "estimated_flops": flops, "seconds": seconds, **row}
                     for row in sampled if row["threshold"] == response)
    load_model(model, path)
    results = score(model, test, "C", evidence=evidence, thresholds=(threshold,))
    trace.extend({"method": method, "width": width, "seed": seed, "step": best_step, "set": "test",
                  "local_affine_accuracy": local, "estimated_flops": best_flops, "seconds": seconds, **row} for row in results)
    print(f"{method} w={width} seed={seed}: local affine {local:.1%}; proof pairs worst "
          f"{min(row['paired_accuracy'] for row in results):.1%}", flush=True)
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--stage5", type=Path, default=STAGE5)
    parser.add_argument("--steps", type=int, default=1100)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--examples", type=int, default=128, help="Matched pairs per evaluation cell")
    parser.add_argument("--rate", type=float, default=0.008)
    parser.add_argument("--methods", nargs="+", choices=("exact_witness", "learned_witness"), default=("exact_witness", "learned_witness"))
    args = parser.parse_args()
    if min(args.steps, args.examples) < 1 or args.batch < 2 or args.batch % 2 or args.rate <= 0:
        parser.error("Use positive counts and learning rate, and an even training batch")
    cpu_setup()
    validation, test = suite(92600, args.examples), suite(92700, args.examples)
    rows = []
    for method in args.methods:
        for width in WIDTHS:
            for seed in SEEDS:
                rows.extend(fit(args, width, seed, method, validation, test))
                write_results(args.output / "witness_control.parquet", rows)


if __name__ == "__main__":
    main()

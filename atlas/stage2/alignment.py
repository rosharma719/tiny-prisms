"""Fit clean-state adapters and test cross-architecture counterfactuals."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..binding import binding_signatures, training_batch
from ..mechanisms import counterfactuals
from .common import DEFAULT_OUTPUT, DEFAULT_RUN, DIRECTIONS, atlas_config, cpu_setup, specialist, state, write_results


def affine_fit(source, target, rank=None):
    source_mean, target_mean = source.mean(0), target.mean(0)
    x, y = source - source_mean, target - target_mean
    penalty = 0.1 * torch.eye(source.shape[1])
    weight = torch.linalg.solve(x.T @ x + penalty, x.T @ y)
    if rank is not None:
        u, singular, vh = torch.linalg.svd(weight, full_matrices=False)
        weight = (u[:, :rank] * singular[:rank]) @ vh[:rank]
    bias = target_mean - source_mean @ weight
    return lambda activation: activation @ weight + bias


def nonlinear_fit(source, target, seed, epochs):
    torch.manual_seed(seed)
    width = source.shape[1]
    residual = nn.Sequential(nn.Linear(width, width + width // 2), nn.GELU(), nn.Linear(width + width // 2, width))
    nn.init.zeros_(residual[-1].weight)
    nn.init.zeros_(residual[-1].bias)
    affine = affine_fit(source, target)
    optimizer = torch.optim.AdamW(residual.parameters(), lr=0.003)
    for _ in range(epochs):
        for batch in torch.randperm(len(source)).split(256):
            optimizer.zero_grad(set_to_none=True)
            estimate = affine(source[batch]) + residual(source[batch])
            F.mse_loss(estimate, target[batch]).backward()
            optimizer.step()
    return lambda activation: affine(activation) + residual(activation)


def apply_delta(receiver, donor, edited_donor, adapter):
    return receiver + (adapter(edited_donor) - adapter(donor))


@torch.no_grad()
def score(source, receiver, cases, map_state, method):
    donor_clean, receiver_clean = state(source, cases.original), state(receiver, cases.original)
    pairs = (
        ("clean_swap", cases.original, cases.target),
        ("query_delta", cases.changed_query, cases.alternate_target),
        ("matched_value_delta", cases.changed_binding, cases.replacement_target),
        ("distractor_delta", cases.changed_distractors, cases.target),
    )
    for condition, edited, expected in pairs:
        if method == "native":
            activation = state(receiver, edited)
        elif method == "unpatched":
            activation = receiver_clean
        elif condition == "clean_swap":
            activation = map_state(donor_clean)
        else:
            activation = apply_delta(receiver_clean, donor_clean, state(source, edited), map_state)
        predicted = receiver.output(activation).argmax(dim=1)
        yield condition, predicted.eq(expected).sum().item()


def run(args):
    cpu_setup()
    config, _ = atlas_config(args.run)
    width = config["width"]
    probes = {length: counterfactuals(np.random.default_rng([21000, length]), args.examples, length)
              for length in (max(config["train_lengths"]), max(config["ood_lengths"]))}
    held_out = {
        length: binding_signatures(torch.cat((cases.original, cases.changed_query, cases.changed_binding,
                                              cases.changed_distractors)))
        for length, cases in probes.items()
    }
    rows = []
    for seed in config["seeds"]:
        training_states = {model: [] for model in DIRECTIONS[0]}
        models = {name: specialist(args.run, config, name, seed) for name in training_states}
        with torch.no_grad():
            for length in config["train_lengths"]:
                rng = np.random.default_rng([20000, seed, length])
                excluded = held_out.get(length, np.empty(0, dtype=f"V{length}"))
                inputs, _ = training_batch(rng, args.fit_examples, length, excluded)
                for name, model in models.items():
                    training_states[name].append(state(model, inputs))
        for donor, recipient in DIRECTIONS:
            x, y = (torch.cat(training_states[name]) for name in (donor, recipient))
            # Shuffle independently within each length so the control retains length statistics.
            rng = np.random.default_rng([22000, seed])
            shuffled = torch.cat([chunk.roll(int(rng.integers(1, len(chunk))), dims=0)
                                  for chunk in training_states[recipient]])
            methods = {
                "linear": lambda: affine_fit(x, y),
                "low_rank": lambda: affine_fit(x, y, rank=min(8, width // 2)),
                "nonlinear": lambda: nonlinear_fit(x, y, seed, args.epochs),
                "shuffled_linear": lambda: affine_fit(x, shuffled),
                "shuffled_nonlinear": lambda: nonlinear_fit(x, shuffled, seed, args.epochs),
                "native": lambda: None,
                "unpatched": lambda: None,
            }
            for method, fit in methods.items():
                start = perf_counter()
                adapter = fit()
                fit_seconds = perf_counter() - start if adapter is not None else 0
                for length, cases in probes.items():
                    for condition, correct in score(models[donor], models[recipient], cases, adapter, method):
                        rows.append({"donor": donor, "recipient": recipient, "training_seed": seed,
                                     "method": method, "condition": condition, "length": length,
                                     "examples": args.examples, "correct": correct, "accuracy": correct / args.examples,
                                     "fit_examples": len(x) if adapter is not None else 0, "fit_seconds": fit_seconds,
                                     "fit_epochs": args.epochs if "nonlinear" in method else None, "probe_seed": 21000})
    write_results(args.output / "alignment.parquet", rows)
    print(f"Wrote {len(rows)} cross-architecture measurements to {args.output / 'alignment.parquet'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fit-examples", type=int, default=2048, help="Clean cases per training length")
    parser.add_argument("--examples", type=int, default=1024, help="Held-out cases per length")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.fit_examples < 2 or min(args.examples, args.epochs) < 1:
        parser.error("Use at least two fit examples per length and positive probe and epoch counts")
    run(args)


if __name__ == "__main__":
    main()

"""Prepare independently trained hosts and algebra specialists for transfer."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import load_model, save_model
import torch
from torch.nn import functional as F

from ..stage2.common import cpu_setup, write_results
from .algebra import FORWARD, INVERSE, RESIDUAL, SOURCE_DOMAINS, TEST_DOMAINS, sample_transitions, transition_grid
from .models import AlgebraHost, AlgebraSpecialist, matrix_flops


OUTPUT = Path("runs/stage5")
KINDS = {"host": AlgebraHost, "specialist": AlgebraSpecialist}
SEEDS = (0, 1, 2)
SOURCE_SEEDS = (0, 1)


def weight_path(folder, domain, kind, seed, snapshot="final"):
    return folder / "sources" / domain.name / f"{kind}-{seed}-{snapshot}.safetensors"


def load_source(folder, domain, kind, seed, snapshot="final"):
    model = KINDS[kind]()
    load_model(model, weight_path(folder, domain, kind, seed, snapshot))
    return model.eval()


def train_source(folder, domain, kind, seed, steps, batch):
    torch.manual_seed(74000 + seed + (0 if kind == "host" else 100))
    model = KINDS[kind]()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006)
    rng = np.random.default_rng([74100, domain.prime, seed, int(kind == "specialist")])
    modes = (FORWARD, RESIDUAL) if kind == "host" else (INVERSE,)
    tests = {mode: transition_grid(domain, mode) for mode in modes}
    elapsed = 0.0
    for step in range(1, steps + 1):
        started = perf_counter()
        model.train()
        mode = modes[(step - 1) % len(modes)]
        data = sample_transitions(rng, domain, batch, mode)
        optimizer.zero_grad(set_to_none=True)
        logits = model(data.inputs, mode) if kind == "host" else model(data.inputs)
        F.cross_entropy(logits[:, :domain.prime], data.target).backward()
        optimizer.step()
        elapsed += perf_counter() - started
        if step not in (steps // 2, steps):
            continue
        snapshot = "final" if step == steps else "early"
        path = weight_path(folder, domain, kind, seed, snapshot)
        path.parent.mkdir(parents=True, exist_ok=True)
        model.eval()
        save_model(model, path)
        with torch.inference_mode():
            for mode, cases in tests.items():
                logits = model(cases.inputs, mode) if kind == "host" else model(cases.inputs)
                accuracy = logits[:, :domain.prime].argmax(-1).eq(cases.target).float().mean().item()
                yield {"domain": domain.name, "prime": domain.prime, "kind": kind, "seed": seed, "step": step,
                       "snapshot": snapshot, "mode": mode, "accuracy": accuracy, "examples": step * batch,
                       "estimated_flops": 3 * batch * step * matrix_flops(kind), "seconds": elapsed,
                       "parameters": sum(param.numel() for param in model.parameters())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--host-steps", type=int, default=700)
    parser.add_argument("--specialist-steps", type=int, default=550)
    parser.add_argument("--batch", type=int, default=96)
    args = parser.parse_args()
    if min(args.host_steps, args.specialist_steps, args.batch) < 1:
        parser.error("Training counts must be positive")
    cpu_setup()
    rows = []
    for domain in (*SOURCE_DOMAINS, *TEST_DOMAINS):
        for seed in SEEDS if domain in TEST_DOMAINS else SOURCE_SEEDS:
            for kind, steps in (("host", args.host_steps), ("specialist", args.specialist_steps)):
                results = list(train_source(args.output, domain, kind, seed, steps, args.batch))
                rows.extend(results)
                final = [row["accuracy"] for row in results if row["snapshot"] == "final"]
                print(f"{domain.name} {kind} seed={seed} atomic: " + ", ".join(f"{value:.1%}" for value in final), flush=True)
        write_results(args.output / "sources.parquet", rows)


if __name__ == "__main__":
    main()

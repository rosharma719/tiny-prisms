"""Host-anchored NoT control with matched extended fine-tuning and distillation."""

import argparse
from copy import deepcopy
from math import cos, pi
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import save_model
import torch
from torch.nn import functional as F

from ..stage2.common import cpu_setup, write_results
from .algebra import INVERSE, SPLITS, TEST_DOMAINS, WIDTH, episode, sample_transitions, transition_grid
from .controller import source_costs
from .experiment import distillation_loss, measure
from .models import matrix_flops
from .train import OUTPUT, SEEDS, load_source


CONDITIONS = ("A_extended", "B_extended", "E_host_anchored_NoT")


@torch.no_grad()
def align_guide(host, donor, domain):
    """Fit a clean activation bridge into the recipient's current representation coordinates."""
    inputs = transition_grid(domain, INVERSE).inputs
    source = donor.represent(inputs)
    recipient = host.represent(inputs)
    design = torch.cat((source, torch.ones_like(source[:, :1])), dim=1)
    fit = torch.linalg.solve(design.T @ design + 0.2 * torch.eye(WIDTH + 1), design.T @ recipient)
    cost = len(inputs) * (matrix_flops("host") + matrix_flops("specialist") + 4 * (WIDTH + 1)**2) + 2 * (WIDTH + 1)**3
    return fit, cost


def train(args, domain, source, donor, seed, method):
    host = deepcopy(source)
    optimizer = torch.optim.AdamW(host.parameters(), lr=0.004)
    started = perf_counter()
    bridge, flops = align_guide(host, donor, domain) if method == "E_host_anchored_NoT" else (None, 0)
    seconds = perf_counter() - started
    for step in range(1, args.steps + 1):
        started = perf_counter()
        host.train()
        for group in optimizer.param_groups:
            group["lr"] = 0.0007 + 0.0033 * (1 + cos(pi * step / args.steps)) / 2
        rng = np.random.default_rng([77000, domain.prime, seed, step])
        query = sample_transitions(rng, domain, args.batch, INVERSE)
        rehearsal = sample_transitions(rng, domain, args.batch // 2, step % 2)
        optimizer.zero_grad(set_to_none=True)
        states = host.represent(query.inputs)
        hidden = states
        alignment = 0
        flops += 3 * (len(query.inputs) + len(rehearsal.inputs)) * matrix_flops("host")
        if method != "A_extended":
            with torch.no_grad():
                guide = donor.represent(query.inputs)
                targets = donor.readout(guide)[:, :domain.prime]
                if bridge is not None and step < args.steps / 3:
                    aligned = guide @ bridge[:-1] + bridge[-1]
            flops += len(query.inputs) * matrix_flops("specialist")
            if bridge is not None and step < args.steps / 3:
                probability = 0.25 + 2.25 * step / args.steps
                keep = torch.from_numpy(rng.random((len(query.inputs), 1)) < probability)
                hidden = torch.where(keep, states, aligned)
                alignment = 0.05 * F.mse_loss(states, aligned)
                flops += 2 * len(query.inputs) * WIDTH**2
        logits = host.logits(hidden, INVERSE)[:, :domain.prime]
        if method == "A_extended":
            inverse_loss = F.cross_entropy(logits, query.target)
        else:
            inverse_loss = distillation_loss(logits, targets)
        retained = F.cross_entropy(host(rehearsal.inputs, step % 2)[:, :domain.prime], rehearsal.target)
        (inverse_loss + alignment + 0.5 * retained).backward()
        optimizer.step()
        seconds += perf_counter() - started
        if step in (30, 120, 240, 480, 720, 1000, args.steps):
            yield host, step, flops, seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--examples", type=int, default=256)
    args = parser.parse_args()
    if min(args.steps, args.examples) < 1 or args.batch < 2:
        parser.error("Use positive counts and a batch of at least two")
    cpu_setup()
    domain = TEST_DOMAINS[0]
    tests = {split: episode(np.random.default_rng([78000, domain.prime, index]), domain, args.examples, split)
             for index, split in enumerate(SPLITS)}
    costs = source_costs(args.output)
    rows = []
    for seed in SEEDS:
        host, donor = (load_source(args.output, domain, kind, seed).requires_grad_(kind == "host")
                       for kind in ("host", "specialist"))
        for method in CONDITIONS:
            cost = costs[domain.name, "specialist", seed] if method != "A_extended" else 0
            for student, step, flops, seconds in train(args, domain, host, donor, seed, method):
                rows.extend(measure(domain, student, None, tests, method, seed, step, flops, seconds,
                                    costs[domain.name, "host", seed], cost, 0))
            result = next(row for row in reversed(rows) if row["split"] == "solve_deep")
            print(f"{method} seed={seed}: {result['accuracy']:.1%} deep solve", flush=True)
            save_model(student.eval(), args.output / "native" / domain.name / f"{method}-{seed}.safetensors")
        write_results(args.output / "anchored.parquet", rows)


if __name__ == "__main__":
    main()

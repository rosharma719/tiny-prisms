"""Shared ancestry, nested transfer, host divergence, and NoT recovery."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from ..stage2.common import cpu_setup, write_results
from ..stage5.algebra import INVERSE, TEST_DOMAINS, WIDTH, sample_transitions, transition_grid
from ..stage5.experiment import distillation_loss
from ..stage5.train import SEEDS
from .models import integrate, weight_delta, work
from .train import DIVERGENCE, OUTPUT, evaluate, load, save, specialize, tests_for


def training_rows(folder):
    return pq.read_table(folder / "training.parquet").to_pylist()


def allocated(rows, domain, seed, name, step=None):
    eligible = [r for r in rows if r["domain"] == domain.name and r["seed"] == seed and r["condition"] == name
                and (step is None or r["step"] == step)]
    return max(eligible, key=lambda r: r["step"])


def record(model, domain, seed, tests, condition, step, divergence, shared=0, native=0, donor=0, integration=0,
           other_ancestor=0, seconds=0, donor_seed=None, drift=None):
    for split, (right, count) in evaluate(model, domain, tests).items():
        yield {"domain": domain.name, "seed": seed, "divergence": divergence, "condition": condition, "step": step,
               "split": split, "correct": right, "examples": count, "accuracy": right / count,
               "shared_flops": shared, "host_divergence_flops": native, "donor_specialization_flops": donor,
               "other_ancestor_flops": other_ancestor, "integration_flops": integration,
               "marginal_flops": donor + integration + other_ancestor,
               "total_flops": shared + native + other_ancestor + donor + integration,
               "donor_seed": donor_seed, "prefix_drift_rms": drift, "seconds": seconds,
               "parameters": sum(parameter.numel() for parameter in model.parameters())}


def shift_norm(host, origin):
    changes = weight_delta_prefix(host, origin)
    return (sum(value.square().sum().item() for value in changes.values()) /
            sum(value.numel() for value in changes.values())) ** 0.5


def weight_delta_prefix(host, origin):
    host_weights = dict(host.named_parameters())
    return {name: host_weights[name].detach() - original.detach() for name, original in origin.named_parameters()}


@torch.no_grad()
def bridge_for(host, teacher, domain):
    inputs = transition_grid(domain, INVERSE).inputs
    teacher_states = teacher.represent(inputs)
    native_states = host.represent(inputs)
    design = torch.cat((teacher_states, torch.ones_like(teacher_states[:, :1])), dim=1)
    bridge = torch.linalg.solve(design.T @ design + 0.2 * torch.eye(WIDTH + 1), design.T @ native_states)
    flops = len(inputs) * (work(True) + work(False) + 4 * (WIDTH + 1)**2) + 2 * (WIDTH + 1)**3
    return bridge, flops


def recover(model, donor, domain, seed, steps, batch, progressive):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    donor.eval().requires_grad_(False)
    started = perf_counter()
    bridge, flops = bridge_for(model, donor, domain) if progressive else (None, 0)
    seconds = perf_counter() - started
    for step in range(1, steps + 1):
        started = perf_counter()
        rng = np.random.default_rng([81500, domain.prime, seed, step])
        solved = sample_transitions(rng, domain, batch, INVERSE)
        replay = sample_transitions(rng, domain, batch // 2, step % 2)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        native = model.represent(solved.inputs)
        mixed = native
        with torch.no_grad():
            guide = donor.represent(solved.inputs)
            labels = donor.logits(guide, INVERSE)[:, :domain.prime]
            if bridge is not None and step < steps / 2:
                aligned = guide @ bridge[:-1] + bridge[-1]
        flops += 3 * (len(solved.inputs) + len(replay.inputs)) * work(True) + len(solved.inputs) * work(False)
        if bridge is not None and step < steps / 2:
            probability = 0.25 + 1.5 * step / steps
            mask = torch.from_numpy(rng.random((len(solved.inputs), 1)) < probability)
            mixed = torch.where(mask, native, aligned)
            flops += 2 * len(solved.inputs) * WIDTH**2
        inverse = distillation_loss(model.logits(mixed, INVERSE)[:, :domain.prime], labels)
        native_loss = F.cross_entropy(model(replay.inputs, step % 2)[:, :domain.prime], replay.target)
        (inverse + 0.5 * native_loss).backward()
        optimizer.step()
        seconds += perf_counter() - started
        if step in (30, 120, 240, 360) or step == steps:
            yield step, flops, seconds


def run(args):
    cpu_setup()
    ledger = training_rows(args.output)
    rows = []
    for domain in TEST_DOMAINS:
        tests = tests_for(domain, args.examples)
        for seed in SEEDS:
            origin = load(args.output, domain, "scaffold", seed)
            donor = load(args.output, domain, "donor_solve", seed)
            wrong_seed = (seed + 1) % len(SEEDS)
            wrong_origin = load(args.output, domain, "scaffold", wrong_seed)
            unrelated = load(args.output, domain, "donor_solve", wrong_seed)
            own_delta = weight_delta(donor, origin)
            other_delta = weight_delta(unrelated, wrong_origin)
            own = allocated(ledger, domain, seed, "donor_solve")
            other = allocated(ledger, domain, wrong_seed, "donor_solve")
            shared = own["scaffold_flops"]
            write_work = sum(value.numel() for value in own_delta.values())
            rows.extend(record(integrate(origin, own_delta), domain, seed, tests, "same_size_shared", own["step"], 0,
                               shared, donor=own["flops"], integration=write_work, seconds=own["seconds"], donor_seed=seed))
            rows.extend(record(integrate(origin, other_delta), domain, seed, tests, "same_size_independent", other["step"], 0,
                               shared, donor=other["flops"], other_ancestor=other["scaffold_flops"], integration=write_work,
                               seconds=other["seconds"], donor_seed=wrong_seed))
            for divergence in DIVERGENCE:
                host = load(args.output, domain, f"host_{divergence}", seed, expanded=True)
                native = allocated(ledger, domain, seed, "host", divergence)["flops"]
                drift = shift_norm(host, origin)
                rows.extend(record(host, domain, seed, tests, "expanded_before", 0, divergence, shared, native, drift=drift))
                rows.extend(record(integrate(host, other_delta), domain, seed, tests, "nested_independent", other["step"],
                                   divergence, shared, native, other["flops"], write_work, other["scaffold_flops"],
                                   other["seconds"], wrong_seed, drift))
                for snapshot in sorted({step for step in (120, 360, 720, own["step"]) if step <= own["step"]}):
                    smaller = donor if snapshot == own["step"] else load(args.output, domain, f"donor_solve_{snapshot}", seed)
                    paired = allocated(ledger, domain, seed, "donor_solve", snapshot)
                    merged = integrate(host, weight_delta(smaller, origin))
                    rows.extend(record(merged, domain, seed, tests, "nested_shared", snapshot, divergence, shared, native,
                                       paired["flops"], write_work, seconds=paired["seconds"], donor_seed=seed, drift=drift))
                if domain == TEST_DOMAINS[0] and divergence in (0, DIVERGENCE[-1]):
                    candidate = deepcopy(host)
                    for step, flops, seconds in specialize(candidate, domain, seed, INVERSE, own["step"], args.batch,
                                                          schedule=(120, 360, 720)):
                        rows.extend(record(candidate, domain, seed, tests, "expanded_finetune", step, divergence, shared,
                                           native, integration=flops, seconds=seconds, drift=drift))
                    save(args.output, domain, f"finetune_{divergence}", seed, candidate)
                if domain == TEST_DOMAINS[0] and divergence == DIVERGENCE[-1]:
                    for method in ("recover_distill", "recover_NoT"):
                        candidate = integrate(host, own_delta)
                        for step, flops, seconds in recover(candidate, donor, domain, seed, args.recovery_steps,
                                                            args.batch, method == "recover_NoT"):
                            rows.extend(record(candidate, domain, seed, tests, method, step, divergence, shared, native,
                                               own["flops"], flops + write_work, seconds=own["seconds"] + seconds,
                                               donor_seed=seed, drift=drift))
                        save(args.output, domain, method, seed, candidate)
            final = next(r for r in reversed(rows) if r["condition"] == "nested_shared" and r["split"] == "solve_deep")
            print(f"{domain.name} seed={seed}: nested transfer after {DIVERGENCE[-1]} host updates {final['accuracy']:.1%}",
                  flush=True)
        write_results(args.output / "compatibility.parquet", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--examples", type=int, default=192)
    parser.add_argument("--batch", type=int, default=84)
    parser.add_argument("--recovery-steps", type=int, default=360)
    args = parser.parse_args()
    if min(args.examples, args.recovery_steps) < 1 or args.batch < 2:
        parser.error("Use positive counts and a batch of at least two")
    run(args)


if __name__ == "__main__":
    main()

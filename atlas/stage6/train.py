"""Create a common scaffold, nested specialists and independently trained hosts."""

import argparse
from copy import deepcopy
from math import cos, pi
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import load_model, save_model
import torch
from torch.nn import functional as F

from ..stage2.common import cpu_setup, write_results
from ..stage5.algebra import FORWARD, INVERSE, RESIDUAL, SOURCE_DOMAINS, SPLITS, TEST_DOMAINS, episode, sample_transitions
from ..stage5.models import evaluate_equation
from ..stage5.train import OUTPUT as STAGE5, SEEDS, load_source
from .models import CompatibleHost, LOGIC, QUADRATIC, expand, scaffold, work
from .tasks import EXTRA_TASKS, chain, grid, sample_extra


OUTPUT = Path("runs/stage6")
CORPUS_DOMAINS = (*SOURCE_DOMAINS[:2], *SOURCE_DOMAINS[6:8])
CORPUS_SEEDS = (0, 1)
DIVERGENCE = (0, 120, 360)


def path_for(folder, domain, name, seed):
    return folder / "checkpoints" / domain.name / f"{name}-{seed}.safetensors"


def save(folder, domain, name, seed, model):
    path = path_for(folder, domain, name, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_model(model.eval(), path)


def load(folder, domain, name, seed, expanded=False):
    model = CompatibleHost(expanded)
    load_model(model, path_for(folder, domain, name, seed))
    return model.eval()


def tests_for(domain, count, extras=False):
    tests = {split: episode(np.random.default_rng([78000, domain.prime, index]), domain, count, split)
             for index, split in enumerate(SPLITS)}
    if extras:
        tests.update({name: chain(np.random.default_rng([81200, mode]), domain, count, mode)
                      for mode, name in EXTRA_TASKS.items()})
    return tests


@torch.inference_mode()
def evaluate(model, domain, tests):
    model.eval()
    p = domain.prime
    tables = {}
    for mode in {mode for data in tests.values() for mode in data.modes}:
        inputs = grid(domain, mode)
        logits = torch.cat([model(chunk, mode)[:, :p] for chunk in inputs.split(1024)])
        result = torch.zeros((p,) * 4)
        a, b, x, _ = inputs.T
        result[a, b, x] = logits.softmax(-1)
        tables[mode] = result
    scores = {}
    for split, data in tests.items():
        predicted = evaluate_equation(tables, data, p).argmax(-1)
        scores[split] = predicted.eq(data.target).sum().item(), len(data.target)
    return scores


def specialize(model, domain, seed, mode, steps, batch, schedule=(30, 120, 240, 480, 720)):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    expanded = model.extension is not None
    function = sample_transitions if mode == INVERSE else sample_extra
    flops, seconds = 0, 0.0
    for step in range(1, steps + 1):
        start = perf_counter()
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = 0.0006 + 0.0034 * (1 + cos(pi * step / steps)) / 2
        rng = np.random.default_rng([81300, domain.prime, seed, mode, step])
        train = function(rng, domain, batch, mode)
        rehearsal = sample_transitions(rng, domain, batch // 2, step % 2)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(train.inputs, mode)[:, :domain.prime], train.target)
        loss = loss + 0.5 * F.cross_entropy(model(rehearsal.inputs, step % 2)[:, :domain.prime], rehearsal.target)
        loss.backward()
        optimizer.step()
        flops += 3 * (len(train.inputs) + len(rehearsal.inputs)) * work(expanded)
        seconds += perf_counter() - start
        if step in schedule or step == steps:
            yield step, flops, seconds


def diverge(model, domain, seed, batch):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    yield 0, 0, 0.0
    flops, seconds = 0, 0.0
    for step in range(1, DIVERGENCE[-1] + 1):
        start = perf_counter()
        model.train()
        mode = step % 2
        rng = np.random.default_rng([81400, domain.prime, seed, step])
        data = sample_transitions(rng, domain, batch, mode)
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(model(data.inputs, mode)[:, :domain.prime], data.target).backward()
        optimizer.step()
        flops += 3 * len(data.inputs) * work(True)
        seconds += perf_counter() - start
        if step in DIVERGENCE:
            yield step, flops, seconds


def metrics(scores, domain, seed, condition, step, flops, seconds, ancestor, divergence=None):
    for split, (correct, count) in scores.items():
        yield {"domain": domain.name, "seed": seed, "divergence": divergence, "condition": condition, "step": step,
               "split": split, "correct": correct, "examples": count, "accuracy": correct / count,
               "flops": flops, "seconds": seconds, "scaffold_flops": ancestor}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--stage5", type=Path, default=STAGE5)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--batch", type=int, default=84)
    parser.add_argument("--examples", type=int, default=192)
    args = parser.parse_args()
    if min(args.steps, args.examples) < 1 or args.batch < 2:
        parser.error("Use positive counts and a batch of at least two")
    cpu_setup()
    from ..stage5.controller import source_costs

    costs = source_costs(args.stage5)
    rows = []
    for domain in (*TEST_DOMAINS, *CORPUS_DOMAINS):
        is_test = domain in TEST_DOMAINS
        extras = domain == TEST_DOMAINS[0]
        tests = tests_for(domain, args.examples, extras=extras)
        for seed in SEEDS if is_test else CORPUS_SEEDS:
            source = load_source(args.stage5, domain, "host", seed)
            original = scaffold(source, seed)
            save(args.output, domain, "scaffold", seed, original)
            ancestor = costs[domain.name, "host", seed]
            rows.extend(metrics(evaluate(original, domain, tests), domain, seed, "scaffold", 0, 0, 0, ancestor))
            for mode in ((INVERSE, LOGIC, QUADRATIC) if extras else (INVERSE,)):
                donor = deepcopy(original)
                name = "donor_solve" if mode == INVERSE else f"donor_{EXTRA_TASKS[mode]}"
                schedule = (120, 360, 720) if is_test else ()
                steps = args.steps if is_test else min(args.steps, 600)
                for step, flops, seconds in specialize(donor, domain, seed, mode, steps, args.batch, schedule):
                    result = evaluate(donor, domain, tests)
                    rows.extend(metrics(result, domain, seed, name, step, flops, seconds, ancestor))
                    if mode == INVERSE and step != steps:
                        save(args.output, domain, f"{name}_{step}", seed, donor)
                save(args.output, domain, name, seed, donor)
                key = "solve_deep" if mode == INVERSE else EXTRA_TASKS[mode]
                print(f"{domain.name} {name} seed={seed}: {result[key][0] / result[key][1]:.1%}", flush=True)
            host = expand(original, seed)
            for step, flops, seconds in diverge(host, domain, seed, args.batch):
                save(args.output, domain, f"host_{step}", seed, host)
                rows.extend(metrics(evaluate(host, domain, tests), domain, seed, "host", step, flops, seconds, ancestor,
                                    divergence=step))
        write_results(args.output / "training.parquet", rows)


if __name__ == "__main__":
    main()

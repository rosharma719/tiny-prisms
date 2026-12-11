"""CPU capacity qualification before any transfer comparison."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from safetensors.torch import load_model, save_model
import torch
from torch.nn import functional as F

from ..stage2.common import cpu_setup, write_results
from .model import Reasoner, matmul_flops
from .tasks import NODES, algebra, algebra_grid, paired_proofs, take, verified_facts


OUTPUT = Path("runs/stage9")
WIDTHS = (8, 16, 48)
RATES = (0.003, 0.008)
SEEDS = (0, 1, 2)
CHANGES = ("algebra", "logic")
DEPTHS = (4, 5)
CAPACITY_GAP = 0.10
TARGET = 0.90


def suite(seed, count, depths=DEPTHS):
    return {(depth, change): paired_proofs(np.random.default_rng([seed, depth, i]), count, depth, change)
            for depth in depths for i, change in enumerate(CHANGES)}


def balanced_loss(logits, labels, source):
    active = torch.arange(NODES)[None] != source[:, None]
    if labels.ndim == 3:
        active = active[..., None]
    loss = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction="none")
    pos, neg = labels & active, ~labels & active
    return 0.5 * ((loss * pos).sum() / pos.sum().clamp_min(1) + (loss * neg).sum() / neg.sum().clamp_min(1))


def train_loss(model, data, task):
    if task == "A":
        inputs, labels = data
        return F.cross_entropy(model.solve(inputs), labels)
    if task == "B":
        enabled, labels = verified_facts(data)
        return balanced_loss(model.deduce(data, enabled), labels, data.source)
    return balanced_loss(model.prove(data), data.proof, data.source)


def train_data(task, step, seed, count):
    rng = np.random.default_rng([92000, seed, step])
    if task == "A":
        return algebra(rng, count)
    depth = 3 + (step // 2) % 2
    return paired_proofs(rng, count // 2, depth, CHANGES[step % 2])


@torch.inference_mode()
def score(model, cases, task, evidence=None, thresholds=(0.0,)):
    model.eval()
    if task == "A":
        inputs, labels = algebra_grid()
        correct = torch.cat([model.solve(chunk) for chunk in inputs.split(256)]).argmax(-1).eq(labels).sum().item()
        return [{"depth": 0, "intervention": "atomic_grid", "correct": correct, "examples": len(labels),
                 "accuracy": correct / len(labels), "paired_accuracy": None, "verdict_accuracy": None}]
    rows = []
    for (depth, change), batch in cases.items():
        logits, labels = [], []
        for selected in torch.arange(len(batch.goal)).split(32):
            part = take(batch, selected)
            if task == "B":
                enabled, result = verified_facts(part)
                raw = model.deduce(part, enabled)
            else:
                result = part.proof
                raw = model.prove(part) if evidence is None else model.prove_from_witnesses(part, evidence(part.equations))
            index = torch.arange(len(part.goal))
            logits.append(raw[index, part.goal])
            labels.append(result[index, part.goal])
        raw, expected = torch.cat(logits), torch.cat(labels)
        for threshold in thresholds:
            predicted = raw > threshold
            exact = predicted.eq(expected)
            if task == "C":
                verdict = predicted.any(-1).eq(expected.any(-1)).float().mean().item()
                exact = exact.all(-1)
            else:
                verdict = None
            rows.append({"depth": depth, "intervention": change, "correct": exact.sum().item(), "examples": len(exact),
                         "accuracy": exact.float().mean().item(), "paired_accuracy": exact.reshape(-1, 2).all(-1).float().mean().item(),
                         "verdict_accuracy": verdict, "threshold": threshold})
    return rows


def trial(args, width, rate, seed, task, validation, test):
    torch.manual_seed(92100 + seed)
    model = Reasoner(width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    metrics = []
    steps = args.primitive_steps if task != "C" else args.steps
    flops, seconds = 0, 0.0
    best, best_step = -1, 0
    folder = args.output / "checkpoints"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{task}-w{width}-lr{rate}-s{seed}.safetensors"
    for step in range(1, steps + 1):
        start = perf_counter()
        model.train()
        data = train_data(task, step, seed, 128 if task == "A" else args.batch)
        optimizer.zero_grad(set_to_none=True)
        train_loss(model, data, task).backward()
        optimizer.step()
        flops += 3 * matmul_flops(model, task, 128 if task == "A" else len(data.goal),
                                 0 if task == "A" else data.edges.shape[1])
        seconds += perf_counter() - start
        if step % args.check_every and step != steps:
            continue
        results = score(model, validation, task)
        key = "accuracy" if task == "A" else "paired_accuracy"
        criterion = min(row[key] for row in results)
        if criterion > best:
            best, best_step = criterion, step
            save_model(model.eval(), path)
        metrics.extend({"task": task, "width": width, "rate": rate, "seed": seed, "step": step, "set": "validation",
                        "estimated_flops": flops, "seconds": seconds, **row} for row in results)

    load_model(model, path)
    best_record = next(row for row in metrics if row["step"] == best_step)
    test_results = score(model, test, task)
    metrics.extend({"task": task, "width": width, "rate": rate, "seed": seed, "step": best_step, "set": "test",
                    "estimated_flops": best_record["estimated_flops"], "seconds": best_record["seconds"], **row}
                   for row in test_results)
    print(f"{task} width={width} lr={rate} seed={seed}: minimum test {min(row[key] for row in test_results):.1%}, "
          f"validation={best:.1%} at step {best_step}", flush=True)
    return metrics


def selected_rates(rows, task):
    values = {}
    for width in WIDTHS:
        candidates = [row for row in rows if row["width"] == width and row["task"] == task and row["set"] == "validation"]
        trials = {}
        for row in candidates:
            trials.setdefault((row["rate"], row["step"]), []).append(row)
        metric = "accuracy" if task == "A" else "paired_accuracy"
        values[width] = max(trials, key=lambda key: min(row[metric] for row in trials[key]))[0]
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--mode", choices=("tune", "confirm", "primitives"), default="tune")
    parser.add_argument("--steps", type=int, default=1100)
    parser.add_argument("--primitive-steps", type=int, default=1500)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--examples", type=int, default=128, help="Matched pairs per evaluation cell")
    parser.add_argument("--check-every", type=int, default=100)
    parser.add_argument("--widths", type=int, nargs="+", choices=WIDTHS, default=WIDTHS)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    if min(args.steps, args.primitive_steps, args.examples, args.check_every) < 1 or args.batch < 2 or args.batch % 2:
        parser.error("Use positive training and evaluation sizes and an even graph batch size")
    cpu_setup()
    validation = suite(92200, args.examples)
    test = suite(92500 if args.mode == "confirm" else 92300, args.examples)
    if args.mode == "tune":
        jobs = [(width, rate, 0, "C") for width in args.widths for rate in RATES]
    elif args.mode == "confirm":
        rates = selected_rates(pq.read_table(args.output / "tune.parquet").to_pylist(), "C")
        jobs = [(width, rates[width], seed, "C") for width in args.widths for seed in args.seeds]
    else:
        jobs = [(width, 0.004, seed, task) for width in (8, 48) for task in ("A", "B") for seed in SEEDS]
    rows = []
    for width, rate, seed, task in jobs:
        rows.extend(trial(args, width, rate, seed, task, validation, test))
        write_results(args.output / f"{args.mode}.parquet", rows)


if __name__ == "__main__":
    main()

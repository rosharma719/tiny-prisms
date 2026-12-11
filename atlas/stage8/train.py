"""Train the fixed Stage 8 matrix on paired streams of mathematical tasks."""

import argparse
from math import cos, pi
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from safetensors.torch import load_model, save_model
import torch
from torch import nn
from torch.nn import functional as F

from ..stage2.common import cpu_setup, write_results
from ..stage5.algebra import FORWARD, INVERSE, RESIDUAL, SPLITS, TEST_DOMAINS, episode, sample_transitions
from ..stage5.train import SEEDS
from ..stage6.experiment import allocated, training_rows
from ..stage6.models import LOGIC, QUADRATIC
from ..stage6.tasks import EXTRA_TASKS, chain, grid, sample_extra
from ..stage6.train import OUTPUT as STAGE6, evaluate, load, tests_for
from .model import DenseHost, FULL_WIDTH, NestedHost, RATIOS, forward_flops, representation_flops, selected_logits


OUTPUT = Path("runs/stage8")
METHODS = ("A_full", "B_grow", "C_nested", "D_consolidate", "E_consistency")
TASKS = (INVERSE, LOGIC, QUADRATIC)
NATIVE = (FORWARD, RESIDUAL)
REQUIRED = {INVERSE: ("solve_deep", "solve_alternating", "solve_substitute"),
            LOGIC: ("logic_chain",), QUADRATIC: ("quadratic_chain",)}
RETENTION = ("retain_forward", "retain_residual")
QUALITY = 0.95
RETENTION_TOLERANCE = 0.05
LR = 0.003


def trial_name(seed, method, ratio):
    return f"{method}-r{ratio}-s{seed}"


def validation_for(domain, count):
    data = {split: episode(np.random.default_rng([91200, domain.prime, index]), domain, count, split)
            for index, split in enumerate(SPLITS)}
    data.update({name: chain(np.random.default_rng([91300, mode]), domain, count, mode)
                 for mode, name in EXTRA_TASKS.items()})
    return data


def training_batch(domain, seed, phase, step, batch, replay):
    rng = np.random.default_rng([91400, seed, phase, step])
    mode = TASKS[phase]
    old_modes = (*NATIVE, *TASKS[:phase])
    counts = [replay // len(old_modes) + (index < replay % len(old_modes)) for index in range(len(old_modes))]
    samples = []
    for operation, count in zip((mode, *old_modes), (batch, *counts)):
        sample = sample_extra if operation in EXTRA_TASKS else sample_transitions
        samples.append(sample(rng, domain, count, operation))
    return torch.cat([sample.inputs for sample in samples]), torch.cat([sample.target for sample in samples])


def gate(scores, baseline, phase):
    for key in RETENTION:
        correct, count = scores[key]
        original, original_count = baseline[key]
        if correct / count < original / original_count - RETENTION_TOLERANCE:
            return False
    for mode in TASKS[:phase + 1]:
        for key in REQUIRED[mode]:
            correct, count = scores[key]
            if correct / count < QUALITY:
                return False
    return True


def width_at(method, small, global_step, growth_after, cadence):
    if method == "A_full" or (method == "B_grow" and global_step > growth_after):
        return FULL_WIDTH
    if method in ("D_consolidate", "E_consistency") and global_step % cadence == 0:
        return FULL_WIDTH
    return small


@torch.no_grad()
def audit(model, domain):
    model.eval()
    return torch.cat([model(grid(domain, mode), mode).flatten() for mode in (*NATIVE, *TASKS)])


def evidence(model, domain, tests):
    joined = {f"{family}/{split}": data for family, batches in tests.items() for split, data in batches.items()}
    results = evaluate(model, domain, joined)
    return {family: {split: results[f"{family}/{split}"] for split in batches} for family, batches in tests.items()}


class SmallView(nn.Module):
    def __init__(self, model, width):
        super().__init__()
        self.model, self.width = model, width

    def forward(self, inputs, mode):
        return self.model.backbone.logits(self.model.represent(inputs, self.width), mode)


def save_native(model, path, expected, domain):
    dense = model.export()
    save_model(dense, path)
    restored = DenseHost().eval()
    load_model(restored, path)
    actual = audit(restored, domain)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    return (actual - expected).abs().max().item()


def run_trial(args, domain, seed, method, ratio, ancestor, tests):
    name = trial_name(seed, method, ratio)
    directory = args.output / "trials" / name
    directory.mkdir(parents=True, exist_ok=True)
    backbone = load(args.stage6, domain, "host_360", seed, expanded=True)
    model = NestedHost(backbone, seed, ratio if method == "B_grow" else None)
    small = model.widths[ratio] if ratio else FULL_WIDTH
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scored = evidence(model, domain, tests)
    starting = scored
    native_cost = ancestor["flops"] + ancestor["scaffold_flops"]
    training = 0
    full_steps, teacher_steps = 0, 0
    seconds, cpu_seconds = 0.0, 0.0
    growth_error, export_error = None, None
    first_gate = None
    rows = []
    growth_after = 3 * args.phase_steps * 3 // 4

    def snapshot(phase, phase_step, results, model_view="dense"):
        global_step = phase * args.phase_steps + phase_step if phase >= 0 else 0
        for family, result in results.items():
            passed = gate(result, starting[family], phase)
            for split, (correct, count) in result.items():
                rows.append({"method": method, "ratio": ratio, "seed": seed, "phase": phase, "phase_step": phase_step,
                             "step": global_step, "set": family, "view": model_view, "split": split, "accuracy": correct / count,
                             "correct": correct, "examples": count, "gate": passed, "full_steps": full_steps,
                             "teacher_steps": teacher_steps, "small_width": small,
                             "small_parameters": model.active_parameters(small), "full_parameters": model.active_parameters(FULL_WIDTH),
                             "training_examples": global_step * (args.batch + args.replay),
                             "training_flops": training, "source_flops": native_cost, "total_flops": native_cost + training,
                             "train_seconds": seconds, "train_cpu_seconds": cpu_seconds, "phase_budget": args.phase_steps,
                             "batch": args.batch, "replay": args.replay, "cadence": args.cadence})

    snapshot(-1, 0, scored)
    for phase in range(len(TASKS)):
        for step in range(1, args.phase_steps + 1):
            global_step = phase * args.phase_steps + step
            if method == "B_grow" and global_step == growth_after + 1:
                before = audit(model, domain)
                added = model.grow(FULL_WIDTH)
                optimizer.add_param_group({"params": added})
                after = audit(model, domain)
                torch.testing.assert_close(before, after, rtol=1e-5, atol=1e-5)
                growth_error = (before - after).abs().max().item()

            start, cpu_start = perf_counter(), process_time()
            model.train()
            width = width_at(method, small, global_step, growth_after, args.cadence)
            full_steps += int(width == FULL_WIDTH)
            for group in optimizer.param_groups:
                group["lr"] = LR * (0.2 + 0.8 * (1 + cos(pi * step / args.phase_steps)) / 2)
            inputs, labels = training_batch(domain, seed, phase, step, args.batch, args.replay)
            optimizer.zero_grad(set_to_none=True)
            representation = model.represent(inputs, width)
            logits = selected_logits(model.backbone, representation, inputs)
            loss = F.cross_entropy(logits[:, :domain.prime], labels)
            training += 3 * len(inputs) * forward_flops(width)
            if method == "E_consistency" and width == FULL_WIDTH:
                with torch.no_grad():
                    teacher = model.represent(inputs, small)
                agreement = F.mse_loss(F.normalize(representation, dim=-1), F.normalize(teacher, dim=-1))
                loss = loss + 4.0 * agreement
                teacher_steps += 1
                training += len(inputs) * representation_flops(small)
            loss.backward()
            optimizer.step()
            seconds += perf_counter() - start
            cpu_seconds += process_time() - cpu_start

            if step % args.check_every and step != args.phase_steps:
                continue
            scored = evidence(model, domain, tests)
            snapshot(phase, step, scored)
            if phase == len(TASKS) - 1 and first_gate is None and all(gate(scored[x], starting[x], phase) for x in tests):
                first_gate = global_step
                save_native(model, directory / "first_gate.safetensors", audit(model, domain), domain)
        write_results(directory / "metrics.parquet", rows)
    if ratio:
        snapshot(len(TASKS) - 1, args.phase_steps, evidence(SmallView(model, small), domain, tests), "small")
    export_error = save_native(model, directory / "final.safetensors", audit(model, domain), domain)
    write_results(directory / "metrics.parquet", rows)
    final = scored["test"]
    separate = tuple(round(100 * final[key][0] / final[key][1], 1) for key in ("solve_deep", "logic_chain", "quadratic_chain"))
    print(f"{name}: {separate} at {training / 1e9:.2f} acquisition GFLOPs, gate={first_gate}", flush=True)
    write_results(directory / "audit.parquet", [{"method": method, "ratio": ratio, "seed": seed,
                                                "growth_logit_max_error": growth_error,
                                                "export_logit_max_error": export_error, "first_joint_gate": first_gate}])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--stage6", type=Path, default=STAGE6)
    parser.add_argument("--domain", choices=tuple(domain.name for domain in TEST_DOMAINS), default=TEST_DOMAINS[0].name)
    parser.add_argument("--phase-steps", type=int, default=480)
    parser.add_argument("--check-every", type=int, default=40)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--replay", type=int, default=48)
    parser.add_argument("--cadence", type=int, default=8)
    parser.add_argument("--examples", type=int, default=256)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--ratios", nargs="+", type=int, choices=RATIOS, default=RATIOS)
    args = parser.parse_args()
    if min(args.phase_steps, args.check_every, args.batch, args.replay, args.cadence, args.examples) < 1:
        parser.error("Counts must be positive")
    cpu_setup()
    domain = next(domain for domain in TEST_DOMAINS if domain.name == args.domain)
    tests = {"validation": validation_for(domain, args.examples), "test": tests_for(domain, args.examples, extras=True)}
    ledger = training_rows(args.stage6)
    for seed in args.seeds:
        ancestor = allocated(ledger, domain, seed, "host", 360)
        for method in args.methods:
            for ratio in (0,) if method == "A_full" else args.ratios:
                run_trial(args, domain, seed, method, ratio, ancestor, tests)


if __name__ == "__main__":
    main()

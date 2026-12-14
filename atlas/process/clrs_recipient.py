"""Compile variable-size pointer processors from released CLRS teacher traces."""

import argparse
from dataclasses import dataclass, fields
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .clrs_capture import EDIT_AT, TASKS

BACKENDS = {"local": 0.0, "message": 1.0, "attention": 0.5}
READY = ("local", "message")
WIDTH = 24
FEATURES = 12
PARAMETERS = FEATURES * WIDTH + WIDTH + WIDTH * WIDTH + WIDTH + WIDTH + 1
TRAIN_LOOPS = 8


@dataclass(frozen=True)
class Panel:
    nodes: torch.Tensor
    pairs: torch.Tensor
    target: torch.Tensor
    trace: torch.Tensor
    edit: torch.Tensor
    continuation: torch.Tensor

    @classmethod
    def read(cls, path):
        with np.load(path) as values:
            return cls(*(torch.from_numpy(values[field.name]).long()
                         if field.name not in ("nodes", "pairs")
                         else torch.from_numpy(values[field.name]) for field in fields(cls)))

    def select(self, selection):
        return Panel(*(getattr(self, field.name)[selection] for field in fields(self)))

    def initial(self):
        indices = torch.arange(self.nodes.shape[1])
        return indices.expand(len(self.nodes), -1)


def as_state(pointer):
    return F.one_hot(pointer, pointer.shape[-1]).float()


def edge_features(nodes, pairs, state):
    size = nodes.shape[1]
    source = nodes[:, :, None, :].expand(-1, -1, size, -1)
    dest = nodes[:, None, :, :].expand(-1, size, -1, -1)
    diagonal = torch.eye(size, dtype=nodes.dtype).expand(len(nodes), -1, -1)
    delta = nodes[:, :, None, -1] - nodes[:, None, :, -1]
    return torch.cat((source, dest, pairs, diagonal[..., None],
                      state[..., None], state.transpose(1, 2)[..., None], delta[..., None]), dim=-1)


def mix(hidden, backend):
    if backend == "local":
        return hidden
    if backend == "message":
        return hidden + hidden.mean(dim=1, keepdim=True) + hidden.mean(dim=2, keepdim=True)
    # Different execution graph: self-attention inside each row of candidate pointers.
    scale = hidden.size(-1) ** -0.5
    return hidden + ((hidden @ hidden.transpose(-1, -2)) * scale).softmax(-1) @ hidden


def transition(weights, panel, state, backend):
    first, bias, middle, bias2, output, bias3 = weights.split(
        (FEATURES * WIDTH, WIDTH, WIDTH * WIDTH, WIDTH, WIDTH, 1)
    )
    x = edge_features(panel.nodes, panel.pairs, state)
    hidden = F.gelu(x @ first.view(FEATURES, WIDTH) + bias)
    hidden = mix(hidden, backend)
    hidden = F.gelu(hidden @ middle.view(WIDTH, WIDTH) + bias2)
    return hidden @ output + bias3 + state


def rollout(weights, panel, backend, loops, *, edited=False):
    state = as_state(panel.edit if edited else panel.initial())
    predictions = []
    for step in range(loops):
        if weights.ndim == 1:
            selected = weights
        else:
            # Repeat the last learned step module beyond the training horizon.
            selected = weights[min(step + EDIT_AT * edited, len(weights) - 1)]
        logits = transition(selected, panel, state, backend)
        predictions.append(logits)
        soft = logits.softmax(-1)
        state = as_state(logits.argmax(-1)) + (soft - soft.detach())
    return torch.stack(predictions, dim=1)


class Compiler(nn.Module):
    def __init__(self):
        super().__init__()
        self.observe = nn.Sequential(nn.Linear(2 * FEATURES + 2, 48), nn.GELU(), nn.Linear(48, 48))
        self.generate = nn.Sequential(nn.Linear(49, 64), nn.GELU(), nn.Linear(64, PARAMETERS))

    def encode(self, panel):
        step = torch.tensor([0, 2, 6])
        before = torch.cat((panel.initial()[:, None], panel.trace[:, :TRAIN_LOOPS - 1]), dim=1)
        features = []
        for i in step:
            original = edge_features(panel.nodes, panel.pairs, as_state(before[:, i]))
            changed = edge_features(panel.nodes, panel.pairs, as_state(panel.edit))
            natural = as_state(panel.trace[:, i])[..., None]
            edited = as_state(panel.continuation[:, min(int(i), panel.continuation.size(1) - 1)])[..., None]
            natural_pairs = (original * natural).sum(dim=2)
            edited_pairs = (changed * edited).sum(dim=2)
            changed_pointer = (before[:, i] != panel.trace[:, i]).float()
            edited_pointer = (panel.edit != panel.continuation[:, int(i)]).float()
            features.append(torch.cat((natural_pairs, edited_pairs, changed_pointer[..., None],
                                       edited_pointer[..., None]), dim=-1))
        return self.observe(torch.stack(features)).mean(dim=(0, 1, 2))

    def compile(self, code, backend):
        descriptor = code.new_tensor([BACKENDS[backend]])
        return self.generate(torch.cat((code, descriptor)))

    def forward(self, panel, backend):
        return self.compile(self.encode(panel), backend)


def ce(logits, target):
    return F.cross_entropy(logits.flatten(0, -2), target.flatten())


def objective(weights, panel, backend, loops):
    normal = rollout(weights, panel, backend, loops)
    edits = rollout(weights, panel, backend, loops - EDIT_AT, edited=True)
    return ce(normal, panel.trace[:, :loops]) + ce(edits, panel.continuation[:, :loops - EDIT_AT])


def measured(function, *args):
    wall, cpu = perf_counter(), process_time()
    value = function(*args)
    return value, {"wall_s": perf_counter() - wall, "cpu_s": process_time() - cpu}


def fit_compiler(teachers, args, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    compiler = Compiler()
    optimizer = torch.optim.AdamW(compiler.parameters(), lr=0.003)
    for step in range(args.steps):
        panel = teachers[step % len(teachers)]
        chosen = torch.randperm(len(panel.nodes), generator=rng)[:args.shots + args.batch]
        support, query = chosen.split((args.shots, args.batch))
        backend = READY[(step // len(teachers)) % len(READY)]
        weights = compiler(panel.select(support), backend)
        optimizer.zero_grad()
        objective(weights, panel.select(query), backend, TRAIN_LOOPS).backward()
        nn.utils.clip_grad_norm_(compiler.parameters(), 5)
        optimizer.step()
    return compiler.eval()


def adapt(initial, panel, backend, args):
    weights = nn.Parameter(initial.clone())
    optimizer = torch.optim.Adam([weights], lr=0.012)
    for _ in range(args.adapt_steps):
        optimizer.zero_grad()
        objective(weights, panel, backend, TRAIN_LOOPS).backward()
        nn.utils.clip_grad_norm_([weights], 5)
        optimizer.step()
    return weights.detach()


def modules(panel, backend, args, rng):
    weights = nn.Parameter(torch.randn(TRAIN_LOOPS, PARAMETERS, generator=rng) * 0.1)
    optimizer = torch.optim.Adam([weights], lr=0.012)
    ordinary = torch.cat((panel.initial()[:, None], panel.trace[:, :TRAIN_LOOPS - 1]), dim=1)
    continuation = torch.cat((panel.edit[:, None], panel.continuation), dim=1)
    for _ in range(args.adapt_steps):
        optimizer.zero_grad()
        predictions = [transition(weights[i], panel, as_state(ordinary[:, i]), backend)
                       for i in range(TRAIN_LOOPS)]
        edits = [transition(weights[i], panel, as_state(continuation[:, i - EDIT_AT]), backend)
                 for i in range(EDIT_AT, TRAIN_LOOPS)]
        (ce(torch.stack(predictions, dim=1), panel.trace[:, :TRAIN_LOOPS])
         + ce(torch.stack(edits, dim=1), panel.continuation[:, :TRAIN_LOOPS - EDIT_AT])).backward()
        optimizer.step()
    return weights.detach()


def counts(value):
    return {"correct": int(value.sum()), "total": value.numel()}


def score(panel, predicted, edited, loops):
    natural = predicted[:, -1]
    after = edited[:, -1]
    target = panel.trace[:, loops - 1]
    edit_target = panel.continuation[:, loops - EDIT_AT - 1]
    changed = target != edit_target
    return {
        "gold_pointer": counts(natural == panel.target),
        "teacher_pointer": counts(natural == target),
        "teacher_exact_case": counts((natural == target).all(-1)),
        "trajectory_pointer": counts(predicted == panel.trace[:, :loops]),
        "edited_pointer": counts(after == edit_target),
        "active_edit_pointer": counts((after == edit_target)[changed]),
    }


@torch.no_grad()
def evaluate(weights, panel, backend, loops, batch):
    predicted = []
    edited = []
    for selection in torch.arange(len(panel.nodes)).split(batch):
        examples = panel.select(selection)
        predicted.append(rollout(weights, examples, backend, loops).argmax(-1))
        edited.append(rollout(weights, examples, backend, loops - EDIT_AT, edited=True).argmax(-1))
    return score(panel, torch.cat(predicted), torch.cat(edited), loops)


def run(args, seed):
    train = [Panel.read(args.cache / f"{task}-seed{index}-train.npz")
             for task in TASKS for index in (0, 1)]
    print(f"seed {seed}: training on source checkpoints 0 and 1", flush=True)
    compiler, pretraining = measured(fit_compiler, train, args, seed)
    rng = torch.Generator().manual_seed(seed + 310)
    results = {}
    for task in TASKS:
        print(f"seed {seed}: compiling {task} donor seed 2", flush=True)
        val = Panel.read(args.cache / f"{task}-seed2-val.npz")
        support = val.select(slice(0, args.shots))
        queries = {"val": val.select(slice(args.shots, None)),
                   "test": Panel.read(args.cache / f"{task}-seed2-test.npz")}
        results[task] = {}
        for backend in BACKENDS:
            with torch.no_grad():
                weights, code_cost = measured(compiler, support, backend)
            variants = {"compiled": (weights, code_cost)}
            variants["limited_adaptation"] = measured(adapt, weights, support, backend, args)
            random = torch.randn(PARAMETERS, generator=rng) * 0.1
            variants["distillation"] = measured(adapt, random, support, backend, args)
            variants["independent_modules"] = measured(modules, support, backend, args, rng)
            scores = {}
            for label, (model, training_cost) in variants.items():
                scores[label] = {"acquisition": training_cost}
                for panel, data in queries.items():
                    scores[label][panel] = {}
                    for loops in (8, 16):
                        metrics, cost = measured(evaluate, model, data, backend, loops, args.batch)
                        scores[label][panel][str(loops)] = {"metrics": metrics, "evaluation": cost}
            results[task][backend] = scores
    return {"seed": seed, "pretraining": pretraining, "tasks": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("runs/process/clrs-capture"))
    parser.add_argument("--out", type=Path, default=Path("runs/process/clrs-recipient.json"))
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--adapt-steps", type=int, default=35)
    parser.add_argument("--shots", type=int, default=12)
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[44, 45, 46])
    args = parser.parse_args()
    if min(args.steps, args.adapt_steps, args.shots, args.batch) < 1 or (
        args.shots >= 32 or args.shots + args.batch > 48
    ):
        parser.error("positive budgets required, with fewer than 32 support inputs and at most 48 training cases")
    torch.set_num_threads(1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    settings = {key: value for key, value in vars(args).items() if key not in ("out", "cache")}
    report = {"settings": settings, "results": []}
    for seed in args.seeds:
        report["results"].append(run(args, seed))
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()

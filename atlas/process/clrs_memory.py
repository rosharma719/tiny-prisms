"""Measure direct CLRS recipient capacity before attempting to compile weights."""

import argparse
from dataclasses import dataclass, fields
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
import torch
from torch import nn
from torch.nn import functional as F

from .clrs_capture import EDIT_AT, ZOO
from .clrs_recipient import PARAMETERS, Panel, as_state, ce, measured, score, transition

MODES = ("pointer", "clock", "forced", "free", "mixed")
LOOPS = 8


@dataclass(frozen=True)
class Evidence:
    visible: Panel
    initial: torch.Tensor
    edited: torch.Tensor
    native: torch.Tensor | None

    @classmethod
    def read(cls, path, training=False):
        with np.load(path) as source:
            target = torch.from_numpy(source["target"]).long()
            nodes = torch.from_numpy(source["nodes"])
            pairs = torch.from_numpy(source["pairs"])
            initial = torch.from_numpy(source["initial"])
            edited = torch.from_numpy(source["edited"])
            native = torch.from_numpy(source["native"]) if "native" in source else None
            trace = torch.from_numpy(source["trace"]).long()
            resume = torch.from_numpy(source["resume"]).long()
            edit = resume[:, 0] if resume.ndim == 3 else resume
            continuation = resume[:, 1:] if training else torch.from_numpy(source["continuation"]).long()
        return cls(Panel(nodes, pairs, target, trace, edit, continuation), initial, edited, native)

    def select(self, selection):
        return Evidence(self.visible.select(selection), self.initial[selection].float(),
                        self.edited[selection].float(),
                        None if self.native is None else self.native[selection].float())


def read(pair, head):
    channels_last = pair.movedim(1, -1)
    return F.layer_norm(channels_last, (channels_last.shape[-1],), eps=1e-6) @ head


class Memory(nn.Module):
    """An unlabelled node memory with a continuous, externally readable pair state."""

    def __init__(self, hidden, channels=128):
        super().__init__()
        self.pair_norm = nn.LayerNorm(channels)
        self.edge_context = nn.Linear(channels, hidden)
        self.paths = nn.Linear(channels, hidden * 2)
        self.node = nn.GRUCell(hidden * 2, hidden)
        self.sender = nn.Linear(hidden, hidden, bias=False)
        self.receiver = nn.Linear(hidden, hidden, bias=False)
        self.pair = nn.Sequential(nn.Linear(hidden * 3, hidden * 2), nn.GELU(),
                                  nn.Linear(hidden * 2, channels))
        self.gate = nn.Linear(hidden, channels)
        self.static = nn.Linear(channels, hidden, bias=False)
        self.hidden = hidden

    def step(self, pair, node, initial):
        value = pair.movedim(1, -1)
        normed = self.pair_norm(value)
        source, target = self.paths(normed).tanh().chunk(2, dim=-1)
        size = value.shape[1]
        triangle = torch.einsum("bikc,bkjc->bijc", source, target) / size ** 0.5
        context = self.edge_context(normed)
        node_input = torch.cat((context.mean(1), context.mean(2)), dim=-1)
        node = self.node(node_input.flatten(0, 1), node.flatten(0, 1)).unflatten(0, node.shape[:2])
        messages = self.sender(node)[:, :, None] + self.receiver(node)[:, None, :]
        update = self.pair(torch.cat((context, triangle, messages + initial), dim=-1))
        return (value + self.gate(context).sigmoid() * update).movedim(-1, 1), node

    def run(self, start, anchor, loops, *, forced=None):
        node = start.new_zeros((start.shape[0], start.shape[-1], self.hidden))
        initial = self.static(self.pair_norm(anchor.movedim(1, -1)))
        pair = start
        states = []
        for step in range(loops):
            if step and forced is not None:
                pair = forced[:, step - 1]
            pair, node = self.step(pair, node, initial)
            states.append(pair)
        return torch.stack(states, dim=1)


class Visible(nn.Module):
    """Match the original pointer interface, with an optional explicit clock."""

    def __init__(self, clock):
        super().__init__()
        self.base = nn.Parameter(torch.randn(PARAMETERS) * 0.1)
        if clock:
            self.clock = nn.Parameter(torch.zeros(PARAMETERS))
        else:
            self.register_parameter("clock", None)

    def run(self, support, head, loops, edited=False):
        before = support.visible.edit if edited else read(support.initial, head).argmax(-1)
        state = as_state(before)
        predictions = []
        for index in range(loops):
            step = index + EDIT_AT * edited
            weights = self.base if self.clock is None else self.base + self.clock * (step / LOOPS)
            logits = transition(weights, support.visible, state, "message")
            predictions.append(logits)
            soft = logits.softmax(-1)
            state = as_state(logits.argmax(-1)) + (soft - soft.detach())
        return torch.stack(predictions, dim=1)


def hidden_objective(model, example, head, forced):
    traces = model.run(example.initial, example.initial, LOOPS,
                       forced=example.native if forced else None)
    resumes = model.run(example.edited[:, 0], example.initial, LOOPS - EDIT_AT,
                        forced=example.edited[:, 1:] if forced else None)
    regular = ce(read(traces.flatten(0, 1), head).unflatten(0, traces.shape[:2]), example.visible.trace)
    edited = ce(read(resumes.flatten(0, 1), head).unflatten(0, resumes.shape[:2]),
                example.visible.continuation)
    reconstruction = F.smooth_l1_loss(traces, example.native) + F.smooth_l1_loss(
        resumes, example.edited[:, 1:]
    )
    return regular + edited + 0.5 * reconstruction


def fit(training, head, mode, args, seed, steps):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    visible = mode in ("pointer", "clock")
    model = Visible(mode == "clock") if visible else Memory(args.width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    checkpoints = {min(60, steps), min(240, steps), steps}
    snapshots = []
    for step in range(1, steps + 1):
        ids = torch.randint(len(training.initial), (args.batch,), generator=rng)
        sampled = training.select(ids)
        if visible:
            normal = model.run(sampled, head, LOOPS)
            edited = model.run(sampled, head, LOOPS - EDIT_AT, edited=True)
            value = ce(normal, sampled.visible.trace) + ce(edited, sampled.visible.continuation)
        else:
            teacher_forced = mode == "forced" or (mode == "mixed" and step % 2 == 0)
            value = hidden_objective(model, sampled, head, teacher_forced)
        optimizer.zero_grad()
        value.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if step in checkpoints:
            snapshots.append({"step": step, "training_loss": float(value.detach())})
    return model.eval(), snapshots


def counts(mask):
    return {"correct": int(mask.sum()), "total": mask.numel()}


@torch.no_grad()
def evaluate(model, panel, head, batch):
    loops = 16
    ordinary, edited = [], []
    for indices in torch.arange(len(panel.initial)).split(batch):
        example = panel.select(indices)
        if isinstance(model, Visible):
            ordinary.append(model.run(example, head, loops).argmax(-1))
            edited.append(model.run(example, head, loops - EDIT_AT, edited=True).argmax(-1))
        else:
            initial_edit = example.edited[:, 0] if example.edited.ndim == 5 else example.edited
            trace = model.run(example.initial, example.initial, loops)
            continuation = model.run(initial_edit, example.initial, loops - EDIT_AT)
            ordinary.append(read(trace.flatten(0, 1), head).unflatten(0, trace.shape[:2]).argmax(-1))
            edited.append(read(continuation.flatten(0, 1), head).unflatten(0, continuation.shape[:2]).argmax(-1))
    ordinary, edited = torch.cat(ordinary), torch.cat(edited)
    return {str(length): score(panel.visible, ordinary[:, :length], edited[:, :length - EDIT_AT], length)
            for length in (8, 16)}


@torch.no_grad()
def forced_metrics(model, panel, head, batch):
    seen = []
    edited_seen = []
    for indices in torch.arange(len(panel.initial)).split(batch):
        example = panel.select(indices)
        trace = model.run(example.initial, example.initial, LOOPS, forced=example.native)
        continuation = model.run(example.edited[:, 0], example.initial, LOOPS - EDIT_AT,
                                 forced=example.edited[:, 1:])
        seen.append(read(trace.flatten(0, 1), head).unflatten(0, trace.shape[:2]).argmax(-1))
        edited_seen.append(read(continuation.flatten(0, 1), head).unflatten(0, continuation.shape[:2]).argmax(-1))
    scored = score(panel.visible, torch.cat(seen), torch.cat(edited_seen), LOOPS)
    return {"trajectory_pointer": scored["trajectory_pointer"],
            "edited_pointer": scored["edited_pointer"], "active_edit_pointer": scored["active_edit_pointer"]}


@torch.no_grad()
def audit_visible_state(panel, head):
    initial = panel.initial.float()
    # Swap the winning destination in row 0 with its neighbor. The channel-wise spatial
    # distribution is unchanged, but the projection onto node indices moves.
    before = read(initial, head).argmax(-1)
    shifts = (before[:, 0] + 1) % before.shape[1]
    original = before[:, 0]
    altered = initial.clone()
    for index, (left, right) in enumerate(zip(original, shifts, strict=True)):
        altered[index, :, 0, [left, right]] = initial[index, :, 0, [right, left]]
    after = read(altered, head).argmax(-1)
    trace = panel.visible.trace
    aliases = (trace[:, 1:-1] == trace[:, :-2]).all(-1)
    changed = (trace[:, 2:] != trace[:, 1:-1]).any(-1)
    return {
        "spatial_mean_max_delta": float((initial.mean((-1, -2)) - altered.mean((-1, -2))).abs().max()),
        "spatial_rms_max_delta": float((initial.square().mean((-1, -2)).sqrt()
                                        - altered.square().mean((-1, -2)).sqrt()).abs().max()),
        "cases_with_different_readouts": counts((before != after).any(-1)),
        "repeated_pointer_state_then_changed": {"correct": int((aliases & changed).sum()),
                                               "total": int(aliases.sum())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/process/clrs-memory-data"))
    parser.add_argument("--zoo", type=Path, default=ZOO)
    parser.add_argument("--out", type=Path, default=Path("runs/process/clrs-memory.json"))
    parser.add_argument("--teachers", choices=("bfs", "bellman_ford", "insertion_sort"),
                        nargs="+", default=["bellman_ford", "bfs"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[44, 45, 46])
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--eval-batch", type=int, default=2)
    parser.add_argument("--width", type=int, default=32)
    args = parser.parse_args()
    if min(args.steps, args.width, args.batch, args.eval_batch) < 1:
        parser.error("all budgets must be positive")
    torch.set_num_threads(1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {"settings": {key: value for key, value in vars(args).items()
                           if key not in ("data", "zoo", "out")}, "teachers": {}}
    for task in args.teachers:
        head = torch.from_numpy(load_file(args.zoo / "census" / task / "seed2" /
                                         "model.safetensors")["w_node"])
        train, val, test = [Evidence.read(args.data / f"{task}-{split}.npz", training=split == "train")
                            for split in ("train", "val", "test")]
        entries = {"train_cases": len(train.initial), "audit": audit_visible_state(test, head), "runs": []}
        report["teachers"][task] = entries
        for seed in args.seeds:
            for mode in args.modes:
                print(f"{task} {seed} {mode}", flush=True)
                (model, snapshots), cost = measured(fit, train, head, mode, args, seed, args.steps)
                metrics = {}
                for name, bundle in (("val", val), ("test", test)):
                    metrics[name] = evaluate(model, bundle, head, args.eval_batch)
                if isinstance(model, Memory):
                    metrics["teacher_forced_val"] = forced_metrics(model, val, head, args.eval_batch)
                entries["runs"].append({"seed": seed, "mode": mode, "cost": cost, "steps": snapshots,
                                        "parameters": sum(p.numel() for p in model.parameters()),
                                        "metrics": metrics})
                args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(args.out, flush=True)


if __name__ == "__main__":
    main()

"""Compare behavioral and full-checkpoint evidence without labeling algorithms or boundaries."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
import torch
from torch import nn
from torch.nn import functional as F

from .clrs_capture import TASKS, ZOO
from .clrs_recipient import Compiler, Panel, evaluate, measured, objective

CONDITIONS = ("weights", "process", "multimodal", "symmetry", "views")
EVIDENCE = (*CONDITIONS, "visible")
BACKEND = "message"


@dataclass(frozen=True)
class Checkpoint:
    tokens: torch.Tensor
    symmetric: torch.Tensor
    groups: torch.Tensor
    counts: torch.Tensor
    layout: torch.Tensor


def checkpoint(path):
    regular, invariant, indices, counts, layout = [], [], [], [], []
    for index, (key, array) in enumerate(sorted(load_file(path).items())):
        tensor = torch.from_numpy(array.copy()).float()
        matrix = tensor.reshape(tensor.shape[0] if tensor.ndim > 1 else 1, -1)
        channels = []
        symmetric = []
        for view in (matrix, matrix.T):
            padding = (-view.shape[1]) % 8
            scale = view.square().mean().sqrt().clamp_min(1e-4)
            channels.append(F.pad(view / scale, (0, padding)).reshape(-1, 8))
            symmetric.append(F.pad(view.sort(dim=-1).values / scale, (0, padding)).reshape(-1, 8))
        rows, cols = matrix.shape
        # The key refers to an architectural parameter role, never a model or algorithm name.
        key_code = int.from_bytes(sha256(key.encode()).digest()[:2], "big") / 65535
        size = sum(len(values) for values in channels)
        layout.append([np.log1p(rows), np.log1p(cols), tensor.ndim, float(scale), key_code])
        regular.extend(channels)
        invariant.extend(symmetric)
        indices.extend([index] * size)
        counts.append(size)
    return Checkpoint(torch.cat(regular), torch.cat(invariant), torch.tensor(indices),
                      torch.tensor(counts)[:, None], torch.tensor(layout, dtype=torch.float32))


@dataclass(frozen=True)
class Probes:
    visible: Panel
    natural: torch.Tensor
    edited: torch.Tensor

    @classmethod
    def read(cls, visible_path, activation_path):
        with np.load(activation_path) as arrays:
            natural = torch.from_numpy(arrays["natural"])
            edited = torch.from_numpy(arrays["edited"])
        return cls(Panel.read(visible_path).select(slice(0, len(natural))), natural, edited)

    def select(self, selection):
        return Probes(self.visible.select(selection), self.natural[selection], self.edited[selection])


def reorder(panel, permutation):
    inverse = permutation.argsort()

    def relocate(pointer):
        return inverse[pointer[..., permutation]]

    return Panel(panel.nodes[:, permutation], panel.pairs[:, permutation][:, :, permutation],
                 relocate(panel.target), relocate(panel.trace), relocate(panel.edit),
                 relocate(panel.continuation))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.process = Compiler()
        self.token = nn.Sequential(nn.Linear(8, 12), nn.GELU(), nn.Linear(12, 16))
        self.layout = nn.Sequential(nn.Linear(21, 32), nn.GELU(), nn.Linear(32, 48))
        self.activation = nn.Sequential(nn.Linear(256, 48), nn.GELU(), nn.Linear(48, 48))
        self.fusion = nn.Linear(144, 48)

    def forward(self, weights, support, arm):
        code = support.natural.new_zeros(48)
        traces, states, structure = code, code, code
        if arm not in ("process", "visible"):
            tokens = weights.symmetric if arm in ("symmetry", "views") else weights.tokens
            embedded = self.token(tokens)
            averaged = embedded.new_zeros(len(weights.counts), 16).index_add(0, weights.groups, embedded)
            structure = self.layout(torch.cat((averaged / weights.counts, weights.layout), dim=-1)).mean(0)
        if arm != "weights":
            traces = self.process.encode(support.visible)
        if arm not in ("weights", "visible"):
            activations = torch.cat((support.natural, support.edited), dim=1)
            average = activations.mean(dim=(-1, -2))
            scale = activations.square().mean(dim=(-1, -2)).sqrt()
            states = self.activation(torch.cat((average, scale), dim=-1)).mean(dim=(0, 1))
        return self.fusion(torch.cat((traces, states, structure)))

    def compile(self, weights, support, arm):
        return self.process.compile(self(weights, support, arm), BACKEND)


def sources(args, seed):
    for task in TASKS:
        name = f"{task}-seed{seed}-{'val' if seed == 2 else 'train'}"
        probes = Probes.read(args.cache / f"{name}.npz", args.activations / f"{name}.npz")
        state = checkpoint(args.zoo / "census" / task / f"seed{seed}" / "model.safetensors")
        yield task, state, probes


def train(pool, arm, args, seed):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = Encoder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for step in range(args.steps):
        _, checkpoint, observations = pool[step % len(pool)]
        chosen = torch.randperm(len(observations.natural), generator=generator)
        demo, query = chosen[:args.shots], chosen[args.shots:args.shots + args.batch]
        support = observations.select(demo)
        base = model(checkpoint, support, arm)
        scored = observations.visible.select(query)
        value = objective(model.process.compile(base, BACKEND), scored, BACKEND, 8)
        other = chosen[args.shots + args.batch: 2 * args.shots + args.batch]
        # Match the two probe sets and two rollout losses across the ablation.
        other_arm = arm if arm in ("weights", "process", "visible") else "process"
        companion = observations.select(other)
        other_code = model(checkpoint, companion, other_arm)
        second = objective(model.process.compile(other_code, BACKEND), scored, BACKEND, 8)
        value = (value + second) / 2
        if arm == "views":
            # The process view lacks the checkpoint; matching has to use probes.
            value = value + 0.1 * F.mse_loss(
                F.normalize(base, dim=0), F.normalize(other_code, dim=0)
            )
        optimizer.zero_grad()
        value.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
    return model.eval()


@torch.no_grad()
def measure(model, heldout, args, arm):
    result = {}
    for index, (task, checkpoint, support) in enumerate(heldout):
        weights = model.compile(checkpoint, support.select(slice(0, args.shots)), arm)
        alternative = heldout[(index + 1) % len(heldout)][1]
        swapped = model.compile(alternative, support.select(slice(0, args.shots)), arm)
        val = Panel.read(args.cache / f"{task}-seed2-val.npz").select(slice(args.shots, None))
        test = Panel.read(args.cache / f"{task}-seed2-test.npz")
        metrics = {}
        for name, panel in (("val", val), ("test", test)):
            metrics[name] = {str(loops): evaluate(weights, panel, BACKEND, loops, args.batch)
                             for loops in (8, 16)}
        metrics["shuffled_checkpoint"] = evaluate(swapped, test, BACKEND, 8, args.batch)
        result[task] = metrics
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("runs/process/clrs-capture"))
    parser.add_argument("--activations", type=Path, default=Path("runs/process/clrs-activations"))
    parser.add_argument("--zoo", type=Path, default=ZOO)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--shots", type=int, default=12)
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[44, 45, 46])
    parser.add_argument("--arms", choices=EVIDENCE, nargs="+", default=list(CONDITIONS))
    parser.add_argument("--out", type=Path, default=Path("runs/process/clrs-multimodal.json"))
    args = parser.parse_args()
    if min(args.steps, args.shots, args.batch) < 1 or args.shots > 12 or 2 * args.shots + args.batch > 32:
        parser.error("use positive budgets, at most 12 shots and at most 32 total training probes")
    torch.set_num_threads(1)
    pool = [entry for seed in (0, 1) for entry in sources(args, seed)]
    heldout = list(sources(args, 2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in args.seeds:
        arms = {}
        for arm in args.arms:
            print(f"seed {seed}: {arm} evidence", flush=True)
            model, cost = measured(train, pool, arm, args, seed)
            arms[arm] = {"cost": cost, "tasks": measure(model, heldout, args, arm)}
        runs.append({"seed": seed, "arms": arms})
        args.out.write_text(json.dumps({"steps": args.steps, "shots": args.shots, "runs": runs}, indent=2) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()

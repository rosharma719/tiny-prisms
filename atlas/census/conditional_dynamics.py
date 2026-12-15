"""Test support-conditioned dynamics, verified channel views and transition libraries."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from atlas.census.dynamics import DATA, Net, norm, score


def describe(trajectory, endpoint_only=False):
    start, end = trajectory[:, 0], trajectory[:, -1]
    change = end - start
    if not endpoint_only:
        change = torch.diff(trajectory, dim=1).abs().amax(1)
    return torch.cat((end.mean((0, 2, 3)), change.square().mean((0, 2, 3)).sqrt()))


class Conditional(nn.Module):
    def __init__(self, modules, routed, channels=128, witness=32):
        super().__init__()
        self.context = nn.Sequential(nn.LayerNorm(2 * channels), nn.Linear(2 * channels, 48), nn.GELU())
        self.a = nn.Linear(channels, witness)
        self.b = nn.Linear(channels, witness)
        self.rows = nn.Linear(channels, witness)
        self.cols = nn.Linear(channels, witness)
        self.modules_count = modules
        self.routed = routed
        self.width = 256 // modules
        self.hidden = nn.Linear(channels + 3 * witness + 48, modules * self.width)
        self.readouts = nn.Parameter(torch.empty(modules, self.width, channels))
        nn.init.xavier_uniform_(self.readouts.view(256, channels))
        self.route = nn.Linear(48, modules)

    def forward(self, state, context, suppress=None):
        t = norm(state).movedim(1, -1)
        n = t.shape[1]
        count = torch.einsum("bukh,bkvh->buvh", self.a(t).sigmoid(), self.b(t).sigmoid()) / n
        rows = self.rows(t).mean(2, keepdim=True).expand(-1, -1, n, -1)
        cols = self.cols(t).mean(1, keepdim=True).expand(-1, n, -1, -1)
        c = self.context(context)
        condition = c.view(1, 1, 1, -1).expand(len(t), n, n, -1)
        h = F.gelu(self.hidden(torch.cat((t, count, rows, cols, condition), -1)))
        h = h.unflatten(-1, (self.modules_count, self.width))
        gate = self.route(c).softmax(-1) if self.routed else c.new_ones(self.modules_count) / self.modules_count
        if suppress is not None:
            gate = gate * (torch.arange(self.modules_count, device=c.device) != suppress)
        delta = torch.einsum("buvmh,mhc,m->bcuv", h, self.readouts, gate * self.modules_count)
        return state + delta


def rollout(model, start, context, loops, suppress=None):
    states = []
    for _ in range(loops):
        start = model(start, context, suppress)
        states.append(start)
    return torch.stack(states, dim=1)


def train(model, group, steps, args, paired, latent, endpoint):
    device = next(model.parameters()).device
    rng = np.random.default_rng(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed + 503)
    # Fixed, independently seeded target projection keeps the auxiliary loss from collapsing.
    projection = torch.randn(128, 32, generator=generator, device=device) / 128**0.5
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(steps):
        teacher = group[int(rng.integers(len(group)))]
        support = teacher.z["support"]
        query = teacher.z["query"]
        selected = rng.choice(len(query), 4, replace=False)
        truth = query[selected].to(device)
        context = describe(support, endpoint).to(device)
        if paired:
            perm = torch.randperm(128, generator=generator, device=device)
            truth = truth[:, :, perm]
            context = context.view(2, 128)[:, perm].flatten()
        future = truth[:, 1:]
        variance = future.var((0, 3, 4), unbiased=False).mean(1).clamp_min(1e-6)
        free = rollout(model, truth[:, 0], context, future.shape[1])
        forced = model(truth[:, :-1].flatten(0, 1), context).unflatten(0, future.shape[:2])
        loss = ((free - future).square().mean((0, 2, 3, 4)) / variance).mean()
        loss += ((forced - future).square().mean((0, 2, 3, 4)) / variance).mean()
        if latent:
            if paired:
                residual = (free - future)[:, :, torch.argsort(perm)]
            else:
                residual = free - future
            projected = residual.movedim(2, -1) @ projection
            loss += 0.5 * (projected.square().mean((0, 2, 3, 4)) / variance).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


@torch.no_grad()
def evaluate(model, teacher, endpoint, seed):
    device = next(model.parameters()).device
    context = describe(teacher.z["support"], endpoint).to(device)
    query = teacher.z["query"].to(device)
    generator = torch.Generator(device=device).manual_seed(seed + 748)
    perm = torch.randperm(128, generator=generator, device=device)
    ordinary, reordered = [], []
    native = None
    for batch in query.split(4):
        native = rollout(model, batch[:, 0], context, 8)
        changed = rollout(model, batch[:, 0, perm], context.view(2, 128)[:, perm].flatten(), 8)
        ordinary.append(native.cpu())
        reordered.append(changed[:, :, torch.argsort(perm)].cpu())
    result = {"native": score(teacher, torch.cat(ordinary), False),
              "reordered": score(teacher, torch.cat(reordered), False)}
    if model.modules_count > 1:
        baseline = native[:, -1]
        effects = []
        for slot in range(model.modules_count):
            delta = rollout(model, query[-4:, 0], context, 8, suppress=slot)[:, -1] - baseline
            energy = delta.square().mean((0, 1))
            effects.append({"mean_squared_change": float(energy.mean()),
                            "largest_pair_energy_share": float(energy.max() / energy.sum().clamp_min(1e-12))})
        result["module_removal"] = effects
    return result


def run(args):
    torch.set_num_threads(args.threads)
    nets = [Net(entry) for entry in json.loads((DATA / "index.json").read_text())]
    holdouts = {"seed2": [n for n in nets if n.seed == 2],
                "algorithm": [n for n in nets if n.task in ("bfs", "bellman_ford", "dfs")]}
    arms = {
        "endpoint": (1, False, False, False, True),
        "trace": (1, False, False, False, False),
        "trace-latent": (1, False, False, True, False),
        "view": (1, False, True, False, False),
        "view-latent": (1, False, True, True, False),
        "slots": (4, False, False, False, False),
        "gated": (4, True, False, False, False),
    }
    report = {"seed": args.seed, "steps": args.steps, "folds": {}}
    for split in args.holdouts:
        held = holdouts[split]
        group = [n for n in nets if n not in held]
        results = report["folds"].setdefault(split, {})
        for name in args.arms:
            slots, routed, paired, latent, endpoint = arms[name]
            torch.manual_seed(args.seed)
            model = Conditional(slots, routed).to(args.device)
            start = perf_counter()
            train(model, group, args.steps, args, paired, latent, endpoint)
            results[name] = {"parameters": sum(p.numel() for p in model.parameters()),
                             "training_seconds": perf_counter() - start,
                             "teachers": {n.name: evaluate(model, n, endpoint, args.seed) for n in held}}
            args.out.parent.mkdir(parents=True, exist_ok=True)
            temp = args.out.with_suffix(".tmp")
            temp.write_text(json.dumps(report, indent=2) + "\n")
            temp.replace(args.out)
            print(split, name, round(results[name]["training_seconds"], 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=6101)
    parser.add_argument("--holdouts", choices=("seed2", "algorithm"), nargs="+", default=["seed2", "algorithm"])
    parser.add_argument("--arms", nargs="+", default=[
        "trace", "view", "trace-latent", "view-latent", "endpoint", "slots", "gated",
    ])
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

"""Compare transferred online update operators on disjoint linear regression tasks."""

import copy
import json
import math
from time import perf_counter

import torch
from torch import nn

from .benchmark import OUT

D = 4
COUNTS = (0, 1, 2, 4, 8, 16)
NOISE = 0.15


def episodes(seed, size, family):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(size, 16, D, generator=g)
    # Each task has different evidence geometry; query directions remain isotropic.
    scales = 0.25 + 1.75 * torch.rand(size, 1, D, generator=g)
    x = x * scales
    query = torch.randn(size, 12, D, generator=g)
    w = torch.randn(size, D, generator=g)
    if family == "sparse":
        w *= torch.rand(size, D, generator=g).argsort(-1).lt(2) * math.sqrt(2)
    elif family == "sign":
        w = w.sign()
    y = (x * w[:, None]).sum(-1) + NOISE * torch.randn(size, 16, generator=g)
    return x, y, query, (query * w[:, None]).sum(-1)


class Update(nn.Module):
    def __init__(self, seed, adaptive=True):
        super().__init__()
        torch.manual_seed(seed)
        self.scale = nn.Parameter(torch.tensor(0.0))
        self.adaptive = adaptive
        if adaptive:
            self.net = nn.Sequential(
                nn.Linear(D * D + D, 32), nn.Tanh(), nn.Linear(32, D)
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def direction(self, x, gram, n):
        center = self.scale.sigmoid() * x / (1 + x.square().sum(-1, keepdim=True))
        if not self.adaptive:
            return center
        state = torch.cat((gram.flatten(1) / (n + 1), x), dim=-1)
        return center + 0.25 * self.net(state)


def rollout(batch, direction):
    x, y, query, truth = batch
    w = torch.zeros_like(x[:, 0])
    gram = x.new_zeros(len(x), D, D)
    trajectory = [query @ w.unsqueeze(-1)]
    for i, (current, value) in enumerate(zip(x.unbind(1), y.unbind(1), strict=True)):
        residual = value - (w * current).sum(-1)
        update = direction(current, gram, i, residual)
        w = w + update
        gram = gram + current.unsqueeze(-1) * current.unsqueeze(-2)
        if i + 1 in COUNTS:
            trajectory.append(query @ w.unsqueeze(-1))
    return (
        (torch.stack(trajectory, dim=1).squeeze(-1) - truth[:, None]).square().mean(-1)
    )


def operator(model):
    return lambda x, gram, n, residual: model.direction(x, gram, n) * residual[:, None]


def training(model, seed, steps, family):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    for i in range(steps):
        batch = episodes(seed + i, 64, family)
        loss = rollout(batch, operator(model))[:, 1:].mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
    return model.eval()


def analytic(x, gram, _n, residual):
    inv = torch.linalg.solve(gram + NOISE**2 * torch.eye(D), x[..., None]).squeeze(-1)
    return inv * (residual / (1 + (x * inv).sum(-1)))[:, None]


@torch.no_grad()
def fit_maps(donor, receiver, route):
    x, y, _, _ = episodes(route, 192, "gaussian")
    gram = torch.zeros(len(x), D, D)
    state = torch.zeros_like(x[:, 0])
    predictors, responses = [], []
    for i, (example, label) in enumerate(zip(x.unbind(1), y.unbind(1), strict=True)):
        residual = label - (state * example).sum(-1)
        ordinary = receiver.direction(example, gram, i) * residual[:, None]
        refined = donor.direction(example, gram, i) * residual[:, None]
        design = torch.cat(
            (ordinary, (gram @ ordinary[..., None]).squeeze(-1) / (i + 1)), -1
        )
        predictors.append(design)
        responses.append(refined - ordinary)
        state += ordinary
        gram += example.unsqueeze(-1) * example.unsqueeze(-2)
    a, b = torch.cat(predictors), torch.cat(responses)
    matrix = torch.linalg.solve(a.T @ a + 0.25 * torch.eye(2 * D), a.T @ b)
    return b.mean(0), matrix


@torch.no_grad()
def assess(arms, seed):
    rows = {}
    for family in ("sparse", "sign"):
        batch = episodes(seed + (family == "sign"), 256, family)
        rows[family] = {k: rollout(batch, op).tolist() for k, op in arms.items()}
    return rows


def main():
    torch.set_num_threads(3)
    start = perf_counter()
    report = {"counts": COUNTS, "lineages": {}}
    for seed in range(3):
        base = training(
            Update(750200 + seed, adaptive=False), 750300 + 1000 * seed, 190, "gaussian"
        )
        donor = training(Update(752800 + seed), 752900 + 1000 * seed, 700, "gaussian")
        static, matrix = fit_maps(donor, base, 766550 + seed)
        rng = torch.Generator().manual_seed(755600 + seed)
        shuffled = matrix[:, torch.randperm(D, generator=rng)]

        def map_update(x, gram, n, residual, m=matrix, base=base):
            raw = operator(base)(x, gram, n, residual)
            features = torch.cat(
                (raw, (gram @ raw[..., None]).squeeze(-1) / (n + 1)), dim=-1
            )
            return raw + features @ m

        arms = {
            "ordinary": operator(base),
            "analytic": analytic,
            "static": lambda x, g, n, e, base=base, static=static: (
                operator(base)(x, g, n, e) + static
            ),
            "conditioned-map": map_update,
            "shuffled-map": lambda x, g, n, e, shuffled=shuffled, map_update=map_update: (
                map_update(x, g, n, e, shuffled)
            ),
            "donor-module": operator(donor),
        }
        for count in (16, 64, 256, 700):
            initial = Update(755650 + seed)
            initial.scale.data.copy_(base.scale.data)
            conventional = training(initial, 760000 + seed * 1000, count, "gaussian")
            warm = training(
                copy.deepcopy(donor), 760000 + seed * 1000, count, "gaussian"
            )
            arms[f"direct-{count}"] = operator(conventional)
            arms[f"transfer-{count}"] = operator(warm)
        outcomes = assess(arms, 760800 + seed * 1000)
        report["lineages"][seed] = outcomes
        report["seconds"] = perf_counter() - start
        (OUT / "update-transfer.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            seed,
            {
                k: round(torch.tensor(v).mean(0)[-1].item(), 4)
                for k, v in outcomes["sparse"].items()
            },
            flush=True,
        )


if __name__ == "__main__":
    main()

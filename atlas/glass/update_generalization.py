"""Stress-test learned regression updates across dimensions, evidence noise and features."""

import argparse
import copy
import json
import math
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from .benchmark import OUT

COUNTS = (0, 1, 2, 4, 8, 16)
BATCH = 48


def rng(seed):
    return torch.Generator().manual_seed(seed)


def batch(seed, size, dim, noise="gaussian", family="linear"):
    g = rng(seed)
    raw_dim = dim // 2 if family == "quadratic" else dim
    x = torch.randn(size, 16, raw_dim, generator=g)
    x *= 0.35 + 1.5 * torch.rand(size, 1, raw_dim, generator=g)
    query = torch.randn(size, 8, raw_dim, generator=g)
    if family == "quadratic":
        # Supply the feature map explicitly to each arm, including analytic ridge.
        x = torch.cat((x, (x.square() - 1) / math.sqrt(2)), -1)
        query = torch.cat((query, (query.square() - 1) / math.sqrt(2)), -1)
    w = torch.randn(size, dim, generator=g) / math.sqrt(dim)
    error = 0.15 * torch.randn(size, 16, generator=g)
    if noise == "impulse":
        error += (torch.rand(size, 16, generator=g) < 0.12) * (
            2.0 * torch.randn(size, 16, generator=g)
        )
    if noise == "hetero":
        error *= 0.5 + x[..., 0].abs() * 1.5
    observations = (x * w[:, None]).sum(-1) + error
    return x, observations, query, (query * w[:, None]).sum(-1)


def plain(x, _gram, _n, residual):
    return 0.75 * x * residual[:, None] / (1 + x.square().sum(-1, keepdim=True))


class UpdateCore(nn.Module):
    """Two updater architectures with a shared evidence/state interface."""

    def __init__(self, style, seed):
        super().__init__()
        generator = rng(seed)
        self.style = style
        self.in_layer = nn.Linear(5, 24)
        self.out = nn.Linear(24, 3)
        with torch.no_grad():
            self.in_layer.weight.normal_(0, 0.2, generator=generator)
            self.in_layer.bias.zero_()
            self.out.weight.zero_()
            self.out.bias.zero_()

    def forward(self, x, gram, n, residual):
        diagonal = gram.diagonal(dim1=-2, dim2=-1)
        mean_diag = diagonal.mean(-1, keepdim=True)
        norm = x.square().sum(-1, keepdim=True)
        gx = (gram @ x[..., None]).squeeze(-1) / (1 + diagonal.sum(-1, keepdim=True))
        global_features = torch.cat(
            (
                mean_diag / (n + 1),
                norm.log1p(),
                residual.abs()[:, None].log1p(),
                torch.full_like(norm, math.log1p(n) / 3),
                gx.square().mean(-1, keepdim=True).log1p(),
            ),
            -1,
        )
        if self.style == "coordinate":
            features = global_features[:, None, :].expand(-1, x.size(-1), -1)
            features = torch.cat((features[..., :4], diagonal[..., None] / (n + 1)), -1)
            scale, correction, clip = self.out(self.in_layer(features).tanh()).unbind(
                -1
            )
        else:
            scale, correction, clip = self.out(
                self.in_layer(global_features).tanh()
            ).unbind(-1)
            scale, correction, clip = (z[:, None] for z in (scale, correction, clip))
        # The residual enters with sign preserved, with a learned robust cap.
        innovation = residual[:, None] / (
            1 + 0.15 * F.softplus(clip - 2) * residual.abs()[:, None]
        )
        return (
            ((0.75 + 0.7 * scale.tanh()) * x + correction.tanh() * gx)
            * innovation
            / (1 + norm)
        )


class Learner(nn.Module):
    def __init__(self, style, seed):
        super().__init__()
        self.core = UpdateCore(style, seed)
        self.residual_gain = nn.Parameter(torch.tensor(0.0))
        self.step_gain = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, gram, n, residual):
        return self.step_gain.exp() * self.core(
            x, gram, n, residual * self.residual_gain.exp()
        )


def rollout(data, step):
    x, y, query, truth = data
    estimate = torch.zeros_like(x[:, 0])
    gram = x.new_zeros(len(x), x.size(-1), x.size(-1))
    errors = [truth.square().mean(-1)]
    for n, (obs, target) in enumerate(zip(x.unbind(1), y.unbind(1), strict=True)):
        error = target - (obs * estimate).sum(-1)
        estimate = estimate + step(obs, gram, n, error)
        gram = gram + obs[..., None] * obs[:, None, :]
        if n + 1 in COUNTS:
            errors.append(
                ((query @ estimate[..., None]).squeeze(-1) - truth).square().mean(-1)
            )
    return torch.stack(errors, dim=-1)


def ridge(penalty):
    def step(x, gram, _n, residual):
        eye = torch.eye(x.size(-1), dtype=x.dtype, device=x.device)
        gain = torch.linalg.solve(gram + penalty * eye, x[..., None]).squeeze(-1)
        return gain * (residual / (1 + (x * gain).sum(-1)))[:, None]

    return step


def huber(data, delta=0.35):
    x, y, query, truth = data
    eye = torch.eye(x.size(-1), dtype=x.dtype, device=x.device)
    errors = [truth.square().mean(-1)]
    for count in COUNTS[1:]:
        a, b = x[:, :count], y[:, :count, None]
        w = torch.linalg.solve(a.mT @ a + 0.08 * eye, a.mT @ b)
        for _ in range(5):
            weight = delta / (a @ w - b).abs().clamp_min(delta)
            w = torch.linalg.solve(
                a.mT @ (weight * a) + 0.08 * eye, a.mT @ (weight * b)
            )
        errors.append(((query @ w).squeeze(-1) - truth).square().mean(-1))
    return torch.stack(errors, -1)


def train(model, seed, updates, spec, *, lr=0.006):
    start = perf_counter()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for i in range(updates):
        data = batch(seed + i, BATCH, *spec)
        loss = rollout(data, model)[:, 1:].mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()
    return {
        "updates": updates,
        "episodes": updates * BATCH,
        "seconds": perf_counter() - start,
    }


def transplant(host, source):
    target = copy.deepcopy(host)
    target.core = copy.deepcopy(source.core)
    return target


def stitch(core, axes):
    def step(x, gram, n, residual):
        return core(x @ axes, axes.T @ gram @ axes, n, residual) @ axes.T

    return step


def orientation(seed, dim):
    return torch.linalg.qr(torch.randn(dim, dim, generator=rng(seed))).Q


SPECS = {
    "2d": (2, "gaussian", "linear"),
    "4d": (4, "gaussian", "linear"),
    "8d": (8, "gaussian", "linear"),
    "16d": (16, "gaussian", "linear"),
    "8d-impulse": (8, "impulse", "linear"),
    "8d-hetero": (8, "hetero", "linear"),
    "quadratic": (8, "gaussian", "quadratic"),
    "quadratic-impulse": (8, "impulse", "quadratic"),
}


@torch.no_grad()
def score(data, models):
    result = {}
    for name, model in models.items():
        started = perf_counter()
        error = huber(data) if name == "huber" else rollout(data, model)
        result[name] = {"errors": error.tolist(), "seconds": perf_counter() - started}
    return result


def compare(lineage, source_steps, target_steps):
    seed = 951000 + 10000 * lineage
    source = Learner("coordinate", seed)
    pretrained = Learner("polynomial", seed + 1)
    source_spec = (4, "gaussian", "linear")
    cost = {
        "donor": train(source, seed + 1000, source_steps, source_spec),
        "ordinary-pretraining": train(
            pretrained, seed + 1000, source_steps, source_spec
        ),
    }
    record = {}
    for i, (label, spec) in enumerate(SPECS.items()):
        base = Learner("polynomial", seed + 10 + i)
        direct = copy.deepcopy(base)
        standard = copy.deepcopy(pretrained)
        graft = transplant(base, source)
        full = copy.deepcopy(source)
        block = seed + 2000 + 500 * i
        charges = {
            "direct": train(direct, block, target_steps, spec),
            "ordinary-pretrained": train(standard, block, target_steps, spec),
            "modular": train(graft, block, target_steps, spec),
            "full-source": train(full, block, target_steps, spec),
        }
        heldout = batch(seed + 8500 + i, 192, *spec)
        arms = {
            "scalar": plain,
            "frozen-donor": source,
            "frozen-pretrained": pretrained,
            "direct": direct,
            "ordinary-pretrained": standard,
            "modular": graft,
            "full-source": full,
            "ridge": ridge(0.08),
            "huber": None,
        }
        record[label] = {"evaluation": score(heldout, arms), "target_cost": charges}
        if label == "quadratic":
            x, y, query, truth = heldout
            width = x.size(-1) // 2
            record["quadratic-raw-input"] = {
                "evaluation": score(
                    (x[..., :width], y, query[..., :width], truth), arms
                ),
                "target_cost": charges,
            }
    return {"source_cost": cost, "panels": record}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-steps", type=int, default=240)
    parser.add_argument("--target-steps", type=int, default=48)
    parser.add_argument("--lineages", type=int, default=3)
    args = parser.parse_args()
    if (
        not 0 < args.source_steps < 1000
        or not 0 < args.target_steps < 499
        or args.lineages < 1
    ):
        parser.error("Use positive budgets within the disjoint seed ranges")
    torch.set_num_threads(3)
    report = {"counts": COUNTS, "specs": SPECS, "lineages": {}}
    for seed in range(args.lineages):
        report["lineages"][seed] = compare(seed, args.source_steps, args.target_steps)
        (OUT / "update-generalization.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(seed, flush=True)


if __name__ == "__main__":
    main()

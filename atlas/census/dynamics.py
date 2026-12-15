"""Dynamics pilot: predict a held-out network's execution on new graphs from watching it compute.

Protocol: experiments/06-composable-faculties/dynamics-pilot.md. Data: atlas/census/trajectories.py.

Arms, scored on each held-out network's query graphs:
- persistence: z_{t+1} = z_t;
- neighbor: the training network most similar by linear CKA on the support graphs, its own recorded
  trajectory on the same query graph, mapped into this network's coordinates through activation
  alignment and a per-channel affine map fitted on support;
- scratch: a pair-state transition model trained from random initialization on this network's support;
- shared: the same model pretrained across the training networks, applied unchanged;
- adapted: shared, then trained on this network's support for the same number of steps as scratch.
Shared and adapted run in native coordinates and in activation-aligned coordinates (residual channels
matched to one reference network). Scores: rollout and one-step 1 - R^2 over loops 1-8, normalized per
network and loop, and agreement of the network's own read-out decisions after loop 8.

    runs/emergence/theta-env/bin/python -m atlas.census.dynamics
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.numpy import load_file
from torch import nn
from torch.nn import functional as F

ZOO = Path("runs/census/cold-attention")
DATA = Path("runs/census/trajectories")
OUT = Path("runs/census/dynamics-pilot.json")
REFERENCE = "census/bfs/seed0"
LOOPS = 8


# ------------------------------------------------------------------------------------------- data
class Net:
    def __init__(self, entry):
        self.name, self.task, self.outputs = entry["name"], entry["task"], [tuple(o) for o in entry["outputs"]]
        self.seed = int(self.name.rsplit("seed", 1)[1])
        raw = np.load(DATA / entry["file"])
        self.z = {s: torch.from_numpy(raw[f"{s}/z"].astype(np.float32)) for s in ("support", "query")}  # B,L+1,D,N,N
        self.decisions = {n: torch.from_numpy(raw[f"query/{n}"][:, -1]) for n, _ in self.outputs}
        flat = load_file(ZOO / "census" / self.task / f"seed{self.seed}" / "model.safetensors")
        self.head = {k: torch.from_numpy(np.asarray(v, np.float32)) for k, v in flat.items() if not k.startswith("blk/")}
        self.perm = torch.arange(self.z["support"].shape[2])

    def view(self, split, aligned):
        z = self.z[split]
        return z[:, :, self.perm] if aligned else z


def norm(z):
    return (z - z.mean(1, keepdim=True)) / torch.sqrt(z.var(1, keepdim=True, unbiased=False) + 1e-6)


def readout(net, z, kind, name):
    """Torch port of witness_clrs.model.readout for the census block's graph outputs; z [B, D, N, N]."""
    t, h = norm(z), net.head
    if kind == "node":
        return torch.einsum("bcij,c->bij", t, h["w_node"])
    if kind == "one":
        w = h.get(f"one30/{name}", h.get("w_one"))
        return torch.einsum("bcn,c->bn", torch.diagonal(t, dim1=2, dim2=3), w)
    if kind == "nmask":
        return torch.einsum("bcn,c->bn", torch.diagonal(t, dim1=2, dim2=3), h["w_mask"]) + h["b_mask"]
    if kind == "emask":
        lg = torch.einsum("bcij,c->bij", t, h["w_mask"]) + h["b_mask"]
        return (lg + lg.transpose(1, 2)) / 2
    p = torch.einsum("bcij,cd->bdij", t, h["P"]) + h["bP"][None, :, None, None]
    r = torch.einsum("bcij,cd->bdij", t, h["Rr"]) + h["bR"][None, :, None, None]
    return torch.einsum("bcik,bckj->bijk", p, r) / p.shape[1] ** 0.5


def decide(lg, kind):
    return (lg > 0).long() if kind in ("nmask", "emask") else lg.argmax(-1)


def agreement(net, z_final):
    """Share of the network's own loop-8 decisions reproduced from predicted native states."""
    right = total = 0
    for name, kind in net.outputs:
        got = decide(readout(net, z_final, kind, name), kind)
        want = net.decisions[name].long()
        right += int((got == want).sum())
        total += want.numel()
    return right / total


# ------------------------------------------------------------------------------------------- alignment
def flat_states(z):
    """Pairs x channels over loops 0..7 (as in align.py), from [B, L+1, D, N, N]."""
    return z[:, :LOOPS].permute(0, 1, 3, 4, 2).reshape(-1, z.shape[2])


def match(x, y):
    from scipy.optimize import linear_sum_assignment

    zx = (x - x.mean(0)) / (x.std(0) + 1e-8)
    zy = (y - y.mean(0)) / (y.std(0) + 1e-8)
    corr = (zx.T @ zy / len(x)).numpy()
    rows, cols = linear_sum_assignment(-corr)
    return torch.from_numpy(cols[np.argsort(rows)])


def cka(x, y):
    x, y = x - x.mean(0), y - y.mean(0)
    return float((x.T @ y).square().sum() / torch.sqrt((x.T @ x).square().sum() * (y.T @ y).square().sum()))


# ------------------------------------------------------------------------------------------- model
class Step(nn.Module):
    """A pair-state transition: soft witness counts over k of gated tests on (u, k) and (k, v)."""

    def __init__(self, channels=128, hidden=64):
        super().__init__()
        self.a, self.b = nn.Linear(channels, hidden), nn.Linear(channels, hidden)
        self.mix = nn.Sequential(nn.Linear(channels + 3 * hidden, 2 * channels), nn.GELU(),
                                 nn.Linear(2 * channels, channels))
        self.rows, self.cols = nn.Linear(channels, hidden), nn.Linear(channels, hidden)

    def forward(self, z):  # z [B, D, N, N]
        t = norm(z).permute(0, 2, 3, 1)  # B, N, N, D
        n = t.shape[1]
        count = torch.einsum("bukh,bkvh->buvh", self.a(t).sigmoid(), self.b(t).sigmoid()) / n
        rows = self.rows(t).mean(2, keepdim=True).expand(-1, -1, n, -1)
        cols = self.cols(t).mean(1, keepdim=True).expand(-1, n, -1, -1)
        return z + self.mix(torch.cat([t, count, rows, cols], -1)).permute(0, 3, 1, 2)


def rollout(model, z0, loops=LOOPS):
    out, z = [], z0
    for _ in range(loops):
        z = model(z)
        out.append(z)
    return torch.stack(out, 1)


def scale(z):
    """Per-loop channel variance of a trajectory [B, L+1, D, N, N], for normalized losses."""
    return z.var(dim=(0, 3, 4), unbiased=False).mean(-1).clamp_min(1e-6)[1:]  # L


def loss_on(model, z, var):
    one = model(z[:, :-1].flatten(0, 1)).unflatten(0, (z.shape[0], LOOPS))
    roll = rollout(model, z[:, 0])
    err1 = ((one - z[:, 1:]) ** 2).mean(dim=(0, 2, 3, 4)) / var
    errr = ((roll - z[:, 1:]) ** 2).mean(dim=(0, 2, 3, 4)) / var
    return err1.mean() + errr.mean()


def train(model, batches, steps, lr, rng):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    device = next(model.parameters()).device
    for _ in range(steps):
        z, var = batches[int(rng.integers(len(batches)))]
        pick = torch.from_numpy(rng.choice(z.shape[0], min(4, z.shape[0]), replace=False))
        loss = loss_on(model, z[pick].to(device), var.to(device))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model


def fit_timed(model, batches, steps, lr, rng):
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = perf_counter()
    model = train(model, batches, steps, lr, rng)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return model, perf_counter() - started


@torch.no_grad()
def score(net, predicted, aligned):
    """1 - R^2 per loop (rollout), averaged, and decision agreement, in the network's native coordinates."""
    truth = net.z["query"]
    if aligned:
        inverse = torch.argsort(net.perm)
        predicted = predicted[:, :, inverse]
    var = scale(truth)
    err = ((predicted - truth[:, 1:]) ** 2).mean(dim=(0, 2, 3, 4)) / var
    return {"rollout": float(err.mean()), "per_loop": [round(float(v), 4) for v in err],
            "agreement": agreement(net, predicted[:, -1])}


@torch.no_grad()
def one_step(model, net, aligned):
    z = net.view("query", aligned).to(next(model.parameters()).device)
    pred = model(z[:, :-1].flatten(0, 1)).unflatten(0, (z.shape[0], LOOPS))
    err = ((pred - z[:, 1:]) ** 2).mean(dim=(0, 2, 3, 4)) / scale(z)
    return float(err.mean())


# ------------------------------------------------------------------------------------------- arms
def neighbor(test, train_nets):
    """Most CKA-similar training network's real query trajectory, mapped into test coordinates."""
    xs = flat_states(test.z["support"][:, 1:])
    best = max(train_nets, key=lambda n: cka(xs, flat_states(n.z["support"][:, 1:])))
    # Both are aligned to the reference; compose the two permutations to map best -> test channels.
    to_test = best.perm[torch.argsort(test.perm)]
    src_s, dst_s = best.z["support"][:, 1:, to_test], test.z["support"][:, 1:]
    s_mean, s_std = src_s.mean(dim=(0, 1, 3, 4)), src_s.std(dim=(0, 1, 3, 4)) + 1e-6
    d_mean, d_std = dst_s.mean(dim=(0, 1, 3, 4)), dst_s.std(dim=(0, 1, 3, 4)) + 1e-6
    q = best.z["query"][:, 1:, to_test]
    shape = (1, 1, -1, 1, 1)
    pred = (q - s_mean.view(shape)) / s_std.view(shape) * d_std.view(shape) + d_mean.view(shape)
    return pred, best.name


def ridge_neighbor(test, source, penalty=0.01):
    """Map the selected neighbor's trajectories with a support-only linear fit."""
    x = flat_states(source.z["support"][:, 1:])
    y = flat_states(test.z["support"][:, 1:])
    xm, ym = x.mean(0), y.mean(0)
    xs = x.std(0).clamp_min(1e-5)
    x = (x - xm) / xs
    covariance = x.T @ x / len(x)
    weights = torch.linalg.solve(covariance + penalty * torch.eye(x.shape[1]), x.T @ (y - ym) / len(x))
    query = source.z["query"][:, 1:].movedim(2, -1)
    return (((query - xm) / xs) @ weights + ym).movedim(-1, 2)


def folds(nets, kind):
    if kind == "seeds":
        return [[n for n in nets if n.seed == s] for s in (0, 1, 2)]
    tasks = sorted({n.task for n in nets})
    return [[n for n in nets if tasks.index(n.task) % 4 == f] for f in range(4)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrain-steps", type=int, default=3000)
    parser.add_argument("--adapt-steps", type=int, default=300)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--holdouts", nargs="+", default=["seeds", "algorithms"])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out
    torch.set_num_threads(args.threads)
    nets = [Net(e) for e in json.loads((DATA / "index.json").read_text())]
    report = json.loads(out.read_text()) if out.exists() else {}
    report["settings"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    started = perf_counter()

    def batches(group, aligned, split=("support", "query")):
        out = []
        for n in group:
            for s in split:
                z = n.view(s, aligned)
                out.append((z, scale(z)))
        return out

    def build():
        return Step(hidden=args.hidden).to(args.device)

    @torch.no_grad()
    def predict(model, z):
        return torch.cat([rollout(model, batch.to(args.device)).cpu() for batch in z[:, 0].split(4)])

    # Scratch and persistence do not depend on the fold: once per network.
    per_net = report.setdefault("per_network", {})
    for n in nets:
        if n.name in per_net:
            continue
        rng = np.random.default_rng(1 + args.seed)
        torch.manual_seed(1 + args.seed)
        model, elapsed = fit_timed(build(), batches([n], False, ("support",)), args.adapt_steps, 1e-3, rng)
        z = n.z["query"]
        per_net[n.name] = {
            "persistence": score(n, z[:, :1].expand(-1, LOOPS, -1, -1, -1).clone(), False),
            "scratch": {**score(n, predict(model, z), False), "one_step": one_step(model, n, False),
                        "adaptation_seconds": elapsed},
        }
        out.write_text(json.dumps(report, indent=1))
        print("scratch", n.name, json.dumps({k: round(v["rollout"], 3) for k, v in per_net[n.name].items()}),
              f"{perf_counter() - started:.0f}s", flush=True)

    for kind in args.holdouts:
        section = report.setdefault(kind, {})
        for f, held in enumerate(folds(nets, kind)):
            train_nets = [n for n in nets if n not in held]
            ref = next((n for n in train_nets if n.name == REFERENCE), train_nets[0])
            reference_states = flat_states(ref.z["support"])
            for n in nets:
                n.perm = match(reference_states, flat_states(n.z["support"]))
            for aligned in (False, True):
                key = f"fold{f}-{'aligned' if aligned else 'native'}"
                if key in section:
                    continue
                rng = np.random.default_rng(2 + args.seed)
                torch.manual_seed(2 + args.seed)
                shared, pretraining = fit_timed(build(), batches(train_nets, aligned), args.pretrain_steps, 1e-3, rng)
                state = {k: v.clone() for k, v in shared.state_dict().items()}
                results = {}
                for n in held:
                    z = n.view("query", aligned)
                    entry = {"shared": {**score(n, predict(shared, z), aligned),
                                        "one_step": one_step(shared, n, aligned),
                                        "shared_pretraining_seconds": pretraining}}
                    adapted = build()
                    adapted.load_state_dict(state)
                    adapted, elapsed = fit_timed(adapted, batches([n], aligned, ("support",)), args.adapt_steps, 3e-4,
                                                np.random.default_rng(3 + args.seed))
                    entry["adapted"] = {**score(n, predict(adapted, z), aligned),
                                        "one_step": one_step(adapted, n, aligned), "adaptation_seconds": elapsed}
                    if not aligned:
                        pred, source = neighbor(n, train_nets)
                        entry["neighbor"] = {**score(n, pred, False), "source": source}
                        src = next(candidate for candidate in train_nets if candidate.name == source)
                        entry["ridge_neighbor"] = {**score(n, ridge_neighbor(n, src), False), "source": source}
                    results[n.name] = entry
                section[key] = results
                out.write_text(json.dumps(report, indent=1))
                print(kind, key, json.dumps({a: round(float(np.mean([r[a]["rollout"] for r in results.values()])), 3)
                                             for a in results[held[0].name]}), f"{perf_counter() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()

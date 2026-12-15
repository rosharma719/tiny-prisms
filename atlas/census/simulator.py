"""Gate 1: can a candidate architecture learn to simulate one census network (BFS seed 0) with abundant data?

Before asking a model to infer a network's computation from a few observations, qualify the simulator on one
teacher. Every candidate maps a 128-channel pair state z_t [B, D, N, N] to z_{t+1}, starts from the teacher's own
input embedding z_0, and is trained identically (same loss, steps, batch, schedule; learning rate chosen per
candidate on val from the same grid) on teacher trajectories of fresh 16-node BFS graphs.

Candidates:
- step: the dynamics pilot's transition model (atlas/census/dynamics.py, soft witness counts, hidden 64);
- replica: the census block's own architecture, randomly initialised as upstream does, trained with its
  straight-through hard bits (the teacher's architecture class, not its weights);
- triangle: a recurrent pair-state transformer whose attention runs over the third node k of (i, k) and (k, j);
- memory: the continuous-memory CLRS recipient (atlas/process/clrs_memory.py), a pair state plus node GRU memory.
Controls: teacher (the replica holding the teacher's weights; must be exact) and persistence (z_{t+1} = z_t).

Scores, in the teacher's coordinates: rollout 1 - R^2 per loop (MSE over the teacher's per-loop variance),
one-step error under teacher forcing, the teacher's own pointer read-out applied to the predicted states
(agreement with the teacher per node and per whole graph, and with the gold BFS tree), on new 16-node graphs and
on the official CLRS-30 test split (64 nodes). Interventions: the teacher's state after loop 1 or 2 (its 16-node
decisions settle by loop 3) is edited (one node's row shifted cyclically, or two nodes' rows swapped), and the
candidate, with any memory it built on the true history, must predict the teacher's continuation. Scored
separately: decisions the edit changes (ignoring the edit gets none), and decisions the teacher recomputes,
which differ both from the unedited run and from what the edited state itself reads (copying the edit forward
gets none).

    runs/emergence/theta-env/bin/python -m atlas.census.simulator verify
    runs/emergence/theta-env/bin/python -m atlas.census.simulator run
"""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.numpy import load_file
from torch import nn
from torch.nn import functional as F

from atlas.census.dynamics import Step
from atlas.process.clrs_memory import Memory

ZOO = Path("runs/census/cold-attention")
DATA = Path("runs/census/simulator")
TEACHER = "census/bfs/seed0"
LOOPS = 8
EDIT_AT = (1, 2)  # the BFS teacher's 16-node decisions settle by loop 3: edit while it is still computing
CANDIDATES = ("step", "replica", "triangle", "memory")
KEYS = ("A", "adj", "pos", "s1", "m")


# ------------------------------------------------------------------------------------------- the census block in torch
def norm(t):
    return (t - t.mean(1, keepdim=True)) * torch.rsqrt(t.var(1, keepdim=True, unbiased=False) + 1e-6)


def lin(t, w, b=None):
    y = torch.einsum("bcij,cd->bdij", t, w)
    return y if b is None else y + b[None, :, None, None]


def gelu(x):
    return F.gelu(x, approximate="tanh")  # jax.nn.gelu's default


def hard(bit, smooth):
    """Forward the hard bit, backward the smooth surrogate's slope (upstream st_hard)."""
    return bit.to(smooth.dtype) + (smooth - smooth.detach())


def graph_weight_features(weights, live):
    """Port the zoo's graph-relative weight features for weighted teachers."""
    def median(values, valid):
        count = valid.sum(1)
        ordered = values.masked_fill(~valid, math.inf).sort(1).values
        lo = ((count - 1).clamp_min(0) // 2)[:, None]
        hi = (count // 2)[:, None]
        return (ordered.gather(1, lo) + ordered.gather(1, hi)).flatten() / 2, count > 0

    active = live > 0
    real = active[:, :, None] & active[:, None, :]
    diag = torch.eye(weights.shape[-1], dtype=torch.bool, device=weights.device)
    positive = weights > 0
    masked = weights.masked_fill(~positive, math.inf)
    lightest = torch.minimum(masked, masked.transpose(1, 2)).masked_fill(~real | diag, math.inf).amin(-1)
    edge, has_edge = median(lightest, lightest.isfinite())
    self_weights = weights.diagonal(dim1=1, dim2=2)
    loop, has_loop = median(self_weights, (self_weights > 0) & active)
    scale = torch.where(has_edge, edge, torch.where(has_loop, loop, torch.ones_like(edge)))
    units = torch.where(positive, weights / scale[:, None, None], 1.0)
    features = (units / (1 + units / 16), units.log().clamp(-4, 4), (-units).exp())
    return tuple(value.masked_fill(~positive, 0) for value in features)


def embed(h, x):
    """Upstream graph embedding, including graph-relative features for weighted teachers."""
    A, adj, m = x["A"], x["adj"], x["m"]
    n = A.shape[-1]
    has = (A != 0).to(A.dtype)
    eye = torch.eye(n, dtype=A.dtype, device=A.device).expand_as(A)
    T = lambda t: t.transpose(1, 2)
    weight, extra = A, ()
    if h["e1"].shape[0] == 11:
        weight, *unit_features = graph_weight_features(A, m)
        extra = tuple(value for feature in unit_features for value in (feature, T(feature)))
    e = torch.stack((weight, T(weight), has, T(has), adj, T(adj), eye, *extra), -1)
    z = gelu(e @ h["e1"] + h["eb1"]) @ h["e2"] + e @ h["E"] + h["eb"]
    f = torch.stack([x["pos"], x["s1"]], -1)
    z = z + (f @ h["R"])[:, :, None] + (f @ h["C"])[:, None]
    z = z * (m[:, :, None] * m[:, None, :])[..., None]
    return z.permute(0, 3, 1, 2)


def pointer_logits(h, z, m):
    return torch.einsum("bcij,c->bij", norm(z), h["w_node"]).masked_fill(m[:, None, :] == 0, -1e9)


def census_loop(b, z, m):
    """Upstream census_loop with the count half's st_hard bits and soft_clip on theta."""
    t = norm(z)
    xa, xc = lin(t, b["a"], b["ba"]), lin(t, b["b"], b["bb"])
    h = b["th_t"].shape[0]
    sa, sc = xa[:, :h].sigmoid(), xc[:, :h].sigmoid()
    A, C = hard(xa[:, :h] > 0, sa), hard(xc[:, :h] > 0, sc)
    count = torch.matmul(A * m[:, None, None, :], C * m[:, None, :, None])
    d = count[:, 0::2] - count[:, 1::2]
    s = d.sigmoid()
    counts = torch.stack([hard(d > 0, s), hard(d == 0, 4 * s * (1 - s))], 2).reshape(count.shape)
    th = b["th_t"] + (b["th_t"].clamp(0, 1) - b["th_t"]).detach()
    ca, cc = F.softplus(-xa[:, h:]), F.softplus(-xc[:, h:])
    n, best = z.shape[-1], []
    chunk = max(1, min(h, 2 ** 23 // (z.shape[0] * n ** 3)))  # channels per pass: at most ~8M entries
    for c in range(0, h, chunk):
        P, Q = ca[:, c:c + chunk, :, :, None], cc[:, c:c + chunk, None, :, :]
        v = torch.maximum(P, Q) + th[c:c + chunk, None, None, None] * torch.minimum(P, Q)
        best.append(v.masked_fill(m[:, None, None, :, None] == 0, math.inf).amin(3))
    y = torch.cat([counts, torch.exp(-torch.cat(best, 1))], 1)
    z = z + torch.sigmoid(lin(t, b["g"], b["bg"])) * lin(y, b["o"], b["bo"])
    return z + lin(gelu(lin(norm(z), b["f1"], b["bf1"])), b["f2"], b["bf2"])


def load_teacher():
    flat = load_file(ZOO / TEACHER / "model.safetensors")
    t = {k: torch.from_numpy(np.asarray(v, np.float32)) for k, v in flat.items()}
    return {k: v for k, v in t.items() if not k.startswith("blk/")}, {k[4:]: v for k, v in t.items() if k.startswith("blk/")}


@torch.no_grad()
def teacher_run(head, blk, x, loops=LOOPS, start=None):
    """Pair states z_0..z_loops [B, L+1, D, N, N] and pointer decisions after loops 1..L [B, L, N]."""
    z = embed(head, x) if start is None else start
    states, decisions = [z], []
    for _ in range(loops):
        z = census_loop(blk, z, x["m"])
        states.append(z)
        decisions.append(pointer_logits(head, z, x["m"]).argmax(-1))
    return torch.stack(states, 1), torch.stack(decisions, 1)


def edit(z, rng, kind):
    """Edit one state [B, D, N, N]: shift a random node's row cyclically (as clrs_capture), or swap two nodes' rows."""
    z = z.clone()
    n = z.shape[-1]
    for i in range(z.shape[0]):
        if kind == "shift":
            u = int(rng.integers(n))
            z[i, :, u] = torch.roll(z[i, :, u], -1, dims=-1)
        else:
            u, v = (int(k) for k in rng.choice(n, 2, replace=False))
            z[i, :, [u, v]] = z[i, :, [v, u]]
    return z


# ------------------------------------------------------------------------------------------- candidates
class Stateless(nn.Module):
    def start(self, z0, m):
        return None

    def step(self, z, m, mem):
        return self.f(z, m), mem


class StepSim(Stateless):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = Step(hidden=hidden)

    def f(self, z, m):
        return self.net(z)


class Replica(Stateless):
    def __init__(self, D=128, M=312, weights=None, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        r = lambda *s: torch.randn(*s, generator=g) * s[0] ** -0.5
        init = dict(a=r(D, D), b=r(D, D), g=r(D, D), o=r(D, D), f1=r(D, M), f2=r(M, D), ba=torch.zeros(D),
                    bb=torch.zeros(D), bg=torch.zeros(D), bo=torch.zeros(D), bf1=torch.zeros(M), bf2=torch.zeros(D),
                    th_t=torch.linspace(0, 1, D - D // 2))
        self.p = nn.ParameterDict({k: nn.Parameter((weights or init)[k].clone()) for k in init})

    def f(self, z, m):
        return census_loop(self.p, z, m)


class Triangle(Stateless):
    """Recurrent pair transformer: z_ij attends over k with keys from (i, k) and (k, j); values multiply the legs."""

    def __init__(self, D=128, d=64, heads=4, mlp=352):
        super().__init__()
        self.heads, self.dh = heads, d // heads
        self.ln, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.q, self.k1, self.k2 = nn.Linear(D, d), nn.Linear(D, d), nn.Linear(D, d)
        self.v1, self.v2 = nn.Linear(D, d), nn.Linear(D, d)
        self.gate, self.out = nn.Linear(D, d), nn.Linear(d, D)
        self.mlp = nn.Sequential(nn.Linear(D, mlp), nn.GELU(), nn.Linear(mlp, D))

    def f(self, z, m):
        t = self.ln(z.permute(0, 2, 3, 1))  # B, N, N, D
        B, N = t.shape[:2]
        split = lambda y: y.view(B, N, N, self.heads, self.dh).permute(0, 3, 1, 2, 4)  # B, H, N, N, dh
        q, k1, k2, v1, v2 = (split(lin_(t)) for lin_ in (self.q, self.k1, self.k2, self.v1, self.v2))
        logits = (torch.einsum("bhijd,bhikd->bhijk", q, k1) + torch.einsum("bhijd,bhkjd->bhijk", q, k2)) / self.dh ** 0.5
        a = logits.masked_fill(m[:, None, None, None, :] == 0, -1e9).softmax(-1)
        rows = max(1, 2 ** 24 // (B * self.heads * N * N * self.dh))  # query rows per block: <= ~16M entries
        o = torch.cat([torch.einsum("bhijk,bhikd,bhkjd->bhijd", a[:, :, i:i + rows], v1[:, :, i:i + rows], v2)
                       for i in range(0, N, rows)], 2)
        o = o.permute(0, 2, 3, 1, 4).reshape(B, N, N, -1) * self.gate(t).sigmoid()
        y = z.permute(0, 2, 3, 1) + self.out(o)
        y = y + self.mlp(self.ln2(y))
        return y.permute(0, 3, 1, 2)


class MemorySim(nn.Module):
    def __init__(self, width=70):
        super().__init__()
        self.net = Memory(width)

    def start(self, z0, m):
        node = z0.new_zeros((z0.shape[0], z0.shape[-1], self.net.hidden))
        return node, self.net.static(self.net.pair_norm(z0.movedim(1, -1)))

    def step(self, z, m, mem):
        node, initial = mem
        z, node = self.net.step(z, node, initial)
        return z, (node, initial)


def build(name, seed=0):
    torch.manual_seed(seed)
    return {"step": lambda: StepSim(), "replica": lambda: Replica(seed=seed), "triangle": lambda: Triangle(),
            "memory": lambda: MemorySim()}[name]()


def run(model, z0, m, loops=LOOPS, forced=None, mem=None):
    """States after each of `loops` steps [B, L, D, N, N]. forced [B, L, ...]: feed the teacher's state z_t at
    step t >= 1 (teacher forcing) while any memory carries on; mem: continue from a given memory."""
    mem = model.start(z0, m) if mem is None else mem
    z, out = z0, []
    for t in range(loops):
        if t and forced is not None:
            z = forced[:, t - 1]
        z, mem = model.step(z, m, mem)
        out.append(z)
    return torch.stack(out, 1), mem


# ------------------------------------------------------------------------------------------- data
class Graphs:
    """Splits of fixed size (train, val, test: 16 nodes; size: the official 64-node test split; eval_32, eval_128 from
    graphs-sizes.npz) and training pools {size: inputs}: train16 (graphs.npz train, optionally its first `count`
    graphs) and train_8_16, train_8_32 (graphs-sizes.npz). Training batches draw one size uniformly, then graphs."""

    def __init__(self, head, blk, device="cpu", pool="train16", count=None):
        raw = np.load(DATA / "graphs.npz")
        self.device = torch.device(device)
        self.x = {s: {k: torch.from_numpy(raw[f"{s}/{k}"]) for k in KEYS} for s in ("train", "val", "test", "size")}
        self.gold = {s: torch.from_numpy(raw[f"{s}/gold"]).long() for s in ("val", "test", "size")}
        self.check = {s: (torch.from_numpy(raw[f"check/{s}/z"]), torch.from_numpy(raw[f"check/{s}/pi"]))
                      for s in ("val", "size")}
        sizes = np.load(DATA / "graphs-sizes.npz") if (DATA / "graphs-sizes.npz").exists() else None
        if sizes is not None:
            for name, n in (("eval_32", 32), ("eval_128", 128)):
                self.x[name] = {k: torch.from_numpy(sizes[f"{name}/n{n}/{k}"]) for k in KEYS}
                self.gold[name] = torch.from_numpy(sizes[f"{name}/n{n}/gold"]).long()
        if pool == "train16":
            self.pool = {16: {k: v[:count] for k, v in self.x["train"].items()}}
        else:
            ns = sorted({int(key.split("/")[1][1:]) for key in sizes.files if key.startswith(pool + "/")})
            self.pool = {n: {k: torch.from_numpy(sizes[f"{pool}/n{n}/{k}"]) for k in KEYS} for n in ns}
            if count:  # keep the total, spread evenly over sizes
                self.pool = {n: {k: v[: -(-count // len(ns))] for k, v in d.items()} for n, d in self.pool.items()}
        self.head = {k: v.to(self.device) for k, v in head.items()}
        self.blk = {k: v.to(self.device) for k, v in blk.items()}

    def batch(self, split, idx):
        return {k: v[idx].to(self.device) for k, v in self.x[split].items()}

    def sample(self, rng, batch):
        """One size uniformly, then graphs of it; the batch shrinks with size so that batch x N^3 (the witness
        step's work and memory) stays at its 16-node level: 16 graphs of 16 nodes, 5 of 24, 2 of 32."""
        sizes = sorted(self.pool)
        n = sizes[int(rng.integers(len(sizes)))]
        d = self.pool[n]
        batch = max(1, min(batch, round(batch * (16 / n) ** 3)))
        idx = torch.from_numpy(rng.choice(len(d["m"]), min(batch, len(d["m"])), replace=False))
        return {k: v[idx].to(self.device) for k, v in d.items()}

    def __len__(self):
        return sum(len(d["m"]) for d in self.pool.values())


def variances(Z):
    """Per-loop variance of the teacher's states over graphs, pairs and channels, loops 1..L: [L]."""
    return Z[:, 1:].var(dim=(0, 3, 4), unbiased=False).mean(-1).clamp_min(1e-6)


def size_variance(data, split, count=32):
    """The teacher's per-loop state variance on a split's own graphs (scores at each size use their own scale)."""
    n = min(count, len(data.x[split]["m"]))
    b = 8 if data.x[split]["m"].shape[1] <= 32 else 2
    s1 = s2 = cnt = 0  # running per-loop, per-channel sums: the stacked states at 128 nodes run to gigabytes
    for i in range(0, n, b):
        Z = teacher_run(data.head, data.blk, data.batch(split, torch.arange(i, min(i + b, n))))[0][:, 1:].cpu().double()
        s1 = s1 + Z.sum(dim=(0, 3, 4))
        s2 = s2 + (Z * Z).sum(dim=(0, 3, 4))
        cnt += Z.shape[0] * Z.shape[3] * Z.shape[4]
        del Z
    return (s2 / cnt - (s1 / cnt) ** 2).mean(-1).float().clamp_min(1e-6)


def objective(model, head, Z, dec, m, var):
    roll, _ = run(model, Z[:, 0], m)
    one, _ = run(model, Z[:, 0], m, forced=Z[:, 1:])
    err = lambda p: (((p - Z[:, 1:]) ** 2).mean(dim=(0, 2, 3, 4)) / var).mean()
    lg = pointer_logits(head, roll.flatten(0, 1), m.repeat_interleave(LOOPS, 0))
    ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), dec.flatten())
    return err(roll) + err(one) + 0.1 * ce


def intervention_loss(model, data, x, states, at, rng):
    """Recover the teacher's continuation from an edited training trajectory."""
    initial = edit(states[:, at], rng, "shift")
    truth, decisions = teacher_run(data.head, data.blk, x, loops=LOOPS - at, start=initial)
    _, memory = run(model, states[:, 0], x["m"], loops=at, forced=states[:, 1:])
    predicted, _ = run(model, initial, x["m"], loops=LOOPS - at, mem=memory)
    deviation = (predicted - truth[:, 1:]).square().mean(dim=(0, 2, 3, 4))
    scale = truth[:, 1:].var(dim=(0, 3, 4), unbiased=False).mean(-1).clamp_min(1e-6)
    mask = x["m"].repeat_interleave(LOOPS - at, 0)
    logits = pointer_logits(data.head, predicted.flatten(0, 1), mask)
    return (deviation / scale).mean() + 0.1 * F.cross_entropy(logits.flatten(0, 1), decisions.flatten())


def train(name, data, var, steps, lr, batch, seed, log=None, causal_weight=0.0, causal_loop1_ratio=1):
    model = build(name, seed).to(data.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    rng = np.random.default_rng(seed)
    edit_rng = np.random.default_rng(seed + 710300)
    started = perf_counter()
    sampled = {}
    for s in range(steps):
        x = data.sample(rng, batch)
        size = x["m"].shape[1]
        sampled[size] = sampled.get(size, 0) + len(x["m"])
        Z, dec = teacher_run(data.head, data.blk, x)
        loss = objective(model, data.head, Z, dec, x["m"], var)
        if causal_weight > 0:
            at = EDIT_AT[int(s % (causal_loop1_ratio + 1) == causal_loop1_ratio)]
            loss = loss + causal_weight * intervention_loss(model, data, x, Z, at, edit_rng)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if log and (s + 1) % max(1, steps // 10) == 0:
            print(f"  {name} lr={lr:g} step {s + 1} loss {loss.item():.4f} {perf_counter() - started:.0f}s", file=log,
                  flush=True)
    return model, {
        "training_graph_draws_by_size": sampled,
        "natural_teacher_graph_calls": sum(sampled.values()),
        "edited_teacher_graph_calls": sum(sampled.values()) if causal_weight > 0 else 0,
    }


# ------------------------------------------------------------------------------------------- scoring
@torch.no_grad()
def evaluate(model, data, split, var, count=None, batch=32, interventions=0):
    """Rollout and one-step errors per loop, and read-out agreement, on `count` graphs of a split. With
    interventions, the first that many graphs are also edited after each loop in EDIT_AT (shift and swap)."""
    head, blk = data.head, data.blk
    total = len(data.x[split]["m"]) if count is None else count
    sums = {"roll": torch.zeros(LOOPS), "one": torch.zeros(LOOPS), "agree": torch.zeros(LOOPS),
            "local": torch.zeros(LOOPS), "teacher_gold": torch.zeros(LOOPS)}
    exact = gold = nodes = graphs = 0
    var = var.cpu()
    fields = ("err", "graphs", "agree", "nodes", "changed", "changed_right", "recomputed", "recomputed_right")
    edits = {f"{kind}@{at}": dict.fromkeys(fields, 0) for at in EDIT_AT for kind in ("shift", "swap")}
    rng = np.random.default_rng(7)
    for begin in range(0, total, batch):
        idx = torch.arange(begin, min(begin + batch, total))
        x = data.batch(split, idx)
        m, real, k = x["m"], x["m"] > 0, len(idx)
        Z, dec = teacher_run(head, blk, x)
        if model is None:  # persistence
            roll = one = Z[:, :1].expand(-1, LOOPS, -1, -1, -1)
        else:
            roll, _ = run(model, Z[:, 0], m)
            one, _ = run(model, Z[:, 0], m, forced=Z[:, 1:])
        sums["roll"] += (((roll - Z[:, 1:]) ** 2).mean(dim=(0, 2, 3, 4)) * k).cpu()
        sums["one"] += (((one - Z[:, 1:]) ** 2).mean(dim=(0, 2, 3, 4)) * k).cpu()
        mm = m.repeat_interleave(LOOPS, 0)
        got = pointer_logits(head, roll.flatten(0, 1), mm).argmax(-1).view_as(dec)
        local = pointer_logits(head, one.flatten(0, 1), mm).argmax(-1).view_as(dec)  # one step from the teacher's state
        sums["agree"] += ((got == dec) & real[:, None]).sum(dim=(0, 2)).float().cpu()
        sums["local"] += ((local == dec) & real[:, None]).sum(dim=(0, 2)).float().cpu()
        g = data.gold[split][idx].to(dec.device)
        sums["teacher_gold"] += ((dec == g[:, None]) & real[:, None]).sum(dim=(0, 2)).float().cpu()
        nodes += int(real.sum())
        graphs += k
        exact += int(((got[:, -1] == dec[:, -1]) | ~real).all(-1).sum())
        gold += int(((got[:, -1] == g) & real).sum())
        if begin >= interventions:
            continue
        for key, e in edits.items():
            kind, at = key.split("@")[0], int(key.split("@")[1])
            start = edit(Z[:, at], rng, kind)
            Zt, dect = teacher_run(head, blk, x, loops=LOOPS - at, start=start)
            if model is None:
                cont = start[:, None].expand(-1, LOOPS - at, -1, -1, -1)
            else:
                _, mem = run(model, Z[:, 0], m, loops=at, forced=Z[:, 1:])
                cont, _ = run(model, start, m, loops=LOOPS - at, mem=mem)
            e["err"] += float((((cont - Zt[:, 1:]) ** 2).mean(dim=(0, 2, 3, 4)).cpu() / var[at:]).mean()) * k
            g, want = pointer_logits(head, cont[:, -1], m).argmax(-1), dect[:, -1]
            copied = pointer_logits(head, start, m).argmax(-1)  # what carrying the edited state forward reads
            changed = (want != dec[:, -1]) & real
            recomputed = changed & (want != copied)
            e["graphs"] += k
            e["agree"] += int(((g == want) & real).sum())
            e["nodes"] += int(real.sum())
            e["changed"] += int(changed.sum())
            e["changed_right"] += int(((g == want) & changed).sum())
            e["recomputed"] += int(recomputed.sum())
            e["recomputed_right"] += int(((g == want) & recomputed).sum())
    out = {"graphs": graphs,
           "rollout": [round(float(v), 4) for v in sums["roll"] / graphs / var],
           "one_step": [round(float(v), 4) for v in sums["one"] / graphs / var],
           "agreement": [round(float(v), 4) for v in sums["agree"] / nodes],
           "local_agreement": [round(float(v), 4) for v in sums["local"] / nodes],
           "teacher_gold": [round(float(v), 4) for v in sums["teacher_gold"] / nodes],
           "graph_exact": exact / graphs, "gold": gold / nodes}
    out["rollout_mean"], out["one_step_mean"] = float(np.mean(out["rollout"])), float(np.mean(out["one_step"]))
    if interventions:
        out["interventions"] = {
            key: {"continuation_error": e["err"] / e["graphs"], "agreement": e["agree"] / e["nodes"],
                  "changed": e["changed"], "changed_right": e["changed_right"] / max(1, e["changed"]),
                  "recomputed": e["recomputed"], "recomputed_right": e["recomputed_right"] / max(1, e["recomputed"])}
            for key, e in edits.items()}
    return out


# ------------------------------------------------------------------------------------------- commands
def verify(args):
    """The torch teacher against upstream JAX on the check graphs."""
    head, blk = load_teacher()
    data = Graphs(head, blk)
    report = {}
    for split, (z, pi) in data.check.items():
        x = data.batch(split, torch.arange(len(z)))
        Z, dec = teacher_run(head, blk, x)
        scale = z.abs().max()
        report[split] = {"graphs": len(z), "nodes": int(z.shape[-1]),
                         "max_abs_error": [float((Z[:, t] - z[:, t]).abs().max() / scale) for t in range(LOOPS + 1)],
                         "decisions_equal": float((dec == pi).float().mean()),
                         "gold": float((dec[:, -1] == data.gold[split][: len(z)]).float().mean())}
    print(json.dumps(report, indent=1))
    (DATA / "verify.json").write_text(json.dumps(report, indent=1))
    params = {name: sum(p.numel() for p in build(name).parameters()) for name in CANDIDATES}
    print("parameters", params, "teacher block", sum(v.numel() for v in blk.values()))


def main_run(args):
    torch.set_num_threads(args.threads)
    head, blk = load_teacher()
    data = Graphs(head, blk, args.device, args.pool, args.train_count)
    x = data.batch("train", torch.arange(256))
    var = variances(teacher_run(data.head, data.blk, x)[0])  # always the 16-node train graphs: same across conditions
    out = args.out
    report = json.loads(out.read_text()) if out.exists() else {}
    report["settings"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"}
    report["variance"] = [round(float(v), 4) for v in var]
    log = open(DATA / "simulator.log", "a")
    save = lambda: out.write_text(json.dumps(report, indent=1))

    controls = report.setdefault("controls", {})
    for name, model in (("teacher", Replica(weights=blk).to(data.device)), ("persistence", None)) if args.controls else ():
        if name not in controls:
            controls[name] = {s: evaluate(model, data, s, var, count=c, interventions=args.interventions if s == "test" else 0,
                                          batch=2 if s == "size" else 32)
                              for s, c in (("test", args.test_count), ("size", None))}
            save()
            print(name, json.dumps({s: (r["rollout_mean"], r["agreement"][-1]) for s, r in controls[name].items()}),
                  file=log, flush=True)

    sweep = report.setdefault("sweep", {})
    for name in args.candidates if args.lr is None else ():
        for lr in args.lrs:
            key = f"{name}@{lr:g}"
            if key in sweep:
                continue
            t0 = perf_counter()
            model, evidence = train(name, data, var, args.sweep_steps, lr, args.batch, 0, log, args.causal_weight,
                                    args.causal_loop1_ratio)
            r = evaluate(model, data, "val", var, count=args.val_count)
            sweep[key] = {"rollout_mean": r["rollout_mean"], "agreement": r["agreement"][-1],
                          "seconds": perf_counter() - t0, **evidence}
            save()
            print("sweep", key, json.dumps(sweep[key]), file=log, flush=True)

    final = report.setdefault("final", {})
    for name in args.candidates:
        lr = args.lr if args.lr is not None else min(args.lrs, key=lambda v: sweep[f"{name}@{v:g}"]["rollout_mean"])
        for seed in args.seeds:
            key = f"{name}/seed{seed}"
            if key in final:
                continue
            t0 = perf_counter()
            model, evidence = train(name, data, var, args.steps, lr, args.batch, seed, log, args.causal_weight,
                                    args.causal_loop1_ratio)
            final[key] = {"lr": lr, "parameters": sum(p.numel() for p in model.parameters()),
                          "seconds": perf_counter() - t0,
                          **evidence,
                          "val": evaluate(model, data, "val", var, count=args.val_count),
                          "test": evaluate(model, data, "test", var, count=args.test_count,
                                           interventions=args.interventions),
                          "size": evaluate(model, data, "size", var, batch=2)}
            for split, b in (("eval_32", 8), ("eval_128", 1)):
                if split in data.x:
                    final[key][split] = evaluate(model, data, split, size_variance(data, split), batch=b)
            torch.save(model.state_dict(), DATA / f"{name}-seed{seed}{args.tag}.pt")
            save()
            t = final[key]["test"]
            print("final", key, json.dumps({"rollout": round(t["rollout_mean"], 4), "agree8": t["agreement"][-1],
                                            "exact": t["graph_exact"], "size_agree8": final[key]["size"]["agreement"][-1]}),
                  file=log, flush=True)


def main_sizes(args):
    """Score saved models (and the two controls) on 16, 32, 64 and 128 nodes."""
    torch.set_num_threads(args.threads)
    head, blk = load_teacher()
    data = Graphs(head, blk, args.device)
    out = args.out
    report = json.loads(out.read_text()) if out.exists() else {}
    splits = (("test", args.test_count, 32), ("eval_32", None, 8), ("size", None, 2), ("eval_128", None, 1))
    scales = {split: size_variance(data, split) for split, _, _ in splits}
    models = {"teacher": lambda: Replica(weights=blk), "persistence": lambda: None}
    for path in sorted(DATA.glob("*-seed*.pt")):
        name = path.stem.split("-seed")[0]
        models[path.stem] = (lambda path=path, name=name: build(name).requires_grad_(False)) if name in CANDIDATES else None
    for key, make in models.items():
        if key in report or make is None:
            continue
        model = make()
        if model is not None:
            if key not in ("teacher",):
                model.load_state_dict(torch.load(DATA / f"{key}.pt", map_location="cpu"))
            model = model.to(data.device).eval()
        report[key] = {split: evaluate(model, data, split, scales[split], count=count, batch=b) for split, count, b in splits}
        out.write_text(json.dumps(report, indent=1))
        print(key, json.dumps({s: (r["agreement"][-1], r["graph_exact"]) for s, r in report[key].items()}), flush=True)


@torch.no_grad()
def main_bench(args):
    """Benchmark the teacher's and recipients' warmed forward paths on resident inputs."""
    torch.set_num_threads(args.threads)
    head, blk = load_teacher()
    data = Graphs(head, blk, args.device)
    models = {"teacher": Replica(weights=blk)}
    for path in sorted(DATA.glob("*-seed*.pt")):
        name = path.stem.split("-seed")[0]
        if name in CANDIDATES and "smoke" not in path.stem:
            model = build(name)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            models[path.stem] = model
    report = {}

    def sync():
        if data.device.type == "cuda":
            torch.cuda.synchronize(data.device)
        elif data.device.type == "mps":
            torch.mps.synchronize()

    for name, model in models.items():
        model = model.to(data.device).eval()
        result = {}
        for split, batch in (("test", 8), ("size", 2)):
            x = data.batch(split, torch.arange(batch))
            timings = []
            for step in range(args.repeats + 2):
                sync()
                started = perf_counter()
                states, _ = run(model, embed(data.head, x), x["m"])
                pointer_logits(data.head, states[:, -1], x["m"]).argmax(-1)
                sync()
                if step >= 2:
                    timings.append(perf_counter() - started)
            result[split] = {"nodes": int(x["m"].shape[1]), "batch": batch,
                             "median_batch_seconds": float(np.median(timings)),
                             "batch_seconds": timings}
        report[name] = result
        args.out.write_text(json.dumps(report, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    v = sub.add_parser("verify")
    v.set_defaults(func=verify)
    r = sub.add_parser("run")
    r.add_argument("--candidates", nargs="+", default=list(CANDIDATES))
    r.add_argument("--lrs", nargs="+", type=float, default=[3e-4, 1e-3, 3e-3])
    r.add_argument("--sweep-steps", type=int, default=600)
    r.add_argument("--steps", type=int, default=4000)
    r.add_argument("--causal-weight", type=float, default=0.0,
                   help="add a continuation loss on shifts of training states, leaving swaps held out")
    r.add_argument("--causal-loop1-ratio", type=int, choices=range(1, 9), default=1,
                   help="number of shift-training updates at loop 1 per update at loop 2")
    r.add_argument("--batch", type=int, default=16)
    r.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    r.add_argument("--val-count", type=int, default=256)
    r.add_argument("--test-count", type=int, default=1024)
    r.add_argument("--interventions", type=int, default=256)
    r.add_argument("--threads", type=int, default=4)
    r.add_argument("--controls", action="store_true", help="score the teacher replica and persistence")
    r.add_argument("--pool", default="train16", choices=("train16", "train_8_16", "train_8_32"))
    r.add_argument("--train-count", type=int, default=None, help="use only this many training graphs")
    r.add_argument("--lr", type=float, default=None, help="fixed learning rate: skip the sweep")
    r.add_argument("--tag", default="", help="suffix for saved models, e.g. -n160")
    r.add_argument("--device", default="cpu")
    r.add_argument("--out", type=Path, default=DATA / "gate1.json")
    r.set_defaults(func=main_run)
    z = sub.add_parser("sizes")
    z.add_argument("--test-count", type=int, default=256)
    z.add_argument("--threads", type=int, default=2)
    z.add_argument("--device", default="cpu")
    z.add_argument("--out", type=Path, default=DATA / "gate1-sizes.json")
    z.set_defaults(func=main_sizes)
    b = sub.add_parser("bench")
    b.add_argument("--device", default="cpu")
    b.add_argument("--threads", type=int, default=2)
    b.add_argument("--repeats", type=int, default=8)
    b.add_argument("--out", type=Path, default=DATA / "gate1-inference.json")
    b.set_defaults(func=main_bench)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

"""Primitive-level versus whole-program observation (three arms).

A length-agnostic executor E(code, sequence) -> sequence is a small transformer
over positions. A computation is a list of step codes applied one after another
(soft states between steps keep it differentiable). Codes are free vectors: one
per training program step, learned jointly with E (an auto-decoder), and found
at test time by gradient descent on K examples with E frozen.

Arms, at the same number of training updates and executions observed:
  a  whole   ordered pairs of primitives, supervised on the final output only
  b  traced  the same pairs, also supervised on the state after the first step
  c  prims   single primitives only, supervised on their output (their trace)

Test: held-out primitive pairs that no arm saw composed (arm c saw no pairs at
all). For each test program, two codes are fitted on K examples of length 5,
then the program is run on new inputs of length 5, 8 and 12. Baseline: the
same executor with random weights, codes and weights fitted on the K examples.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .toyworld import REGISTRY, V

PRIMS = ["add1", "add3", "double", "square", "add2", "triple", "neg", "min3", "isbig",
         "reverse", "rotate", "rotright", "cummax", "cummin", "sort", "maxall", "minall",
         "countless", "firstall", "shiftin0", "keepup", "diff"]
D = int(os.environ.get("CJEPA_PRIM_D", 64))  # executor width; 64 in the CPU runs
MAXPOS = 32


def run(prims, x):
    for p in prims:
        x = REGISTRY[p](x)
    return x


def pos_feats(L):
    i = torch.arange(L).float()
    f = torch.arange(8).float()
    a = i.unsqueeze(1) / (2 ** f) * math.pi / 4
    b = (L - 1 - i).unsqueeze(1) / (2 ** f) * math.pi / 4
    return torch.cat([a.sin(), a.cos(), b.sin(), b.cos()], 1)  # (L, 32)


class Executor(nn.Module):
    def __init__(self, layers=3):
        super().__init__()
        self.tok = nn.Linear(V, D)
        self.pos = nn.Linear(32, D)
        self.code = nn.Linear(D, D)
        enc = nn.TransformerEncoderLayer(D, 4, 4 * D, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.out = nn.Linear(D, V)

    def forward(self, code, state):
        """code: (B, D); state: (B, L, V) probabilities. Returns logits (B, L, V)."""
        L = state.shape[1]
        h = self.tok(state) + self.pos(pos_feats(L)) + self.code(code).unsqueeze(1)
        return self.out(self.tf(h))

    def run(self, codes, x):
        """codes: (B, T, D); x: (B, L) ints. Returns list of logits per step."""
        s = F.one_hot(x, V).float()
        outs = []
        for t in range(codes.shape[1]):
            lg = self(codes[:, t], s)
            outs.append(lg)
            s = lg.softmax(-1)
        return outs


def make_split(seed, n_test_pairs=40):
    rng = random.Random(seed)
    pairs = list(itertools.combinations(PRIMS, 2))
    test_pairs = rng.sample(pairs, n_test_pairs)
    test = [p for pr in test_pairs for p in (pr, pr[::-1])]
    X = torch.randint(0, V, (4000, 5), generator=torch.Generator().manual_seed(0))
    fp = lambda prog: run(prog, X).numpy().tobytes()
    test_fp = {fp(p) for p in test}
    single_fp = {fp((p,)) for p in PRIMS}
    train = [p for p in itertools.permutations(PRIMS, 2)
             if frozenset(p) not in {frozenset(t) for t in test_pairs} and fp(p) not in test_fp]
    # drop test programs that are just a single primitive (nothing to compose)
    test = [p for p in test if fp(p) not in single_fp and not (run(p, X) == run(p, X)[0]).all()]
    return train, test


def sample_x(B, g, lengths=(4, 5, 6)):
    L = lengths[torch.randint(0, len(lengths), (1,), generator=g).item()]
    return torch.randint(0, V, (B, L), generator=g)


def train_arm(arm, train, steps, bs, seed, log, time_only=False):
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    E = Executor()
    if arm == "prims":
        units = [(p,) for p in PRIMS]
    else:
        units = train
    T = len(units[0])
    codes = nn.Parameter(torch.randn(len(units), T, D) * 0.1)
    opt = torch.optim.AdamW([{"params": E.parameters()}, {"params": [codes], "weight_decay": 0.0}], lr=1e-3, weight_decay=0.01)
    t0 = time.time()
    for step in range(steps):
        if time_only and step == 10:
            t0 = time.time()
        idx = torch.randint(0, len(units), (bs,), generator=g)
        x = sample_x(bs, g)
        outs = E.run(codes[idx], x)
        ys = []
        s = x
        for t in range(T):
            nxt = torch.empty_like(s)
            for u in idx.unique().tolist():
                rows = idx == u
                nxt[rows] = REGISTRY[units[u][t]](s[rows])
            s = nxt
            ys.append(s)
        loss = F.cross_entropy(outs[-1].reshape(-1, V), ys[-1].reshape(-1))
        if arm == "traced":
            loss = loss + F.cross_entropy(outs[0].reshape(-1, V), ys[0].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 1000 == 0 or step == steps - 1:
            log(f"[{arm}] step {step} loss {loss.item():.4f} ({time.time()-t0:.0f}s)")
    if time_only:
        return (time.time() - t0) / max(steps - 10, 1)
    return E, codes.detach()


def fit_codes(E, code_bank, test, K, g, iters=150, restarts=4, fit_weights=False):
    """Fit two step codes per test program on K examples (length 5)."""
    P = len(test)
    cx = torch.randint(0, V, (P, K, 5), generator=g)
    cy = torch.stack([run(p, cx[i]) for i, p in enumerate(test)])
    # initialise from random codes in the learned bank
    flat = code_bank.reshape(-1, D)
    init = flat[torch.randint(0, flat.shape[0], (P * restarts * 2,), generator=g)].view(P * restarts, 2, D)
    codes = nn.Parameter(init.clone())
    params = [codes] + (list(E.parameters()) if fit_weights else [])
    opt = torch.optim.Adam(params, lr=5e-2 if not fit_weights else 3e-3)
    xr = cx.repeat_interleave(restarts, 0).reshape(-1, 5)
    yr = cy.repeat_interleave(restarts, 0).reshape(-1, 5)
    cr = lambda: codes.repeat_interleave(K, 0)
    for _ in range(iters):
        lg = E.run(cr(), xr)[-1]
        loss = F.cross_entropy(lg.reshape(-1, V), yr.reshape(-1), reduction="none").view(P * restarts, -1).mean(1)
        opt.zero_grad(); loss.sum().backward(); opt.step()
    with torch.no_grad():
        lg = E.run(cr(), xr)[-1]
        loss = F.cross_entropy(lg.reshape(-1, V), yr.reshape(-1), reduction="none").view(P, restarts, -1).mean(2)
        best = loss.argmin(1)
        chosen = codes.detach().view(P, restarts, 2, D)[torch.arange(P), best]
    return chosen


@torch.no_grad()
def evaluate(E, codes, test, g, lengths=(5, 8, 12), Q=64):
    res = {}
    for L in lengths:
        x = torch.randint(0, V, (len(test), Q, L), generator=g)
        y = torch.stack([run(p, x[i]) for i, p in enumerate(test)])
        pred = E.run(codes.repeat_interleave(Q, 0), x.reshape(-1, L))[-1].argmax(-1).view_as(y)
        res[L] = dict(token_acc=(pred == y).float().mean().item(), exact=(pred == y).all(-1).float().mean().item())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["whole", "traced", "prims", "scratch"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--time-only", action="store_true", help="train --steps steps, write seconds per step, exit")
    ap.add_argument("--lengths", default="5,8,12", help="test lengths; training uses 4 to 6")
    a = ap.parse_args()
    lengths = tuple(int(v) for v in a.lengths.split(","))
    torch.set_num_threads(a.threads)
    torch.set_flush_denormal(True)
    log = lambda s: print(s, flush=True)
    train, test = make_split(0)
    res = dict(arm=a.arm, seed=a.seed, width=D, steps=a.steps, n_train_programs=len(train), n_test_programs=len(test),
               test_programs=[">".join(p) for p in test], results={})
    if a.time_only:
        sps = train_arm("whole" if a.arm == "scratch" else a.arm, train, a.steps, a.bs, a.seed, log, time_only=True)
        json.dump(dict(arm=a.arm, sec_per_step=sps, width=D), open(a.out, "w"))
        return
    t0 = time.time()
    if a.arm == "scratch":
        E, bank = Executor(), torch.randn(16, 2, D) * 0.1
    else:
        E, bank = train_arm(a.arm, train, a.steps, a.bs, a.seed, log)
    E.requires_grad_(a.arm == "scratch")
    # sanity: how well does the trained executor fit training units with their own codes
    for K in (1, 4, 16, 32):
        g = torch.Generator().manual_seed(100 + K)
        codes = fit_codes(E, bank, test, K, g, fit_weights=(a.arm == "scratch"),
                          iters=300 if a.arm == "scratch" else 150)
        res["results"][K] = evaluate(E, codes, test, g, lengths)
        log(f"[{a.arm}] K={K} {res['results'][K]}")
        if a.arm == "scratch":
            E = Executor()  # fresh weights per K
            E.requires_grad_(True)
    if a.arm != "scratch":
        g = torch.Generator().manual_seed(999)
        seen = [train[i] for i in torch.randperm(len(train), generator=g)[:40].tolist()]
        codes = fit_codes(E, bank, seen, 16, g)
        res["training_pairs_K16"] = evaluate(E, codes, seen, g, lengths)
        log(f"[{a.arm}] training pairs K=16 {res['training_pairs_K16']}")
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

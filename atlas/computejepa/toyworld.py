"""A toy world of composed programs and the small networks that implement them.

Inputs are sequences of length L over values 0..V-1. Primitives are
sequence-to-sequence functions; a program applies two different primitives in
order. Every program is implemented by several independently trained MLPs
(one per seed). The networks are trained on every possible input, so each one
computes its program exactly, but their hidden units are arranged differently.
"""
from __future__ import annotations

import itertools
import os
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

L, V = 5, 7
# CPU by default; the rented-GPU runner sets CJEPA_DEVICE=cuda
DEVICE = torch.device(os.environ.get("CJEPA_DEVICE", "cpu"))


def _sort(x):
    return x.sort(-1).values


PRIMITIVES = {
    # elementwise maps (mod V)
    "add1": lambda x: (x + 1) % V,
    "add3": lambda x: (x + 3) % V,
    "double": lambda x: (2 * x) % V,
    "square": lambda x: (x * x) % V,
    # sequence operations
    "reverse": lambda x: x.flip(-1),
    "rotate": lambda x: x.roll(-1, -1),
    "cummax": lambda x: x.cummax(-1).values,
    "sort": _sort,
}
KIND = {"add1": "map", "add3": "map", "double": "map", "square": "map",
        "reverse": "seq", "rotate": "seq", "cummax": "seq", "sort": "seq"}


def _prev(x):
    return torch.cat([x[..., :1], x[..., :-1]], -1)


# Extra primitives for the larger corpus (corpus.py). The 45-program world above
# uses PRIMITIVES only.
EXTRA = {
    "add2": lambda x: (x + 2) % V,
    "triple": lambda x: (3 * x) % V,
    "neg": lambda x: (-x) % V,
    "min3": lambda x: x.clamp(max=3),
    "isbig": lambda x: (x >= 4).long(),
    "rotright": lambda x: x.roll(1, -1),
    "swappairs": lambda x: x[..., [1, 0, 3, 2, 4]],
    "cummin": lambda x: x.cummin(-1).values,
    "maxall": lambda x: x.max(-1, keepdim=True).values.expand_as(x),
    "minall": lambda x: x.min(-1, keepdim=True).values.expand_as(x),
    "countless": lambda x: (x.unsqueeze(-2) < x.unsqueeze(-1)).sum(-1),
    "firstall": lambda x: x[..., :1].expand_as(x),
    "shiftin0": lambda x: torch.cat([torch.zeros_like(x[..., :1]), x[..., :-1]], -1),
    "maskodd": lambda x: x * torch.tensor([1, 0, 1, 0, 1], device=x.device),
    "keepup": lambda x: torch.where(x > _prev(x), x, torch.zeros_like(x)),
    "diff": lambda x: torch.cat([x[..., :1], (x[..., 1:] - x[..., :-1]) % V], -1),
}
KIND.update({k: "map" for k in ("add2", "triple", "neg", "min3", "isbig")})
KIND.update({k: "seq" for k in EXTRA if k not in KIND})
REGISTRY = {**PRIMITIVES, **EXTRA}


def all_inputs():
    return torch.tensor(list(itertools.product(range(V), repeat=L))).to(DEVICE)


@dataclass(frozen=True)
class Program:
    prims: tuple

    @property
    def name(self):
        return ">".join(self.prims)

    def __call__(self, x):
        for p in self.prims:
            x = REGISTRY[p](x)
        return x


def all_programs():
    """Every ordered pair of different primitives, deduplicated so that two
    programs computing the same function are kept as one (the first by name);
    the dropped aliases are returned so splits can keep them together."""
    X = all_inputs()
    seen, progs, aliases = {}, [], {}
    for a, b in itertools.permutations(PRIMITIVES, 2):
        p = Program((a, b))
        fp = hash(p(X).numpy().tobytes())
        if fp in seen:
            aliases.setdefault(seen[fp].name, []).append(p.name)
            continue
        seen[fp] = p
        progs.append(p)
    return progs, aliases


# ---------------------------------------------------------------- networks
H = 96  # hidden units per layer


class MLPBank(torch.nn.Module):
    """N independent two-hidden-layer MLPs evaluated together."""

    def __init__(self, n, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        d_in, d_out = L * V, L * V

        def w(i, o):
            return torch.nn.Parameter(torch.randn(n, i, o, generator=g) / i**0.5)

        self.w1, self.b1 = w(d_in, H), torch.nn.Parameter(torch.zeros(n, 1, H))
        self.w2, self.b2 = w(H, H), torch.nn.Parameter(torch.zeros(n, 1, H))
        self.w3, self.b3 = w(H, d_out), torch.nn.Parameter(torch.zeros(n, 1, d_out))

    def forward(self, x, idx=None):
        """x: (n, B, L) int tokens, or (B, L) shared by all nets. Returns logits
        (n, B, L, V) and hidden activations (n, B, 2H)."""
        sl = slice(None) if idx is None else idx
        w1, w2, w3 = self.w1[sl], self.w2[sl], self.w3[sl]
        n = w1.shape[0]
        oh = F.one_hot(x, V).float().flatten(-2)
        if oh.dim() == 2:
            oh = oh.expand(n, -1, -1)
        h1 = torch.relu(oh @ w1 + self.b1[sl])
        h2 = torch.relu(h1 @ w2 + self.b2[sl])
        out = h2 @ w3 + self.b3[sl]
        return out.view(n, -1, L, V), torch.cat([h1, h2], -1)


def train_bank(programs, seeds, steps=3000, batch=1024, lr=3e-3, log=print):
    X = all_inputs()
    targets = torch.stack([p(X) for p in programs])  # (P, N_in, L)
    nets, prog_of = [], []
    for s in seeds:
        nets.append(s)
    n = len(programs) * len(seeds)
    prog_index = torch.arange(len(programs)).repeat(len(seeds))
    bank = MLPBank(n, seed=1000 + seeds[0]).to(DEVICE)
    prog_index = prog_index.to(DEVICE)
    opt = torch.optim.Adam(bank.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seeds[0])
    for step in range(steps):
        ix = torch.randint(0, X.shape[0], (n, batch), generator=g).to(DEVICE)
        x = X[ix]  # (n, B, L)
        y = targets[prog_index.unsqueeze(1), ix]  # (n, B, L)
        logits, _ = bank(x)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 500 == 0 or step == steps - 1:
            log(f"step {step} loss {loss.item():.4f} t={time.time():.0f}")
    with torch.no_grad():
        acc = []
        for i in range(n):
            lg, _ = bank(X, idx=slice(i, i + 1))
            acc.append((lg[0].argmax(-1) == targets[prog_index[i]]).all(-1).float().mean().item())
    return bank.cpu(), prog_index.cpu(), torch.tensor(acc)

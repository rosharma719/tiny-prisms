"""Toy Compute-JEPA qualification run, activation-only.

A network is observed only by running it: on K context inputs we record every
neuron's activation (both hidden layers and the output logits). Each neuron
becomes one token, described by its activations across the K inputs, so the
encoder is blind to how hidden units are ordered. The encoder pools the neuron
tokens into C computation-code tokens.

Methods, all with the same encoder size:
  jepa      a predictor maps (code, new input) to the latent that a slowly
            updated copy of the encoder gives when it watches the network run on
            that input (stop-gradient target, EMA), plus a variance floor
  recon     the code plus the new input predicts the network's output directly
            (a reconstruction / neural-process baseline; it sees output labels)
  contrast  two codes of the same network from different inputs are matched
            against other networks (InfoNCE)
After training, every encoder is frozen and a separate decoder of the same size
is trained, on training programs only and never on swapped codes, to read the
answer off the method's features. That decoder is what all tests use.

Tests on held-out compositions:
  accuracy from K = 1..32 observations of an unseen network
  swap: code from network B, query input x; how often the decoder outputs
        B's program(x) rather than A's (the network the query is "about" is
        irrelevant here, so this measures whether answers follow the code)
  half swap: code tokens mixed half from A, half from B
  null code: code from all-zero activations
"""
from __future__ import annotations

import argparse
import copy
import os
import json
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .splits import composition_split, toy_programs
from .toyworld import DEVICE, H, L, V, MLPBank, Program, all_inputs, PRIMITIVES

D, C = int(os.environ.get("CJEPA_D", 64)), 8  # width can be raised for the GPU runs
N_NEURONS = 2 * H + L * V


# ------------------------------------------------------------------ networks
class NetPool:
    def __init__(self, path):
        blob = torch.load(path)
        self.programs = [Program(tuple(p)) for p in blob["programs"]]
        self.banks = []
        for b in blob["banks"]:
            bank = MLPBank(b["state"]["w1"].shape[0])
            bank.load_state_dict(b["state"])
            bank.to(DEVICE)
            bank.requires_grad_(False)
            self.banks.append(bank)
        self.X = all_inputs()

    def run(self, seed, prog_ids, x):
        """x: (n, B, L). Returns activations (n, B, N_NEURONS) and logits."""
        bank = self.banks[seed]
        n = len(prog_ids)
        idx = torch.as_tensor(prog_ids)
        oh = F.one_hot(x, V).float().flatten(-2)
        h1 = torch.relu(oh @ bank.w1[idx] + bank.b1[idx])
        h2 = torch.relu(h1 @ bank.w2[idx] + bank.b2[idx])
        out = h2 @ bank.w3[idx] + bank.b3[idx]
        return torch.cat([h1, h2, out], -1), out.view(n, -1, L, V)


# ------------------------------------------------------------------ modules
class InputEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.e = nn.Embedding(L * V, D)

    def forward(self, x):  # (..., L) -> (..., D)
        return self.e(x + V * torch.arange(L, device=x.device)).sum(-2)


class NeuronEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = InputEmbed()
        self.layer = nn.Embedding(3, D)
        self.out_id = nn.Embedding(L * V, D)
        self.phi = nn.Sequential(nn.Linear(2 * D + 3, 2 * D), nn.GELU(), nn.Linear(2 * D, D))
        enc = nn.TransformerEncoderLayer(D, 4, 2 * D, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(enc, 2, enable_nested_tensor=False)
        self.q = nn.Parameter(torch.randn(C, D) * 0.1)
        self.pool = nn.MultiheadAttention(D, 4, batch_first=True)
        self.ln = nn.LayerNorm(D)
        lid = torch.cat([torch.zeros(H), torch.ones(H), 2 * torch.ones(L * V)]).long()
        self.register_buffer("lid", lid)

    def forward(self, x, acts):
        """x: (n, K, L); acts: (n, K, N). Returns code (n, C, D)."""
        n, K, N = acts.shape
        a = acts / (acts.abs().mean((1, 2), keepdim=True) + 1e-3)  # one scale per network
        ex = self.inp(x)  # (n, K, D)
        lay = self.layer(self.lid)  # (N, D)
        # each neuron: activation-weighted mean of the inputs it saw, plus moments
        prof = torch.einsum("nkj,nkd->njd", a, ex) / K
        mom = torch.stack([a.mean(1), a.std(1, unbiased=False), (a > 0).float().mean(1)], -1)
        tok = self.phi(torch.cat([prof, lay.expand(n, N, D), mom], -1))
        tok = tok + lay
        tok[:, 2 * H:] = tok[:, 2 * H:] + self.out_id.weight
        h = self.tf(tok)
        code, _ = self.pool(self.q.expand(n, C, D), h, h)
        return self.ln(code)


class Predictor(nn.Module):
    """(code, query input) -> vector of size D."""

    def __init__(self):
        super().__init__()
        self.inp = InputEmbed()
        enc = nn.TransformerEncoderLayer(D, 4, 2 * D, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(enc, 2, enable_nested_tensor=False)
        self.out = nn.Linear(D, D)

    def forward(self, code, xq):
        """code: (n, C, D); xq: (n, Q, L) -> (n, Q, D)."""
        n, Q, _ = xq.shape
        c = code.unsqueeze(1).expand(n, Q, C, D).reshape(n * Q, C, D)
        q = self.inp(xq).reshape(n * Q, 1, D)
        h = self.tf(torch.cat([q, c], 1))
        return self.out(h[:, 0]).view(n, Q, D)


class Decoder(nn.Module):
    """Independent read-out: (features, query input) -> output logits."""

    def __init__(self, d_feat):
        super().__init__()
        self.inp = InputEmbed()
        self.mlp = nn.Sequential(nn.Linear(d_feat + D, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, L * V))

    def forward(self, feat, xq):
        return self.mlp(torch.cat([feat, self.inp(xq)], -1)).view(*xq.shape[:-1], L, V)


# ------------------------------------------------------------------ sampling
def sample_K(g):
    return int(2 ** torch.randint(0, 6, (1,), generator=g).item())  # 1..32


def episode(pool, nets, K, Q, g):
    """nets: list of (seed, prog_id). Returns context x/acts, query x/acts/targets."""
    n = len(nets)
    xs = pool.X[torch.randint(0, pool.X.shape[0], (n, K + Q), generator=g)]
    acts, logits = [], []
    for s in {s for s, _ in nets}:
        sel = [i for i, (ss, _) in enumerate(nets) if ss == s]
        a, lg = pool.run(s, [nets[i][1] for i in sel], xs[sel])
        acts.append((sel, a)); logits.append((sel, lg))
    A = torch.zeros(n, K + Q, N_NEURONS, device=pool.X.device)
    for sel, a in acts:
        A[sel] = a
    y = torch.stack([pool.programs[p](xs[i]) for i, (_, p) in enumerate(nets)])
    return xs[:, :K], A[:, :K], xs[:, K:], A[:, K:], y[:, K:]


# ------------------------------------------------------------------ methods
class Method(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.enc = NeuronEncoder()
        if kind == "jepa":
            self.pred = Predictor()
            self.target = copy.deepcopy(self.enc).requires_grad_(False)
        elif kind == "recon":
            self.pred = Predictor()
            self.head = nn.Linear(D, L * V)
        elif kind == "contrast":
            self.proj = nn.Sequential(nn.Linear(C * D, 256), nn.GELU(), nn.Linear(256, 128))

    def features(self, code, xq):
        """What the independent decoder reads (n, Q, d)."""
        if self.kind in ("jepa", "recon"):
            return self.pred(code, xq)
        return code.flatten(1).unsqueeze(1).expand(-1, xq.shape[1], -1)

    def d_feat(self):
        return D if self.kind in ("jepa", "recon") else C * D

    def loss(self, cx, ca, qx, qa, qy):
        code = self.enc(cx, ca)
        if self.kind == "jepa":
            pred = self.pred(code, qx)
            with torch.no_grad():
                n, Q, _ = qx.shape
                tgt = self.target(qx.reshape(n * Q, 1, L), qa.reshape(n * Q, 1, -1)).mean(1).view(n, Q, D)
                tgt = F.layer_norm(tgt, (D,))
            pooled = code.mean(1)
            var = F.relu(1 - pooled.std(0)).mean()
            return F.smooth_l1_loss(pred, tgt) + 0.1 * var
        if self.kind == "recon":
            lg = self.head(self.pred(code, qx)).view(*qx.shape[:-1], L, V)
            return F.cross_entropy(lg.reshape(-1, V), qy.reshape(-1))
        # contrast: second view from the query inputs (same network)
        n, Q, _ = qx.shape
        code2 = self.enc(qx, qa)
        z1, z2 = F.normalize(self.proj(code.flatten(1)), dim=-1), F.normalize(self.proj(code2.flatten(1)), dim=-1)
        logits = z1 @ z2.T / 0.1
        lab = torch.arange(n, device=logits.device)
        return 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab))

    @torch.no_grad()
    def ema(self, m=0.996):
        if self.kind == "jepa":
            for pt, po in zip(self.target.parameters(), self.enc.parameters()):
                pt.mul_(m).add_(po.detach(), alpha=1 - m)


def train_method(kind, pool, train_nets, steps, bs, Q, log, seed=0):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    m = Method(kind).to(DEVICE)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-4, weight_decay=0.01)
    t0 = time.time()
    for step in range(steps):
        nets = [train_nets[i] for i in torch.randint(0, len(train_nets), (bs,), generator=g)]
        K = sample_K(g)
        Qn = Q if kind != "contrast" else max(K, 4)
        loss = m.loss(*episode(pool, nets, K, Qn, g))
        opt.zero_grad(); loss.backward(); opt.step(); m.ema()
        if step % 250 == 0 or step == steps - 1:
            log(f"[{kind}] step {step} loss {loss.item():.4f} ({time.time()-t0:.0f}s)")
    return m


def train_decoder(m, pool, train_nets, steps, bs, Q, log, seed=1):
    g = torch.Generator().manual_seed(seed)
    m.requires_grad_(False).eval()
    dec = Decoder(m.d_feat()).to(DEVICE)
    opt = torch.optim.AdamW(dec.parameters(), lr=1e-3, weight_decay=0.01)
    for step in range(steps):
        nets = [train_nets[i] for i in torch.randint(0, len(train_nets), (bs,), generator=g)]
        cx, ca, qx, qa, qy = episode(pool, nets, sample_K(g), Q, g)
        with torch.no_grad():
            feat = m.features(m.enc(cx, ca), qx)
        loss = F.cross_entropy(dec(feat, qx).reshape(-1, V), qy.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0 or step == steps - 1:
            log(f"[{m.kind} decoder] step {step} loss {loss.item():.4f}")
    return dec


@torch.no_grad()
def evaluate(m, dec, pool, nets, Ks, Q, seed=7):
    g = torch.Generator().manual_seed(seed)
    res = {}
    for K in Ks:
        cx, ca, qx, qa, qy = episode(pool, nets, K, Q, g)
        code = m.enc(cx, ca)
        pred = dec(m.features(code, qx), qx).argmax(-1)
        res[K] = dict(token_acc=(pred == qy).float().mean().item(), exact=(pred == qy).all(-1).float().mean().item())
    return res


@torch.no_grad()
def swap_tests(m, dec, pool, nets, K, Q, seed=11):
    """Pair each network with one of a different program; decode with the donor's code."""
    g = torch.Generator().manual_seed(seed)
    n = len(nets)
    cx, ca, qx, qa, qy = episode(pool, nets, K, Q, g)
    code = m.enc(cx, ca)
    perm = torch.roll(torch.arange(n), 1)
    while any(nets[i][1] == nets[perm[i]][1] for i in range(n)):
        perm = torch.randperm(n, generator=g)
    # same query inputs for recipient and donor
    y_rec = qy
    y_don = torch.stack([pool.programs[nets[perm[i]][1]](qx[i]) for i in range(n)])
    differ = (y_rec != y_don)

    def read(c):
        return dec(m.features(c, qx), qx).argmax(-1)

    def agree(p, y):
        return ((p == y) & differ).sum().item() / max(differ.sum().item(), 1)

    p_own = read(code)
    p_swap = read(code[perm])
    half = code.clone(); half[:, C // 2:] = code[perm][:, C // 2:]
    p_half = read(half)
    null = m.enc(cx, torch.zeros_like(ca))
    p_null = read(null)
    return dict(
        own_code_matches_own=agree(p_own, y_rec),
        swapped_code_matches_donor=agree(p_swap, y_don),
        swapped_code_matches_recipient=agree(p_swap, y_rec),
        half_swap_matches_donor=agree(p_half, y_don),
        half_swap_matches_recipient=agree(p_half, y_rec),
        null_code_matches_recipient=agree(p_null, y_rec),
        note="agreement counted only on output tokens where the two programs differ",
    )


def scratch_baseline(pool, nets, Ks, Q, steps=300, seed=7):
    """Fresh MLP of the same shape trained on the K observed input/output pairs."""
    g = torch.Generator().manual_seed(seed)
    res = {}
    for K in Ks:
        cx, ca, qx, qa, qy = episode(pool, nets, K, Q, g)
        cy = torch.stack([pool.programs[p](cx[i]) for i, (_, p) in enumerate(nets)])
        bank = MLPBank(len(nets), seed=seed).to(DEVICE)
        opt = torch.optim.Adam(bank.parameters(), lr=3e-3)
        for _ in range(steps):
            lg, _ = bank(cx)
            loss = F.cross_entropy(lg.reshape(-1, V), cy.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            pred = bank(qx)[0].argmax(-1)
        res[K] = dict(token_acc=(pred == qy).float().mean().item(), exact=(pred == qy).all(-1).float().mean().item())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="runs/computejepa/toy_bank.pt")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--dec-steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--Q", type=int, default=8)
    ap.add_argument("--methods", default="jepa,recon,contrast")
    ap.add_argument("--scratch-steps", type=int, default=300)
    ap.add_argument("--out", default="runs/computejepa/toy_jepa.json")
    a = ap.parse_args()
    torch.set_num_threads(4)
    torch.set_flush_denormal(True)
    log = lambda s: print(s, flush=True)
    pool = NetPool(a.bank)
    names = [p.name for p in pool.programs]
    split = composition_split(toy_programs(), 6, a.split_seed)
    tr_ids = [names.index(n) for n in split["train"]]
    te_ids = [names.index(n) for n in split["test"]]
    train_nets = [(s, p) for s in (0, 1) for p in tr_ids]          # seeds 0,1 of training programs
    new_impl = [(2, p) for p in tr_ids]                             # unseen seed, seen program
    heldout = [(s, p) for s in (0, 1, 2) for p in te_ids]           # unseen compositions
    Ks = [1, 2, 4, 8, 16, 32]
    out = dict(split=split, config=vars(a), results={})
    out["results"]["scratch"] = dict(heldout=scratch_baseline(pool, heldout, Ks, 64, steps=a.scratch_steps))
    log(f"scratch {out['results']['scratch']}")
    for kind in a.methods.split(","):
        t0 = time.time()
        m = train_method(kind, pool, train_nets, a.steps, a.bs, a.Q, log)
        dec = train_decoder(m, pool, train_nets, a.dec_steps, a.bs, a.Q, log)
        r = dict(train_seconds=round(time.time() - t0),
                 seen_programs_new_seed=evaluate(m, dec, pool, new_impl, Ks, 64),
                 heldout=evaluate(m, dec, pool, heldout, Ks, 64),
                 swap_heldout_K16=swap_tests(m, dec, pool, heldout, 16, 64),
                 swap_seen_K16=swap_tests(m, dec, pool, new_impl, 16, 64))
        out["results"][kind] = r
        log(f"{kind}: {json.dumps(r)}")
        with open(a.out, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()

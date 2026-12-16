"""Operational stitching across independently trained networks of different architectures.

World: a state is K=8 tokens with values in [0, V=8). Eight shared operations act on states and compose freely:
  0 sort  1 reverse  2 rotate-left  3 prefix-max  4 increment mod V  5 pointer-chase y[i]=x[x[i]]
  6 rank y[i]=#{j: x[j]<x[i]}  7 swap adjacent pairs
A disjoint set of eight "unrelated" operations (8-15) trains the unrelated-network control.

Every network has an encoder E (state -> latent [K, d]), an operation-conditioned transition F(h, op) -> h',
and a decoder D (latent -> token logits). Four architectures realize all three parts: residual MLP over the
flattened latent, recurrent transformer over tokens, message-passing GNN over the complete token graph, and a
bidirectional GRU across tokens. Objectives:
  direct      decode F(E(x), o) to o(x), and E(x) to x
  rollout     decode after each of 1-4 chained transitions
  jepa        F^k(E(x), o..) predicts an EMA target encoder's E(o..(x)); variance-covariance regularizer; the
              decoder trains on detached latents, so it cannot shape them
  contrastive InfoNCE between F^k(E(x), o..) and E(o..(x)) across the batch; detached decoder

Stitching test: start in network A, apply operations o_1..o_k alternating A, B, A, ...; when control changes
hands the latent crosses a bridge fitted only on n paired encodings (E_A(x), E_B(x)) of random states, never on
transition outputs. The final latent is decoded by the network holding it; a run is right if all K tokens equal
the true composition. Controls: same-network composition (no bridge); explicit decode/re-encode bridge; relay
through an unrelated-operation network (bridge in and out with no execution: stitchability alone) versus
executing in it; an untrained random-feature network; and B applying the wrong operation.

    python -m atlas.stitch.prh train --arch mlp --objective jepa --seed 0 --ops main --out DIR
    python -m atlas.stitch.prh evaluate --models DIR --out RESULTS.json
"""

import argparse
import copy
import itertools
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

K, V, D = 8, 8, 32
LAT = K * D


# ------------------------------------------------------------------------------------------ the world
def apply_op(x, op):
    """x [B, K] long; op int in 0..15 -> [B, K]."""
    if op == 0:
        return x.sort(-1).values
    if op == 1:
        return x.flip(-1)
    if op == 2:
        return x.roll(-1, -1)
    if op == 3:
        return x.cummax(-1).values
    if op == 4:
        return (x + 1) % V
    if op == 5:
        return x.gather(-1, x % K)
    if op == 6:
        return (x[:, None, :] < x[:, :, None]).sum(-1)
    if op == 7:
        return x.view(-1, K // 2, 2).flip(-1).reshape(-1, K)
    # unrelated operations
    if op == 8:
        return x.sort(-1, descending=True).values
    if op == 9:
        return x.roll(1, -1)
    if op == 10:
        return x.flip(-1).cummin(-1).values.flip(-1)
    if op == 11:
        return (x - 1) % V
    if op == 12:
        return (x + torch.arange(K, device=x.device)) % V
    if op == 13:
        return (x[:, None, :] == x[:, :, None]).sum(-1) - 1
    if op == 14:
        return torch.cat([x[:, K // 2:], x[:, :K // 2]], -1)
    return (V - 1) - x


OPSETS = {"main": list(range(8)), "unrelated": list(range(8, 16))}


def compose(x, ops):
    for o in ops:
        x = apply_op(x, o)
    return x


# ------------------------------------------------------------------------------------------ networks
class Block(nn.Module):
    """One architecture-specific update of a token latent h [B, K, D], conditioned on c [B, D]."""

    def __init__(self, arch):
        super().__init__()
        self.arch = arch
        if arch == "mlp":
            self.net = nn.Sequential(nn.LayerNorm(LAT + D), nn.Linear(LAT + D, 512), nn.GELU(), nn.Linear(512, 512),
                                     nn.GELU(), nn.Linear(512, LAT))
        elif arch == "transformer":
            layer = nn.TransformerEncoderLayer(D, 4, 4 * D, dropout=0.0, batch_first=True, norm_first=True)
            self.net = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.pos = nn.Parameter(torch.randn(K, D) * 0.1)
        elif arch == "gnn":
            self.pos = nn.Parameter(torch.randn(K, D) * 0.1)
            self.msg = nn.ModuleList(nn.Sequential(nn.Linear(3 * D, 2 * D), nn.GELU(), nn.Linear(2 * D, D)) for _ in range(2))
            self.upd = nn.ModuleList(nn.Sequential(nn.LayerNorm(2 * D), nn.Linear(2 * D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))
                                     for _ in range(2))
        elif arch == "gru":
            self.gru = nn.GRU(2 * D, D, num_layers=2, batch_first=True, bidirectional=True)
            self.out = nn.Linear(2 * D, D)
        else:
            raise ValueError(arch)

    def forward(self, h, c):
        B = h.shape[0]
        if self.arch == "mlp":
            return h + self.net(torch.cat([h.flatten(1), c], -1)).view(B, K, D)
        if self.arch == "transformer":
            t = torch.cat([c[:, None], h + self.pos], 1)
            return h + self.net(t)[:, 1:]
        if self.arch == "gnn":
            x = h + self.pos
            for msg, upd in zip(self.msg, self.upd):
                pair = torch.cat([x[:, :, None].expand(-1, -1, K, -1), x[:, None].expand(-1, K, -1, -1),
                                  c[:, None, None].expand(-1, K, K, -1)], -1)
                m = msg(pair).mean(2)
                x = x + upd(torch.cat([x, m], -1))
            return h + x - self.pos
        y, _ = self.gru(torch.cat([h, c[:, None].expand(-1, K, -1)], -1))
        return h + self.out(y)


class Net(nn.Module):
    def __init__(self, arch, n_ops=16):
        super().__init__()
        self.arch = arch
        self.tok = nn.Embedding(V, D)
        self.pos = nn.Parameter(torch.randn(K, D) * 0.1)
        self.zero = nn.Parameter(torch.zeros(1, D), requires_grad=False)
        self.enc = Block(arch)
        self.op = nn.Embedding(n_ops, D)
        self.step = Block(arch)
        self.dec = Block(arch)
        self.read = nn.Linear(D, V)

    def encode(self, x):
        h = self.tok(x) + self.pos
        return F.layer_norm(self.enc(h, self.zero.expand(len(x), -1)), (D,))  # latents live on the normalized sphere

    def transition(self, h, op):
        op = torch.as_tensor(op, device=h.device).expand(len(h)) if not torch.is_tensor(op) or op.dim() == 0 else op
        return F.layer_norm(self.step(h, self.op(op)), (D,))

    def decode(self, h):
        return self.read(self.dec(h, self.zero.expand(len(h), -1)))


def vc(z):
    z = z.flatten(1)
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    cov = (z.T @ z) / (len(z) - 1)
    off = cov - torch.diag(torch.diag(cov))
    return F.relu(1 - std).mean() + off.pow(2).sum() / z.shape[1]


def train(args):
    torch.manual_seed(args.seed)
    dev = args.device
    ops = torch.tensor(OPSETS[args.ops], device=dev)
    net = Net(args.arch).to(dev)
    target = copy.deepcopy(net).requires_grad_(False) if args.objective.startswith("jepa") or args.objective == "contrastive" else None
    opt = torch.optim.AdamW(net.parameters(), args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    g = torch.Generator(device=dev).manual_seed(args.seed)
    log = []
    t0 = perf_counter()
    for step in range(args.steps):
        x = torch.randint(0, V, (args.batch, K), device=dev, generator=g)
        k = 1 if args.objective == "direct" else int(torch.randint(1, args.kmax + 1, (1,), generator=g, device=dev))
        seq = ops[torch.randint(0, len(ops), (args.batch, k), device=dev, generator=g)]
        h = net.encode(x)
        loss = F.cross_entropy(net.decode(h).flatten(0, 1), x.flatten()) if args.objective in ("direct", "rollout", "hybrid") else 0
        y = x
        pred_loss = 0
        for t in range(k):
            y = batched_apply(y, seq[:, t])
            h = net.transition(h, seq[:, t])
            if args.objective in ("direct", "rollout", "hybrid"):
                loss = loss + F.cross_entropy(net.decode(h).flatten(0, 1), y.flatten())
            if args.objective == "hybrid":  # latent consistency: the transition must land where the encoder puts o(x)
                loss = loss + F.mse_loss(h, net.encode(y).detach())
            if args.objective == "jepa_multihorizon":  # one change: predict every intermediate state
                with torch.no_grad():
                    tgt_t = target.encode(y)
                pred_loss = pred_loss + F.mse_loss(h, tgt_t) / k
        if args.objective.startswith("jepa") or args.objective == "contrastive":
            with torch.no_grad():
                tgt = target.encode(y)
            reg = vc(net.encode(x))
            if args.objective == "jepa":
                loss = F.mse_loss(h, tgt) + reg
            elif args.objective == "jepa_predvar":  # one change: also regularize predicted latents
                loss = F.mse_loss(h, tgt) + reg + vc(h)
            elif args.objective == "jepa_whiten":  # one change: compare in the target's whitened basis
                with torch.no_grad():
                    t = tgt.flatten(1)
                    mu = t.mean(0)
                    c = (t - mu).T @ (t - mu) / (len(t) - 1)
                    ev, U = torch.linalg.eigh(c)
                    W = U @ torch.diag((ev.clamp_min(0) + 1e-3).rsqrt()) @ U.T
                loss = F.mse_loss((h.flatten(1) - mu) @ W, (t - mu) @ W) + reg
            elif args.objective == "jepa_nce":  # one change: InfoNCE with in-batch negatives replaces MSE
                a = F.normalize(h.flatten(1), dim=-1)
                b = F.normalize(tgt.flatten(1), dim=-1)
                loss = F.cross_entropy(a @ b.T / 0.1, torch.arange(len(a), device=dev)) + reg
            elif args.objective == "jepa_multihorizon":
                loss = pred_loss + reg
            else:
                a = F.normalize(h.flatten(1), dim=-1)
                b = F.normalize(tgt.flatten(1), dim=-1)
                logits = a @ b.T / 0.1
                loss = F.cross_entropy(logits, torch.arange(len(a), device=dev))
            hx = net.encode(x).detach()
            loss = loss + F.cross_entropy(net.decode(hx).flatten(0, 1), x.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if target is not None:
            with torch.no_grad():
                m = 0.996
                for pt, pn in zip(target.parameters(), net.parameters()):
                    pt.mul_(m).add_(pn, alpha=1 - m)
        if step % 1000 == 0 or step == args.steps - 1:
            acc = quick_eval(net, args.ops, dev)
            log.append({"step": step, "loss": float(loss.detach()), **acc, "seconds": perf_counter() - t0})
            print(json.dumps(log[-1]), flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{args.arch}-{args.objective}-{args.ops}-s{args.seed}"
    torch.save({"state": net.state_dict(), "arch": args.arch, "objective": args.objective, "ops": args.ops,
                "seed": args.seed, "log": log}, out / f"{name}.pt")


def batched_apply(x, ops):
    """Apply per-row operation ids ops [B] to x [B, K]."""
    y = torch.empty_like(x)
    for o in ops.unique().tolist():
        m = ops == o
        y[m] = apply_op(x[m], o)
    return y


@torch.no_grad()
def quick_eval(net, opset, dev, n=2048):
    net.eval()
    g = torch.Generator(device=dev).manual_seed(999)
    ops = OPSETS[opset]
    x = torch.randint(0, V, (n, K), device=dev, generator=g)
    rec = (net.decode(net.encode(x)).argmax(-1) == x).all(-1).float().mean().item()
    out = {"autoencode": rec}
    for k in (1, 4, 8):
        accs = []
        for _ in range(8):
            seq = [ops[int(i)] for i in torch.randint(0, len(ops), (k,), generator=g, device=dev)]
            h = net.encode(x)
            for o in seq:
                h = net.transition(h, o)
            accs.append((net.decode(h).argmax(-1) == compose(x, seq)).all(-1).float().mean().item())
        out[f"own_k{k}"] = float(np.mean(accs))
    net.train()
    return out


# ------------------------------------------------------------------------------------------ evaluation
def load(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    net = Net(ck["arch"]).to(dev)
    net.load_state_dict(ck["state"])
    net.eval().requires_grad_(False)
    return net, ck


def fit_bridge(ha, hb, kind, n, seed):
    """Map flat latents of A to B from n pairs. kind: linear (ridge) or mlp."""
    if n == 0:
        return lambda h: h
    xa, xb = ha.flatten(1), hb.flatten(1)
    if kind == "linear":
        mu_a, mu_b = xa.mean(0), xb.mean(0)
        A, Bm = xa - mu_a, xb - mu_b
        lam = 1e-3 * (A.pow(2).sum() / max(1, len(A)))
        W = torch.linalg.solve(A.T @ A + lam * torch.eye(A.shape[1], device=A.device), A.T @ Bm)
        return lambda h: ((h.flatten(1) - mu_a) @ W + mu_b).view(-1, K, D)
    torch.manual_seed(seed)
    mlp = nn.Sequential(nn.Linear(LAT, 512), nn.GELU(), nn.Linear(512, LAT)).to(xa.device)
    opt = torch.optim.Adam(mlp.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(500):
        loss = F.mse_loss(mlp(xa), xb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    mlp.requires_grad_(False)
    return lambda h: mlp(h.flatten(1)).view(-1, K, D)


@torch.no_grad()
def alternate(nets, bridges, x, seq, mode="execute", wrong=None):
    """Run seq alternating nets[0], nets[1], ...; bridges[(i, j)] maps latents i->j. mode:
    execute   the holder applies each op
    relay     at a hand-off to net 1 the latent goes 0->1->0 without net 1 executing; net 0 executes everything
    decode    hand-offs use decode then re-encode
    wrong     net 1 applies op `wrong[o]` instead of o (receiver must really execute)."""
    cur = 0
    h = nets[0].encode(x)
    for t, o in enumerate(seq):
        nxt = t % 2
        if mode == "relay":
            if nxt == 1:
                h = bridges[(1, 0)](bridges[(0, 1)](h))
            h = nets[0].transition(h, o)
            continue
        if nxt != cur:
            if mode == "decode":
                h = nets[nxt].encode(nets[cur].decode(h).argmax(-1))
            else:
                h = bridges[(cur, nxt)](h)
            cur = nxt
        op = wrong[o] if (mode == "wrong" and cur == 1) else o
        h = nets[cur].transition(h, op)
    holder = 0 if mode == "relay" else cur
    return (nets[holder].decode(h).argmax(-1) == compose(x, seq)).all(-1).float().mean().item()


def evaluate(args):
    dev = args.device
    paths = sorted(Path(args.models).glob("*.pt"))
    nets = {p.stem: load(p, dev) for p in paths}
    main = {k: v for k, v in nets.items() if v[1]["ops"] == "main"}
    unrelated = {k: v for k, v in nets.items() if v[1]["ops"] == "unrelated"}
    g = torch.Generator(device=dev).manual_seed(args.seed)
    xa = torch.randint(0, V, (max(args.ns), K), device=dev, generator=g)  # alignment states
    xt = torch.randint(0, V, (args.test, K), device=dev, generator=g)     # test states
    ops = OPSETS["main"]
    rng = np.random.default_rng(args.seed)
    seqs = {k: [list(rng.choice(ops, k)) for _ in range(args.sequences)] for k in args.lengths}
    wrong = {o: ops[(i + 1) % len(ops)] for i, o in enumerate(ops)}
    results = {"own": {}, "pairs": [], "settings": vars(args)}

    def run(pair, bridges, mode, k):
        return float(np.mean([alternate(pair, bridges, xt, s, mode, wrong) for s in seqs[k]]))

    for name, (net, _) in main.items():  # same-network composition, no bridge
        results["own"][name] = {k: float(np.mean([(net.decode(chain(net, net.encode(xt), s)).argmax(-1) == compose(xt, s)).all(-1).float().mean().item()
                                                   for s in seqs[k]])) for k in args.lengths}
    names = list(main)
    for a, b in itertools.permutations(names, 2):
        A, B = main[a][0], main[b][0]
        ma, mb = main[a][1], main[b][1]
        if ma["objective"] != mb["objective"]:
            continue
        same_arch = ma["arch"] == mb["arch"]
        if same_arch and ma["seed"] == mb["seed"]:
            continue
        if not args.all_pairs and not same_arch and ma["seed"] != mb["seed"]:
            continue  # cross-architecture pairs use matched seed numbers; same-architecture pairs differ in seed
        ha, hb = A.encode(xa), B.encode(xa)
        row = {"a": a, "b": b, "linear": {}, "mlp": {}}
        for n in args.ns:
            br = {(0, 1): fit_bridge(ha[:n], hb[:n], "linear", n, 0), (1, 0): fit_bridge(hb[:n], ha[:n], "linear", n, 0)}
            row["linear"][n] = {k: run((A, B), br, "execute", k) for k in args.lengths}
            if n in args.mlp_ns:
                brm = {(0, 1): fit_bridge(ha[:n], hb[:n], "mlp", n, 0), (1, 0): fit_bridge(hb[:n], ha[:n], "mlp", n, 0)}
                row["mlp"][n] = {k: run((A, B), brm, "execute", k) for k in args.lengths}
        n = max(args.ns)
        br = {(0, 1): fit_bridge(ha[:n], hb[:n], "linear", n, 0), (1, 0): fit_bridge(hb[:n], ha[:n], "linear", n, 0)}
        row["decode_reencode"] = {k: run((A, B), br, "decode", k) for k in args.lengths}
        row["wrong_op"] = {k: run((A, B), br, "wrong", k) for k in args.lengths}
        # unrelated-operation network of B's architecture and seed, and an untrained one
        uname = b.replace("-main-", "-unrelated-")
        if uname in unrelated:
            U = unrelated[uname][0]
            hu = U.encode(xa)
            bu = {(0, 1): fit_bridge(ha[:n], hu[:n], "linear", n, 0), (1, 0): fit_bridge(hu[:n], ha[:n], "linear", n, 0)}
            row["unrelated_relay"] = {k: run((A, U), bu, "relay", k) for k in args.lengths}
            row["unrelated_execute"] = {k: run((A, U), bu, "execute", k) for k in args.lengths}
        torch.manual_seed(1000 + main[b][1]["seed"])
        R = Net(main[b][1]["arch"]).to(dev).eval().requires_grad_(False)
        hr = R.encode(xa)
        brr = {(0, 1): fit_bridge(ha[:n], hr[:n], "linear", n, 0), (1, 0): fit_bridge(hr[:n], ha[:n], "linear", n, 0)}
        row["random_relay"] = {k: run((A, R), brr, "relay", k) for k in args.lengths}
        row["random_execute"] = {k: run((A, R), brr, "execute", k) for k in args.lengths}
        results["pairs"].append(row)
        print(a, "->", b, "linear@max", row["linear"][max(args.ns)], flush=True)
        Path(args.out).write_text(json.dumps(results, indent=1))
    Path(args.out).write_text(json.dumps(results, indent=1))


def chain(net, h, seq):
    for o in seq:
        h = net.transition(h, o)
    return h


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--arch", choices=["mlp", "transformer", "gnn", "gru"], required=True)
    t.add_argument("--objective", required=True,
                   choices=["direct", "rollout", "jepa", "contrastive", "hybrid",
                            "jepa_predvar", "jepa_whiten", "jepa_nce", "jepa_multihorizon"])
    t.add_argument("--ops", choices=list(OPSETS), default="main")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--kmax", type=int, default=8)
    t.add_argument("--device", default="cuda")
    t.add_argument("--out", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--models", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--ns", type=int, nargs="+", default=[0, 16, 32, 64, 128, 256])
    e.add_argument("--mlp-ns", type=int, nargs="+", default=[64, 256])
    e.add_argument("--lengths", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    e.add_argument("--sequences", type=int, default=8)
    e.add_argument("--test", type=int, default=1024)
    e.add_argument("--all-pairs", action="store_true")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--device", default="cuda")
    a = p.parse_args()
    torch.set_float32_matmul_precision("high")
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()

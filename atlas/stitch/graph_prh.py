"""Graph-state PRH: independently trained, complementary neural operators.

Run from repository root: python -m atlas.stitch.graph_prh --help
No downloaded data. Graph topology is observed, operation labels route execution,
and node correspondence is given; this tests operational interoperability, not
unsupervised operation or object discovery.
"""
import argparse
import copy
import json
import random
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

V = 8
A_OPS, B_OPS = (0, 3), (1, 2)
ALL = (0, 1, 2, 3)


def sample(batch, n, degree, device, gen):
    if not 1 <= degree < n:
        raise ValueError("degree must be between 1 and n-1")
    # Each row is an incoming-neighbor list; self is always present.
    eye = torch.eye(n, device=device, dtype=torch.bool)[None]
    scores = torch.rand(batch, n, n, device=device, generator=gen)
    idx = scores.masked_fill(eye, -1).topk(degree, dim=-1).indices
    adj = eye.expand(batch, -1, -1).clone()
    adj.scatter_(-1, idx, True)
    x = torch.randint(V, (batch, n), device=device, generator=gen)
    return x, adj


def gold(x, adj, op):
    v = x[:, None, :].expand_as(adj)
    if op == 0:
        return v.masked_fill(~adj, -1).amax(-1)
    if op == 1:
        return (v * adj).sum(-1) % V
    if op == 2:
        return v.masked_fill(~adj, V).amin(-1)
    if op == 3:
        return (2 * x - (v * adj).sum(-1)) % V
    raise ValueError(op)


class GraphBlock(nn.Module):
    def __init__(self, width, arch):
        super().__init__()
        self.arch = arch
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                nn.GELU(), nn.Linear(2 * width, width))
        if arch == "gnn":
            self.msg = nn.Linear(3 * width + 1, width)
        else:
            self.qkv = nn.Linear(width, 3 * width)
            self.degree = nn.Linear(1, width)

    def forward(self, x, adj):
        h = self.norm(x)
        degree = adj.sum(-1, keepdim=True).to(h.dtype)
        if self.arch == "gnn":
            # Degree and max aggregation are explicit inductive biases.
            mean = adj.to(h.dtype) @ h / degree
            mx = h[:, None, :, :].expand(-1, h.shape[1], -1, -1)
            mx = mx.masked_fill(~adj[..., None], torch.finfo(h.dtype).min).amax(2)
            update = self.msg(torch.cat((h, mean, mx, degree.log()), -1))
        else:
            b, n, d = h.shape
            h = h + self.degree(degree.log())
            q, k, v = self.qkv(h).reshape(b, n, 3, 4, d // 4).permute(2, 0, 3, 1, 4).unbind(0)
            update = F.scaled_dot_product_attention(q, k, v, attn_mask=adj[:, None])
            update = update.transpose(1, 2).reshape(b, n, d)
        x = x + self.out(update)
        return x + self.ff(x)


class Operator(nn.Module):
    def __init__(self, width, arch):
        super().__init__()
        self.embed = nn.Embedding(V, width)
        self.enc = GraphBlock(width, arch)
        self.op = nn.Embedding(len(ALL), width)
        self.blocks = nn.ModuleList(GraphBlock(width, arch) for _ in range(2))
        self.read = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, V))

    def encode(self, x, adj):
        return self.enc(self.embed(x), adj)

    def step(self, h, adj, op):
        h = h + self.op.weight[op]
        for block in self.blocks:
            h = block(h, adj)
        return h

    def decode(self, h):
        return self.read(h)


def ce(logits, x):
    return F.cross_entropy(logits.flatten(0, 1), x.flatten())


def regularizer(h):
    z = h.flatten(0, 1).float()
    z = z - z.mean(0)
    cov = z.T @ z / max(1, len(z) - 1)
    diag = cov.diagonal()
    return (1 - (diag + 1e-4).sqrt()).relu().mean() + (
        cov - torch.diag(diag)).square().sum() / z.shape[-1]


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


@torch.no_grad()
def native(net, ops, args, seed, n, degree):
    g = generator(args.device, seed)
    x, adj = sample(args.test, n, degree, args.device, g)
    out = {}
    for op in ops:
        pred = net.decode(net.step(net.encode(x, adj), adj, op)).argmax(-1)
        y = gold(x, adj, op)
        out[str(op)] = {"node": (pred == y).float().mean().item(),
                        "exact": (pred == y).all(-1).float().mean().item()}
    return out


def train(arch, ops, objective, args, seed, path):
    torch.manual_seed(seed)
    g = generator(args.device, seed + 10000)
    rng = random.Random(seed + 20000)
    net = Operator(args.width, arch).to(args.device)
    target = copy.deepcopy(net).requires_grad_(False).eval() if objective == "jepa" else None
    optim = torch.optim.AdamW(net.parameters(), lr=args.lr)
    log = []
    start = perf_counter()
    for i in range(args.steps):
        x, adj = sample(args.batch, args.n, args.degree, args.device, g)
        h = net.encode(x, adj)
        if objective == "jepa":
            # Decoder never sends gradients into the representation.
            loss = ce(net.decode(h.detach()), x) + regularizer(h)
        else:
            loss = ce(net.decode(h), x)
        y = x
        depth = 1 if objective == "direct" else rng.randint(1, 3)
        for _ in range(depth):
            op = rng.choice(ops)
            y = gold(y, adj, op)
            h = net.step(h, adj, op)
            if target is None:
                loss = loss + ce(net.decode(h), y) / depth
            else:
                with torch.no_grad():
                    t = target.encode(y, adj)
                loss = loss + F.mse_loss(h, t) / depth
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optim.step()
        if target is not None:
            with torch.no_grad():
                for a, b in zip(target.parameters(), net.parameters()):
                    a.lerp_(b, 0.004)
        if i == 0 or (i + 1) % 1000 == 0 or i + 1 == args.steps:
            row = {"step": i + 1, "loss": loss.item(),
                   "native": native(net, ops, args, 41001, args.n, args.degree),
                   "seconds": perf_counter() - start}
            log.append(row)
            print(arch, objective, ops, seed, json.dumps(row), flush=True)
    torch.save({"model": net.state_dict(), "log": log, "arch": arch, "ops": ops,
                "objective": objective, "seed": seed, "settings": vars(args)}, path)
    return net.eval().requires_grad_(False)


@torch.no_grad()
def ridge(a, b):
    # Fit a single shared node-wise map, so the bridge transfers to larger graphs.
    a, b = a.flatten(0, 1).float(), b.flatten(0, 1).float()
    ma, mb = a.mean(0), b.mean(0)
    a, b = a - ma, b - mb
    cov = a.T @ a
    lam = (cov.trace() / cov.shape[0]).clamp_min(1e-6) * 1e-3
    w = torch.linalg.solve(cov + lam * torch.eye(cov.shape[0], device=a.device), a.T @ b)
    return lambda h: ((h.float() - ma) @ w + mb).to(h.dtype)


@torch.no_grad()
def eval_pair(nets, sets, args, seed):
    rng = random.Random(seed + 70000)
    g = generator(args.device, seed + 80000)
    xa, aa = sample(max(args.align), args.n, args.degree, args.device, g)
    ha, hb = (net.encode(xa, aa) for net in nets)
    # Fixed alignment states, never transition outputs; all methods share evaluation cases.
    bridges = {}
    for n in args.align:
        a, b = ha[:n], hb[:n]
        # Shuffling node alignment also works for n=1 graph.
        shuffled = b.roll(1, dims=1)
        bridges[n] = ((ridge(a, b), ridge(b, a)), (ridge(a, shuffled), ridge(shuffled, a)))
    rows = []
    conditions = sorted({(args.n, args.degree), (2 * args.n, args.degree),
                         (4 * args.n, args.degree), (args.n, min(args.degree + 2, args.n - 1))})
    for size, degree in conditions:
        native_scores = [native(net, ops, args, seed + 90000, size, degree)
                         for net, ops in zip(nets, sets)]
        for length in args.lengths:
            stats = {}
            for _ in range(args.sequences):
                x, adj = sample(args.test, size, degree, args.device, g)
                seq = [rng.choice(sets[t % 2]) for t in range(length)]
                truth, wrong = [x], [x]
                for t, op in enumerate(seq):
                    truth.append(gold(truth[-1], adj, op))
                    other = sets[1][(sets[1].index(op) + 1) % len(sets[1])] if t % 2 else op
                    wrong.append(gold(wrong[-1], adj, other))
                # Wrong-op-sensitive cases prevent saturating compositions masking failure.
                sensitive = (truth[-1] != wrong[-1]).any(-1)
                modes = [("decode", None), ("oracle", None), ("identity", None)]
                for n in args.align:
                    modes.extend([(f"ridge_{n}", n), (f"shuffled_{n}", n), (f"wrong_{n}", n)])
                for mode, count in modes:
                    h = nets[0].encode(x, adj)
                    for t, op in enumerate(seq):
                        j = t % 2
                        if t:
                            if mode == "decode":
                                h = nets[j].encode(nets[1-j].decode(h).argmax(-1), adj)
                            elif mode == "oracle":
                                h = nets[j].encode(truth[t], adj)
                            elif mode != "identity":
                                pair = bridges[count][1 if mode.startswith("shuffled") else 0]
                                h = pair[1-j](h)
                        if mode.startswith("wrong") and j:
                            op = sets[1][(sets[1].index(op) + 1) % len(sets[1])]
                        h = nets[j].step(h, adj, op)
                    pred = nets[(length-1) % 2].decode(h).argmax(-1)
                    eq = pred == truth[-1]
                    acc = eq.all(-1)
                    sums = stats.setdefault(mode, [0, 0, 0, 0, 0, 0])
                    for k, v in enumerate([eq.sum().item(), eq.numel(), acc.sum().item(),
                                            len(acc), (acc & sensitive).sum().item(), sensitive.sum().item()]):
                        sums[k] += v
            for mode, (node, total, exact, cases, sens, sens_n) in stats.items():
                rows.append({"size": size, "degree": degree, "length": length, "mode": mode,
                             "node": node / total, "exact": exact / cases, "cases": cases,
                             "sensitive_exact": sens / sens_n if sens_n else None,
                             "sensitive_cases": sens_n, "native": native_scores})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="runs/graph-prh")
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--degree", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--test", type=int, default=64)
    p.add_argument("--sequences", type=int, default=6)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--align", type=int, nargs="+", default=[4, 16, 64])
    p.add_argument("--lengths", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--objectives", nargs="+", choices=["direct", "rollout", "jepa"],
                   default=["direct", "rollout", "jepa"])
    p.add_argument("--full-ops", action="store_true", help="both models train on all four operations")
    p.add_argument("--swap", action="store_true", help="reverse the architecture-to-operation assignment")
    p.add_argument("--reuse", action="store_true", help="reuse matching completed checkpoints")
    a = p.parse_args()
    if a.width % 4 or min(a.align + a.lengths + [a.batch, a.test, a.steps, a.sequences]) < 1:
        p.error("width divisible by four; positive sample counts and lengths required")
    if a.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.set_float32_matmul_precision("high")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sets = (ALL, ALL) if a.full_ops else ((B_OPS, A_OPS) if a.swap else (A_OPS, B_OPS))
    for seed in a.seeds:
        for objective in a.objectives:
            tag = f"{'full' if a.full_ops else ('swapped' if a.swap else 'split')}-{objective}-s{seed}"
            nets = []
            for j, arch in enumerate(("gnn", "attention")):
                path = out / f"{tag}-{arch}.pt"
                if a.reuse and path.exists():
                    ck = torch.load(path, map_location=a.device, weights_only=True)
                    keys = ("steps", "batch", "width", "n", "degree", "lr")
                    if any(ck["settings"][k] != getattr(a, k) for k in keys):
                        raise ValueError(f"incompatible checkpoint: {path}")
                    if (ck["arch"], tuple(ck["ops"]), ck["objective"], ck["seed"]) != (arch, sets[j], objective, seed * 2 + j):
                        raise ValueError(f"incompatible checkpoint: {path}")
                    net = Operator(a.width, arch).to(a.device)
                    net.load_state_dict(ck["model"])
                    nets.append(net.eval().requires_grad_(False))
                else:
                    nets.append(train(arch, sets[j], objective, a, seed * 2 + j, path))
            result = {"settings": vars(a), "operation_sets": sets, "seed": seed,
                      "objective": objective, "rows": eval_pair(nets, sets, a, seed)}
            target = out / f"{tag}.json"
            target.write_text(json.dumps(result, indent=2))
            print("wrote", target, flush=True)


if __name__ == "__main__":
    main()

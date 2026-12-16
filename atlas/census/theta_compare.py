"""Head-to-head: Theta, permutation-fixed Theta, a JEPA-style encoder and the census baselines.

One population and one task for every arm: the 36 graph-task census networks (12 algorithms x 3 seeds),
algorithm retrieval by cosine nearest neighbour after z-scoring each representation over the 36
(analyze.standardize / analyze.retrieval), top-1 over all 36 queries, chance 2/35.

Arms:
- Theta, stored order: released Theta-200M on core weights (runs/census/theta-embeddings.npz).
- Theta, canonical order: units sorted by symmetry.canonical before encoding (canonical-embeddings.npz).
- Theta, activation-aligned: units matched to census/bfs/seed0 by activations (align-report.json; the
  embeddings were not saved, so only the aggregate is reported).
- Spectra and aligned raw weights: from the same files.
- Activations: linear CKA on the support probe graphs after loop t, nearest neighbour by CKA.
- JEPA: an encoder trained on the networks' execution, never on labels, scored only on networks it
  did not train on. Two splits, each covering all 36 queries:
    seed: three folds; train on two seeds' 24 networks, query the third seed's 12;
    algorithm: four folds of three algorithms; train on the other 27 networks, query the held-out 9,
               whose same-algorithm matches are also unseen.
  The gallery is always the other 35 networks, encoded by the fold's encoder. Three training seeds.
  The same architecture at random initialization is the untrained control.

The JEPA encoder reads pair states z [graph, loop, channel, N, N] (runs/census/trajectories, support
split: 16 Bellman-Ford graphs, 16 nodes). It keeps one token per (channel, graph): attention across graphs
for each channel, an order-free pool over channels into one token per graph, then attention across graphs
and a pool into the code, so channel order cannot matter. The objective predicts, in latent space, the
target encoder's code for the late loops (4-8) on held-out graphs from the context code for the early
loops (0-4) on other graphs. The target encoder is an exponential moving average of the context encoder,
and a variance-covariance term on the context codes prevents collapse. The retrieval code is the context
encoder on all 16 support graphs, loops 0-4, with the target encoder on loops 4-8 appended.

    runs/emergence/theta-env/bin/python -m atlas.census.theta_compare --threads 1
"""

import argparse
import copy
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .analyze import retrieval, standardize

RUNS = Path(os.environ.get("CENSUS_RUNS", "runs/census"))
OUT = Path("experiments/06-composable-faculties/results")
EARLY, LATE = (0, 1, 2, 3, 4), (4, 5, 6, 7, 8)


# ------------------------------------------------------------------------------------------ data
def population():
    names = [str(n) for n in np.load(RUNS / "graph-cka.npz")["names"]]
    tasks = [n.split("/")[1] for n in names]
    return names, tasks


def load_states(names):
    """Support pair states per network, float16 [G, L+1, D, N, N]."""
    return torch.stack([torch.from_numpy(np.load(RUNS / "trajectories" / (n.replace("/", "__") + ".npz"))["support/z"])
                        for n in names])


def folds(names, tasks, split):
    algos = sorted(set(tasks))
    if split == "seed":
        return [[i for i, n in enumerate(names) if n.endswith(f"seed{s}")] for s in range(3)]
    return [[i for i, t in enumerate(tasks) if algos.index(t) % 4 == f] for f in range(4)]


# ---------------------------------------------------------------------------------------- scoring
def score(x, tasks):
    hits, ap = retrieval(standardize(x), standardize(x), tasks, tasks, True)
    return hits, ap


def linear_cka(Z, loop):
    """Linear CKA between every pair of networks, feature-space form: ||Xa^T Xb||^2 / (||Xa^T Xa|| ||Xb^T Xb||)."""
    X = Z[:, :, loop].float().permute(0, 1, 3, 4, 2).reshape(len(Z), -1, Z.shape[3]).double()
    X = X - X.mean(1, keepdim=True)
    self_ = torch.stack([torch.linalg.matrix_norm(x.T @ x) for x in X])
    K = torch.zeros(len(X), len(X), dtype=torch.float64)
    for a in range(len(X)):
        for b in range(a, len(X)):
            K[a, b] = K[b, a] = torch.linalg.matrix_norm(X[a].T @ X[b]) ** 2 / (self_[a] * self_[b])
    return K.numpy()


def nn_hits(sim, tasks):
    sim = sim.copy()
    np.fill_diagonal(sim, -np.inf)
    return np.array([tasks[j] == tasks[i] for i, j in enumerate(sim.argmax(1))])


# ---------------------------------------------------------------------------------------- encoder
class Encoder(nn.Module):
    def __init__(self, n_pairs=256, graphs=16, loops=9, d=64, code=64):
        super().__init__()
        self.pair = nn.Sequential(nn.Linear(n_pairs, d), nn.GELU(), nn.Linear(d, d))
        self.loop = nn.Embedding(loops, d)
        self.graph = nn.Embedding(graphs, d)
        self.mix = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU())
        self.across_g = nn.MultiheadAttention(d, 4, batch_first=True)
        self.ln_g = nn.LayerNorm(d)
        self.cq = nn.Parameter(torch.randn(1, d) * 0.1)
        self.cpool = nn.MultiheadAttention(d, 4, batch_first=True)
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.obs = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.oq = nn.Parameter(torch.randn(1, d) * 0.1)
        self.opool = nn.MultiheadAttention(d, 4, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, code))

    def forward(self, z, graphs, loops):
        """z [B, G, T, D, N, N] for the given graph ids [G] and loop ids [T] -> codes [B, code]."""
        B, G, T, D = z.shape[:4]
        x = z.float().flatten(-2)  # B,G,T,D,P
        mu, sd = x.mean((1, 4), keepdim=True), x.std((1, 4), keepdim=True) + 1e-4  # per channel and loop
        h = self.pair((x - mu) / sd) + self.loop(loops)[None, None, :, None]  # B,G,T,D,d
        h = self.mix(h.mean(2)) + self.graph(graphs)[None, :, None]  # B,G,D,d
        t = h.permute(0, 2, 1, 3).reshape(B * D, G, -1)  # attention across graphs, per channel
        t = t + self.across_g(self.ln_g(t), self.ln_g(t), self.ln_g(t))[0]
        t = t.view(B, D, G, -1).permute(0, 2, 1, 3).reshape(B * G, D, -1)  # pool over channels, per graph
        o = self.cpool(self.cq.expand(B * G, 1, -1), t, t)[0].view(B, G, -1)
        o = self.obs(o)
        return self.out(self.opool(self.oq.expand(B, 1, -1), o, o)[0][:, 0])


def vc_penalty(c):
    c = c - c.mean(0)
    std = torch.sqrt(c.var(0) + 1e-4)
    cov = (c.T @ c) / (len(c) - 1)
    off = cov - torch.diag(torch.diag(cov))
    return F.relu(1 - std).mean() + off.pow(2).sum() / c.shape[1]


def train_jepa(Z, idx, seed, steps, batch, half=8, log=None):
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    enc = Encoder()
    target = copy.deepcopy(enc).requires_grad_(False)
    pred = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))
    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, 1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=max(0.05, 3 / steps))
    early, late = torch.tensor(EARLY), torch.tensor(LATE)
    idx = torch.tensor(idx)
    for step in range(steps):
        nets = idx[torch.randperm(len(idx), generator=g)[:batch]]
        perm = torch.randperm(Z.shape[1], generator=g)
        ga, gb = perm[:half].sort().values, perm[half:2 * half].sort().values
        za = Z[nets][:, ga][:, :, early]
        zb = Z[nets][:, gb][:, :, late]
        # verified symmetry as a view: permute each network's channels independently in the target view
        zb = torch.stack([x[:, :, torch.randperm(x.shape[2], generator=g)] for x in zb])
        ca = enc(za, ga, early)
        with torch.no_grad():
            cb = target(zb, gb, late)
        p = pred(ca)
        loss = F.smooth_l1_loss(F.layer_norm(p, p.shape[-1:]), F.layer_norm(cb, cb.shape[-1:])) + vc_penalty(ca)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            m = 0.99 + 0.01 * step / steps
            for pt, pe in zip(target.parameters(), enc.parameters()):
                pt.mul_(m).add_(pe, alpha=1 - m)
        if log and (step % 100 == 0 or step == steps - 1):
            print(f"  step {step} loss {loss.item():.4f}", file=log, flush=True)
    return enc.eval(), target.eval()


@torch.no_grad()
def codes(enc, target, Z):
    G = torch.arange(Z.shape[1])
    early, late = torch.tensor(EARLY), torch.tensor(LATE)
    out = []
    for i in range(len(Z)):  # one network at a time keeps memory flat
        z = Z[i:i + 1]
        out.append(torch.cat([enc(z[:, :, early], G, early), target(z[:, :, late], G, late)], 1))
    return torch.cat(out).numpy()


# ------------------------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--splits", nargs="+", default=["seed", "algorithm"])
    parser.add_argument("--out", default=str(OUT / "theta-comparison.json"))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    names, tasks = population()
    report = {"networks": len(names), "chance_top1": 2 / (len(names) - 1), "arms": {}}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = open(out.with_suffix(".log"), "a")

    def put(key, hits, ap=None, note=None):
        report["arms"][key] = {"top1": float(np.mean(hits)), "map": ap, "hits": [bool(h) for h in hits], "note": note}
        print(key, round(float(np.mean(hits)), 3), file=log, flush=True)

    # Weight arms, from the saved census embeddings, restricted to the 36 and z-scored over them.
    th = np.load(RUNS / "theta-embeddings.npz", allow_pickle=True)
    pos = {str(n): i for i, n in enumerate(th["names"])}
    for key, src in (("theta_stored", "theta/core"), ("theta_random_stored", "theta_random/core")):
        put(key, *score(th[src][[pos[n] for n in names]], tasks))
    ca = np.load(RUNS / "canonical-embeddings.npz")
    pos = {str(n): i for i, n in enumerate(ca["names"])}
    for key, src in (("theta_canonical", "theta"), ("theta_random_canonical", "theta_random"),
                     ("raw_canonical", "raw"), ("spectra", "spectra")):
        put(key, *score(ca[src][[pos[n] for n in names]], tasks))
    al = json.loads((RUNS / "align-report.json").read_text())
    for key in ("theta_aligned", "raw_aligned"):
        report["arms"][key] = {"top1": al[key]["top1"], "map": al[key]["map"], "hits": None,
                               "note": "align-report.json; embeddings not saved"}

    # Activation arms on the same support graphs the encoder sees.
    t0 = perf_counter()
    Z = load_states(names)
    for loop in (0, 1, 4, 8):
        put(f"activations_cka_loop{loop}", nn_hits(linear_cka(Z, loop), tasks))
    print(f"cka {perf_counter() - t0:.0f}s", file=log, flush=True)

    # JEPA encoder, scored only on held-out networks.
    for split in args.splits:
        for seed in args.seeds:
            for kind in ("jepa", "untrained"):
                hits = np.zeros(len(names), bool)
                for f, held in enumerate(folds(names, tasks, split)):
                    train = [i for i in range(len(names)) if i not in held]
                    t0 = perf_counter()
                    if kind == "jepa":
                        enc, tgt = train_jepa(Z, train, seed, args.steps, args.batch, log=log)
                    else:
                        torch.manual_seed(seed)
                        enc = Encoder().eval()
                        tgt = copy.deepcopy(enc)
                    x = standardize(codes(enc, tgt, Z))
                    sims = x[held] @ x.T
                    for r, i in enumerate(held):
                        sims[r, i] = -np.inf
                    hits[held] = [tasks[j] == tasks[i] for i, j in zip(held, sims.argmax(1))]
                    print(f"{split} seed {seed} {kind} fold {f}: {hits[held].mean():.3f} ({perf_counter() - t0:.0f}s)",
                          file=log, flush=True)
                put(f"{kind}_{split}_seed{seed}", hits)
                out.write_text(json.dumps(report, indent=1))
    for split in args.splits:
        for kind in ("jepa", "untrained"):
            v = [report["arms"][f"{kind}_{split}_seed{s}"]["top1"] for s in args.seeds if f"{kind}_{split}_seed{s}" in report["arms"]]
            report[f"{kind}_{split}"] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None, "runs": v}
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

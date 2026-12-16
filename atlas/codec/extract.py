"""Extract computational evidence (function banks) from qualified census teachers, for regression, routing and
consolidation experiments on the Mac. No retraining: the released checkpoints, raw (native) coordinates.

Per network and split (support: 512 train16 graphs of codec-graphs.npz; query: 128 eval16 graphs of
frontier-graphs.npz, disjoint), saved as runs/codec/evidence/{task}-seed{k}.npz (float16):
  logits      [B, L, N, N]   pointer logits after every loop (L=8): ordinary output (loop 8) + early-stop functions
  decisions   [B, L, N]      argmax pointers after every loop
  nodes       [B, L+1, 3, D, N]  hidden trajectory, node-level: diagonal z[:, :, i, i], mean over row z[:, :, i, :],
                             mean over column z[:, :, :, i] (masked), for loops 0..L
  fd          [B, E, R, 4, N, N]  directional finite differences of the logits at loops 1, 2, 4, 8 with respect to the
                             initial state z0, along R fixed random directions (unit relative norm), at E step sizes
                             (relative 1e-3 and 1e-1: the second crosses decision thresholds)
  cont        [B, F, N, N]   controlled continuations: final-loop logits after each of the F=10 edit families
                             (shift/swap at loops 1-3, delete/negate at loops 1-2), edit RNG seeds in `families`
  targets     hops, wdist, lognsp, reach [B, N]: quantities absent from the teacher's output head (pi only),
              computed from the graph inputs: unweighted hop distance from the source, weighted shortest
              distance, log(1 + number of shortest hop-paths), reachability
  inputs      A, adj, s1, m
Teacher qualification at 16 nodes (atlas/codec/teacher_sizes.py) is recorded with each file.

    python -m atlas.codec.extract --nets census/bellman_ford/seed0 ...
"""
import argparse
import heapq
import json
from pathlib import Path

import numpy as np
import torch

from atlas.codec import frontier as Fr

OUT = Path("runs/codec")
EPS = (1e-3, 1e-1)
R = 4
LOOPS_FD = (1, 2, 4, 8)


def graph_targets(A, adj, s1):
    B, N = s1.shape
    hops = np.full((B, N), -1.0)
    wdist = np.full((B, N), -1.0)
    nsp = np.zeros((B, N))
    for b in range(B):
        src = int(np.argmax(s1[b]))
        nb = [[j for j in range(N) if j != i and adj[b, i, j] > 0] for i in range(N)]
        hops[b, src], nsp[b, src], frontier = 0, 1, [src]
        while frontier:
            nxt = []
            for u in frontier:
                for v in nb[u]:
                    if hops[b, v] < 0:
                        hops[b, v] = hops[b, u] + 1
                        nxt.append(v)
                    if hops[b, v] == hops[b, u] + 1:
                        nsp[b, v] += nsp[b, u]
            frontier = nxt
        dist, heap = {src: 0.0}, [(0.0, src)]
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist.get(u, np.inf):
                continue
            for v in nb[u]:
                w = A[b, u, v] if A[b, u, v] > 0 else 1.0
                if d + w < dist.get(v, np.inf):
                    dist[v] = d + w
                    heapq.heappush(heap, (d + w, v))
        for v, d in dist.items():
            wdist[b, v] = d
    return {"hops": hops, "wdist": wdist, "lognsp": np.log1p(nsp), "reach": (hops >= 0).astype(float)}


@torch.no_grad()
def rollout(blk, head, outputs, x, z, loops=Fr.LOOPS):
    from atlas.census.dynamics import readout
    from atlas.census.simulator import census_loop
    net = type("N", (), {"head": head})()
    (name, kind), = outputs
    states, logits = [z], []
    for _ in range(loops):
        z = census_loop(blk, z, x["m"])
        states.append(z)
        logits.append(readout(net, z, kind, name))
    return torch.stack(logits, 1), states


def node_features(states, m):
    out = []
    w = m[:, None, None, :]
    for z in states:
        diag = torch.diagonal(z, dim1=2, dim2=3)
        row = (z * w).sum(3) / w.sum(3).clamp_min(1)
        col = (z * m[:, None, :, None]).sum(2) / m[:, None, :, None].sum(2).clamp_min(1)
        out.append(torch.stack([diag, row, col], 1))
    return torch.stack(out, 1)


@torch.no_grad()
def extract_split(blk, head, outputs, x, dirs):
    from atlas.census.simulator import embed
    z0 = embed(head, x)
    logits, states = rollout(blk, head, outputs, x, z0)
    rec = {"logits": logits, "decisions": logits.argmax(-1), "nodes": node_features(states, x["m"])}
    scale = z0.flatten(1).norm(dim=1)[:, None, None, None]
    fd = []
    for eps in EPS:
        per = []
        for d in dirs:
            step = eps * scale * d / d.norm()
            lp, _ = rollout(blk, head, outputs, x, z0 + step)
            per.append(torch.stack([(lp[:, l - 1] - logits[:, l - 1]) / eps for l in LOOPS_FD], 1))
        fd.append(torch.stack(per, 1))
    rec["fd"] = torch.stack(fd, 1)
    cont = []
    for f in Fr.FAMILIES:
        kind, at = f.split("@")[0], int(f.split("@")[1])
        start = Fr.edit(states[at], np.random.default_rng(1000 + at + 17 * len(kind)), kind)
        lc, _ = rollout(blk, head, outputs, x, start, loops=Fr.LOOPS - at)
        cont.append(lc[:, -1])
    rec["cont"] = torch.stack(cont, 1)
    return rec


def main():
    from safetensors.numpy import load_file
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nets", nargs="+", required=True)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    dev = a.device
    graphs, evals = np.load(OUT / "codec-graphs.npz"), np.load(OUT / "frontier-graphs.npz")
    sizes = json.loads((OUT / "teacher-sizes.json").read_text()) if (OUT / "teacher-sizes.json").exists() else {}
    index = {e["name"]: e for e in json.loads((Fr.TRAJ / "index.json").read_text())}
    (OUT / "evidence").mkdir(parents=True, exist_ok=True)
    for name in a.nets:
        e = index[name]
        flat = load_file(Fr.ZOO / name / "model.safetensors")
        t = {k: torch.from_numpy(np.asarray(v, np.float32)).to(dev) for k, v in flat.items()}
        head = {k: v for k, v in t.items() if not k.startswith("blk/")}
        blk = {k[4:]: v for k, v in t.items() if k.startswith("blk/")}
        outputs = [tuple(o) for o in e["outputs"]]
        gen = torch.Generator().manual_seed(17)
        D, N = blk["a"].shape[0], 16
        dirs = [torch.randn(D, N, N, generator=gen).to(dev) for _ in range(R)]
        arrays = {}
        for split, src, key in (("support", graphs, "train16"), ("query", evals, "eval16")):
            x_all = {k: torch.from_numpy(src[f"{e['task']}/{key}/{k}"]).to(dev) for k in Fr.KEYS}
            n = len(x_all["m"])
            parts = [extract_split(blk, head, outputs, {k: v[i:i + a.batch] for k, v in x_all.items()}, dirs)
                     for i in range(0, n, a.batch)]
            for k in parts[0]:
                v = torch.cat([q[k] for q in parts]).cpu().numpy()
                arrays[f"{split}/{k}"] = v.astype(np.int8 if k == "decisions" else np.float16)
            inp = {k: src[f"{e['task']}/{key}/{k}"] for k in ("A", "adj", "s1", "m")}
            for k, v in inp.items():
                arrays[f"{split}/{k}"] = v
            for k, v in graph_targets(inp["A"], inp["adj"], inp["s1"]).items():
                arrays[f"{split}/target_{k}"] = v.astype(np.float32)
        q = sizes.get(name, {}).get("16")
        meta = {"net": name, "task": e["task"], "outputs": outputs, "families": list(Fr.FAMILIES), "eps": EPS,
                "fd_loops": LOOPS_FD, "directions": R, "qualified_16": None if q is None else
                {"exact_loop8": q["per_loop"][7]["exact"], "settled": q["settled_by_8"]}}
        np.savez_compressed(OUT / "evidence" / f"{e['task']}-{name.rsplit('/', 1)[1]}.npz",
                            meta=np.array(json.dumps(meta)), **arrays)
        print(name, {k: v.shape for k, v in arrays.items() if k.startswith("support/")}, meta["qualified_16"], flush=True)


if __name__ == "__main__":
    main()

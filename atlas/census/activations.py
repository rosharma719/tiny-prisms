"""Functional similarity between graph-algorithm networks: linear CKA of their pair states on shared probe graphs.

All 36 census networks for the 12 CLRS graph tasks read the same inputs (weights, adjacency, positions, a source).
Each runs on one fixed probe set, the Bellman-Ford validation graphs (32 weighted graphs of 16 nodes with a
source), and its pair states z [B, D, N, N] are kept after the input embedding (loop 0) and after loops 1..8.
Samples are the real (u, v) pairs of every graph; features are the 128 channels. Linear CKA is unchanged by any
permutation, or rotation, of the channels, so it compares what the networks compute rather than how their units
happen to be ordered.

    PYTHONPATH=runs/census/src/cold-attention:. runs/census/jax-env/bin/python -m atlas.census.activations

Writes runs/census/graph-cka.npz: names, cka [loops + 1, nets, nets] (index 0 is the embedding).
"""

import json
from pathlib import Path

import numpy as np

ZOO = Path("runs/census/cold-attention")
DATA = Path("runs/census/clrs-data")
OUT = Path("runs/census/graph-cka.npz")
PROBE = ("bellman_ford", "val")
LOOPS = 8


def centered(states, mask):
    x = states.transpose(0, 2, 3, 1)[mask]  # real pairs x channels
    x = x.astype(np.float64)
    return x - x.mean(0)


def cka(gx, gy, cross):
    return float(np.sum(cross**2) / np.sqrt(np.sum(gx**2) * np.sum(gy**2)))


def main():
    import jax
    import jax.numpy as jnp
    from witness_clrs import data as D
    from witness_clrs import model as M
    from witness_clrs import weights as W
    from witness_clrs.tasks import GRAPH_TASKS

    d = D.load_split(DATA / PROBE[0] / f"{PROBE[1]}.npz")
    folders = [f for t in sorted(GRAPH_TASKS) for f in sorted((ZOO / "census" / t).glob("seed*"))]
    names, feats = [], []
    for folder in folders:
        p, cfg = W.load(folder)
        x = D.model_inputs(cfg["model"], d, np.arange(len(d["n"])))
        x = {k: jnp.asarray(v) for k, v in x.items()}
        m = np.asarray(x["m"]) > 0
        mask = m[:, :, None] & m[:, None, :]

        @jax.jit
        def run(p, x):
            e, s = M.start(p, cfg["model"], x)
            out = [s]
            for _ in range(LOOPS):
                s = M.step(p, cfg["model"], x, e, s)
                out.append(s)
            return out

        states = [np.asarray(s) for s in run(p, x)]
        feats.append([centered(s, mask) for s in states])
        names.append(cfg["name"])
        print(cfg["name"], flush=True)
    n = len(names)
    out = np.zeros((LOOPS + 1, n, n))
    for loop in range(LOOPS + 1):
        grams = [f[loop].T @ f[loop] for f in feats]
        for i in range(n):
            for j in range(i, n):
                out[loop, i, j] = out[loop, j, i] = cka(grams[i], grams[j], feats[i][loop].T @ feats[j][loop])
    np.savez(OUT, names=np.array(names), cka=out, probe=np.array(PROBE))
    tasks = [s.split("/")[1] for s in names]
    same = np.array([[a == b for b in tasks] for a in tasks]) & ~np.eye(n, dtype=bool)
    diff = ~np.array([[a == b for b in tasks] for a in tasks])
    summary = {f"loop{k}": {"same_task": float(out[k][same].mean()), "other_task": float(out[k][diff].mean())}
               for k in (0, 1, 4, 8)}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

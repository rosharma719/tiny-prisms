"""Do weight representations track what the networks compute?

Ground truth is functional distance, 1 - linear CKA of pair states on shared probe graphs (activations.py),
over the 36 census networks for the 12 graph tasks. Each representation gives a cosine distance after the
same standardization as analyze.py (across all 90 census networks). Two questions:

- All pairs: Spearman between representation and functional distance over the 630 network pairs, with a
  Mantel test that permutes networks jointly (10,000 permutations).
- Between algorithms: the same on 12 x 12 task-averaged matrices (66 pairs), permuting tasks. This asks for
  structure beyond telling algorithms apart: which algorithms compute similarly.

A partial test removes the loop-0 (embedding) similarity from both before correlating with loop 8.
Functional distance is taken at loop 8 (the census read), averaged over loops 1-8, and at loop 0 (the input
embedding alone) as a control: core-weight representations have no access to the embedding.

    runs/emergence/theta-env/bin/python -m atlas.census.functional
"""

import json

import numpy as np

from .analyze import moments, spectra, standardize
from .invariants import invariants
from .zoo import ZOO, load, shared_core

OUT = ZOO.parent


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def mantel(a, b, rng, permutations=10_000):
    iu = np.triu_indices(len(a), 1)
    observed = spearman(a[iu], b[iu])
    null = []
    for _ in range(permutations):
        q = rng.permutation(len(a))
        null.append(spearman(a[q][:, q][iu], b[iu]))
    return {"spearman": observed, "p": float((1 + sum(v >= observed for v in null)) / (1 + permutations))}


def ranks(x):
    return np.argsort(np.argsort(x)).astype(np.float64)


def residual(y, x):
    """Ranks of y with the linear effect of the ranks of x removed."""
    ry, rx = ranks(y), ranks(x)
    design = np.stack([np.ones_like(rx), rx], 1)
    return ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]


def partial_mantel(a, b, control, rng, permutations=10_000):
    """Spearman of a and b with control partialled out of both; null permutes a's rows and columns."""
    iu = np.triu_indices(len(a), 1)
    rb = residual(b[iu], control[iu])
    observed = float(np.corrcoef(residual(a[iu], control[iu]), rb)[0, 1])
    null = []
    for _ in range(permutations):
        q = rng.permutation(len(a))
        null.append(np.corrcoef(residual(a[q][:, q][iu], control[iu]), rb)[0, 1])
    return {"partial_spearman": observed, "p": float((1 + sum(v >= observed for v in null)) / (1 + permutations))}


def task_mean(dist, tasks):
    names = sorted(set(tasks))
    idx = {t: [i for i, s in enumerate(tasks) if s == t] for t in names}
    out = np.zeros((len(names), len(names)))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            block = dist[np.ix_(idx[a], idx[b])]
            out[i, j] = block[~np.eye(len(idx[a]), dtype=bool)].mean() if a == b else block.mean()
    return out


def main():
    rng = np.random.default_rng(0)
    nets = [n for n in load(("census",))]
    core = shared_core(nets)
    graph = np.load(OUT / "graph-cka.npz")
    order = {n.name: i for i, n in enumerate(nets)}
    pick = [order[s] for s in graph["names"]]
    tasks = [nets[i].task for i in pick]
    reps = {
        "spectra": np.stack([spectra(n.state, core) for n in nets]),
        "moments": np.stack([moments(n.state, core) for n in nets]),
        "invariants": np.stack([invariants(n.state) for n in nets]),
    }
    path = OUT / "theta-embeddings.npz"
    if path.exists():
        data = np.load(path, allow_pickle=True)
        rows = {s: i for i, s in enumerate(data["names"])}
        census = [rows[n.name] for n in nets]
        reps["theta"] = data["theta/core"][census]
        reps["theta_random"] = data["theta_random/core"][census]
    functional = {"loop8": 1 - graph["cka"][8], "loops1-8": 1 - graph["cka"][1:].mean(0), "loop0": 1 - graph["cka"][0]}
    report = {"networks": len(pick), "tasks": sorted(set(tasks)), "probe": [str(s) for s in graph["probe"]]}
    for name, x in reps.items():
        z = standardize(x)[pick]
        dist = 1 - z @ z.T
        report[name] = {}
        for f, target in functional.items():
            report[name][f] = {
                "all_pairs": mantel(dist, target, rng),
                "between_algorithms": mantel(task_mean(dist, tasks), task_mean(target, tasks), rng),
            }
        control = task_mean(functional["loop0"], tasks)
        report[name]["between_algorithms_loop8_given_loop0"] = partial_mantel(
            task_mean(dist, tasks), task_mean(functional["loop8"], tasks), control, rng)
        print(name, json.dumps({f: (round(v["all_pairs"]["spearman"], 3), round(v["between_algorithms"]["spearman"], 3),
                                    round(v["between_algorithms"]["p"], 4)) for f, v in report[name].items()
                                if "all_pairs" in v}),
              json.dumps(report[name]["between_algorithms_loop8_given_loop0"]), flush=True)
    (OUT / "functional-report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

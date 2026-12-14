"""Align graph-task census networks to one reference by activation matching, then re-encode with Theta.

A canonical order (symmetry.canonical) is not a correspondence. Here each network's units are matched to a
reference network's by how they respond on the shared probe graphs (activations.py's Bellman-Ford validation
set): Hungarian matching on correlation, within each verified symmetry group. Residual channels use the pair
states; count pairs and witness channels use the test scores xa = a . norm(z) + ba; MLP units use
gelu(f1 . norm(z) + bf1) on the next state (an approximation of the MLP input, adequate for matching). The
matched reordering is an exact symmetry, so the aligned network computes what the original does.

    record (JAX env):  PYTHONPATH=runs/census/src/cold-attention:. runs/census/jax-env/bin/python -m atlas.census.align record
    embed (Theta env): runs/emergence/theta-env/bin/python -m atlas.census.align embed
"""

import json
import sys
from pathlib import Path

import numpy as np

ZOO = Path("runs/census/cold-attention")
DATA = Path("runs/census/clrs-data")
OUT = Path("runs/census")
REFERENCE = "census/bfs/seed0"
SAMPLES = 4096
LOOPS = 8


def record():
    import jax
    import jax.numpy as jnp
    from witness_clrs import data as D
    from witness_clrs import model as M
    from witness_clrs import weights as W
    from witness_clrs.tasks import GRAPH_TASKS

    from .activations import PROBE

    d = D.load_split(DATA / PROBE[0] / f"{PROBE[1]}.npz")
    folders = [f for t in sorted(GRAPH_TASKS) for f in sorted((ZOO / "census" / t).glob("seed*"))]
    rng = np.random.default_rng(0)
    out = {}
    pick = None
    for folder in folders:
        p, cfg = W.load(folder)
        x = {k: jnp.asarray(v) for k, v in D.model_inputs(cfg["model"], d, np.arange(len(d["n"]))).items()}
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

        b = {k: np.asarray(v, np.float64) for k, v in p["blk"].items()}
        res, tests, mlp = [], [], []
        for loop, z in enumerate(np.asarray(s) for s in run(p, x)):
            z = z.transpose(0, 2, 3, 1)[mask]  # pairs x D
            t = (z - z.mean(1, keepdims=True)) / np.sqrt(z.var(1, keepdims=True) + 1e-6)
            if loop < LOOPS:
                res.append(z)
                tests.append(t @ b["a"] + b["ba"])
            if loop > 0:
                u = t @ b["f1"] + b["bf1"]
                mlp.append(0.5 * u * (1 + np.tanh(0.7978845608 * (u + 0.044715 * u**3))))
        res, tests, mlp = (np.concatenate(v) for v in (res, tests, mlp))
        if pick is None:
            pick = np.sort(rng.choice(len(res), SAMPLES, replace=False))
        name = json.loads((folder / "config.json").read_text())["name"]
        out[f"{name}|res"] = res[pick].astype(np.float32)
        out[f"{name}|tests"] = tests[pick].astype(np.float32)
        out[f"{name}|mlp"] = mlp[pick].astype(np.float32)
        print(name, flush=True)
    np.savez(OUT / "align-activations.npz", **out)


def match(x, y):
    """Permutation q with y[:, q] best matching x by correlation (Hungarian)."""
    from scipy.optimize import linear_sum_assignment

    zx = (x - x.mean(0)) / (x.std(0) + 1e-8)
    zy = (y - y.mean(0)) / (y.std(0) + 1e-8)
    corr = zx.T @ zy / len(x)
    rows, cols = linear_sum_assignment(-corr)
    return cols[np.argsort(rows)], float(corr[rows, cols].mean())


def embed():
    import torch
    from safetensors.numpy import load_file
    from theta import WeightSpacePipeline

    from .analyze import raw, retrieval, spectra, standardize
    from .embed import THETA, THETA_REVISION, embedding, table
    from .functional import mantel, partial_mantel, task_mean
    from .symmetry import apply
    from .zoo import convert, load, shared_core

    torch.set_num_threads(4)
    acts = np.load(OUT / "align-activations.npz")
    names = sorted({k.split("|")[0] for k in acts.files})
    graph = np.load(OUT / "graph-cka.npz")
    assert sorted(graph["names"]) == names
    names = list(graph["names"])
    core = shared_core(load(("census",)))
    pipe = WeightSpacePipeline.from_pretrained(THETA, revision=THETA_REVISION, local_files_only=True)
    vectors = table()
    ref = {g: acts[f"{REFERENCE}|{g}"] for g in ("res", "tests", "mlp")}
    h = 64
    rows = {"theta_aligned": [], "raw_aligned": [], "theta": [], "spectra": []}
    quality = {}
    for name in names:
        _, task, seed = name.split("/")
        flat = load_file(ZOO / "census" / task / seed / "model.safetensors")
        r, qr = match(ref["res"], acts[f"{name}|res"])
        mlp, qm = match(ref["mlp"], acts[f"{name}|mlp"])
        own = acts[f"{name}|tests"]
        witness, qw = match(ref["tests"][:, h:], own[:, h:])
        # Count pairs move as units: match on the pair's two channels together.
        pairs, qc = match(ref["tests"][:, 0:h:2] + ref["tests"][:, 1:h:2], own[:, 0:h:2] + own[:, 1:h:2])
        quality[name] = {"residual": qr, "mlp": qm, "witness": qw, "count": qc}
        state = convert(apply(flat, mlp=mlp, pairs=pairs, witness=witness, residual=r))
        plain = convert(flat)
        rows["theta_aligned"].append(embedding(pipe, {k: state[k] for k in core}, vectors))
        rows["raw_aligned"].append(raw(state, core))
        rows["theta"].append(embedding(pipe, {k: plain[k] for k in core}, vectors))
        rows["spectra"].append(spectra(plain, core))
        print(name, json.dumps({k: round(v, 3) for k, v in quality[name].items()}), flush=True)
    tasks = [n.split("/")[1] for n in names]
    seeds = np.array([n.split("/")[2] for n in names])
    rng = np.random.default_rng(0)
    loop8, loop0 = 1 - graph["cka"][8], 1 - graph["cka"][0]
    report = {"reference": REFERENCE, "networks": len(names), "chance_top1": 2 / (len(names) - 1),
              "match_quality": quality}
    for key, x in rows.items():
        z = standardize(np.stack(x))
        hits, ap = retrieval(z, z, tasks, tasks, True)
        sims = z @ z.T
        np.fill_diagonal(sims, -np.inf)
        dist = 1 - z @ z.T
        report[key] = {
            "top1": float(hits.mean()), "map": ap,
            "nearest_same_seed": float((seeds[sims.argmax(1)] == seeds).mean()),
            "all_pairs_loop8": mantel(dist, loop8, rng),
            "between_algorithms_loop8": mantel(task_mean(dist, tasks), task_mean(loop8, tasks), rng),
            "between_algorithms_loop8_given_loop0": partial_mantel(
                task_mean(dist, tasks), task_mean(loop8, tasks), task_mean(loop0, tasks), rng),
        }
        r = report[key]
        print(key, round(r["top1"], 3), round(r["map"], 3), "same-seed", round(r["nearest_same_seed"], 3),
              "| all", round(r["all_pairs_loop8"]["spearman"], 3), "between", round(r["between_algorithms_loop8"]["spearman"], 3),
              "partial", round(r["between_algorithms_loop8_given_loop0"]["partial_spearman"], 3),
              round(r["between_algorithms_loop8_given_loop0"]["p"], 4), flush=True)
    (OUT / "align-report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    {"record": record, "embed": embed}[sys.argv[1]]()

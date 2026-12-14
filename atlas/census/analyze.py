"""Phase 06A analysis: does a network's weight representation say which algorithm it computes?

Fixed before the embeddings were inspected:
- Every representation is z-scored per dimension across the comparison's networks, then compared
  by cosine similarity. Retrieval is nearest neighbor excluding the query itself.
- Baselines on the same tensors: singular-value spectra and quantiles (permutation invariant),
  per-tensor moments, and the raw flattened weights.
- Paired tests are exact two-sided McNemar tests on per-query top-1 correctness. Queries share
  algorithms (three seeds each), so an algorithm-level sign test is also reported.
- Category structure uses the CLRS-30 paper's eight categories, with a label-permutation test
  over algorithms (10,000 permutations).
- Seeds share initialization across algorithms (each raw nearest neighbor is the same seed on a
  different algorithm), so a secondary protocol subtracts each representation's per-seed mean
  before standardizing. It is applied identically to every method; the gate uses the primary one.
- Pass rule (protocol 06A): released Theta beats both random Theta and the best baseline by at
  least 15 points of core-only top-1, with p < 0.05 against each.

    runs/emergence/theta-env/bin/python -m atlas.census.analyze
"""

import json
from math import comb

import numpy as np

from .zoo import CATEGORY, ZOO, load

OUT = ZOO.parent


def spectra(state, names):
    parts = []
    for k in names:
        t = state[k].numpy().astype(np.float64)
        if t.ndim == 2:
            s = np.linalg.svd(t, compute_uv=False)
            parts += [np.linalg.norm(t), *(s[:16] / (np.linalg.norm(t) + 1e-12))]
        else:
            parts += [np.linalg.norm(t), t.mean(), t.std(), *np.quantile(t, np.linspace(0, 1, 9))]
    return np.array(parts)


def moments(state, names):
    parts = []
    for k in names:
        t = state[k].numpy().astype(np.float64).ravel()
        c = t - t.mean()
        sd = c.std() + 1e-12
        parts += [t.mean(), sd, np.abs(t).mean(), np.abs(t).max(), (c**4).mean() / sd**4]
    return np.array(parts)


def raw(state, names):
    return np.concatenate([state[k].numpy().ravel() for k in names]).astype(np.float64)


def standardize(x):
    x = np.asarray(x, dtype=np.float64)
    sd = x.std(0)
    z = (x - x.mean(0)) / np.where(sd > 1e-12, sd, 1)
    return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)


def seed_center(x, seeds):
    x = np.asarray(x, dtype=np.float64).copy()
    for s in set(seeds):
        idx = [i for i, v in enumerate(seeds) if v == s]
        x[idx] -= x[idx].mean(0)
    return x


def mcnemar(a, b):
    """Exact two-sided McNemar p for paired binary outcomes a and b."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    only_a = int(np.sum(a & ~b))
    only_b = int(np.sum(~a & b))
    n = only_a + only_b
    if n == 0:
        return 1.0, only_a, only_b
    tail = sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail), only_a, only_b


def retrieval(queries, gallery, q_labels, g_labels, same_set):
    """Top-1 correctness per query and mean average precision."""
    sims = queries @ gallery.T
    if same_set:
        np.fill_diagonal(sims, -np.inf)
    top1, aps = [], []
    for i, row in enumerate(sims):
        order = np.argsort(-row)
        if same_set:
            order = order[order != i]
        hits = np.array([g_labels[j] == q_labels[i] for j in order])
        top1.append(bool(hits[0]))
        ranks = np.flatnonzero(hits) + 1
        aps.append(np.mean(np.arange(1, len(ranks) + 1) / ranks) if len(ranks) else 0.0)
    return np.array(top1), float(np.mean(aps))


def algorithm_sign(a, b, labels):
    """Per algorithm, compare the number of correct queries; exact sign test over non-ties."""
    wins = losses = 0
    for task in sorted(set(labels)):
        idx = [i for i, t in enumerate(labels) if t == task]
        d = int(a[idx].sum()) - int(b[idx].sum())
        wins += d > 0
        losses += d < 0
    p, _, _ = mcnemar(np.array([True] * wins + [False] * losses, dtype=bool),
                      np.array([False] * wins + [True] * losses, dtype=bool))
    return {"wins": wins, "losses": losses, "p": p}


def category_auc(x, tasks, rng, permutations=10_000):
    algos = sorted(set(tasks))
    means = standardize(np.stack([x[[i for i, t in enumerate(tasks) if t == a]].mean(0) for a in algos]))
    sims = means @ means.T
    iu = np.triu_indices(len(algos), 1)
    values = sims[iu]

    def auc(labels):
        same = np.array([labels[i] == labels[j] for i, j in zip(*iu, strict=True)])
        pos, neg = values[same], values[~same]
        return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())

    labels = [CATEGORY[a] for a in algos]
    observed = auc(labels)
    null = [auc(list(rng.permutation(labels))) for _ in range(permutations)]
    return {"auc": observed, "p": float((1 + sum(v >= observed for v in null)) / (1 + permutations))}


def score_prediction(x, tasks, scores, k=10, alpha=1.0):
    """Leave-one-algorithm-out ridge on the top principal components; Spearman of predictions."""
    from scipy.stats import spearmanr

    x = np.asarray(x, dtype=np.float64)
    preds = np.zeros(len(scores))
    for task in sorted(set(tasks)):
        test = np.array([t == task for t in tasks])
        xt = x[~test]
        mu, sd = xt.mean(0), xt.std(0) + 1e-12
        z = (xt - mu) / sd
        u, s, vt = np.linalg.svd(z, full_matrices=False)
        basis = vt[:k].T
        f = z @ basis
        y = scores[~test]
        w = np.linalg.solve(f.T @ f + alpha * np.eye(k), f.T @ (y - y.mean()))
        preds[test] = ((x[test] - mu) / sd) @ basis @ w + y.mean()
    rho, p = spearmanr(preds, scores)
    return {"spearman": float(rho), "p": float(p)}


def main():
    rng = np.random.default_rng(0)
    nets = load()
    data = np.load(OUT / "theta-embeddings.npz", allow_pickle=True)
    names = list(data["names"])
    assert names == [n.name for n in nets]
    core, shared = list(data["core"]), list(data["shared"])
    census = [i for i, n in enumerate(nets) if n.block == "census"]
    compare = [i for i, n in enumerate(nets) if n.block == "compare_first"]
    tasks = [n.task for n in nets]
    report = {"networks": len(nets), "census": len(census), "compare_first": len(compare),
              "core_tensors": core, "shared_tensors": shared}

    def reps(view, idx, tensors):
        out = {
            "theta": data[f"theta/{view}"][idx],
            "theta_random": data[f"theta_random/{view}"][idx],
        }
        if tensors is not None:
            out["spectra"] = np.stack([spectra(nets[i].state, tensors) for i in idx])
            out["moments"] = np.stack([moments(nets[i].state, tensors) for i in idx])
            out["raw"] = np.stack([raw(nets[i].state, tensors) for i in idx])
        return out

    def within(view, tensors, centered=False):
        idx = census
        labels = [tasks[i] for i in idx]
        seeds = [nets[i].seed for i in idx]
        result, hits = {}, {}
        for name, x in reps(view, idx, tensors).items():
            z = standardize(seed_center(x, seeds) if centered else x)
            hits[name], ap = retrieval(z, z, labels, labels, True)
            result[name] = {"top1": float(hits[name].mean()), "map": ap}
        for name in hits:
            if name != "theta":
                p, a, b = mcnemar(hits["theta"], hits[name])
                result[name]["vs_theta"] = {"p": p, "theta_only": a, "other_only": b,
                                            "algorithm_sign": algorithm_sign(hits["theta"], hits[name], labels)}
        result["chance_top1"] = 2 / (len(idx) - 1)
        return result

    def across(view, tensors):
        labels_q = [tasks[i] for i in compare]
        labels_g = [tasks[i] for i in census]
        rq = reps(view, compare, tensors)
        rg = reps(view, census, tensors)
        result, hits = {}, {}
        for name in rq:
            z = standardize(np.concatenate([rq[name], rg[name]]))
            hits[name], ap = retrieval(z[: len(compare)], z[len(compare):], labels_q, labels_g, False)
            result[name] = {"top1": float(hits[name].mean()), "map": ap}
        for name in hits:
            if name != "theta":
                p, a, b = mcnemar(hits["theta"], hits[name])
                result[name]["vs_theta"] = {"p": p, "theta_only": a, "other_only": b}
        result["chance_top1"] = 3 / len(census)
        return result

    report["within_census"] = {"core": within("core", core), "full": within("full", None),
                               "core_seed_centered": within("core", core, centered=True)}
    report["across_blocks"] = {"shared_core": across("shared", shared), "full": across("full", None)}
    census_tasks = [tasks[i] for i in census]
    report["categories"] = {
        name: category_auc(x, census_tasks, rng)
        for name, x in reps("core", census, core).items()
    }
    scores = np.array([nets[i].score for i in census])
    report["score_prediction"] = {
        name: score_prediction(x, census_tasks, scores)
        for name, x in reps("core", census, core).items()
    }
    core_result = report["within_census"]["core"]
    best_baseline = max(("spectra", "moments", "raw"), key=lambda k: core_result[k]["top1"])
    margin = core_result["theta"]["top1"] - max(core_result["theta_random"]["top1"], core_result[best_baseline]["top1"])
    report["gate"] = {
        "best_baseline": best_baseline,
        "margin_points": 100 * margin,
        "passed": bool(margin >= 0.15 and core_result["theta_random"]["vs_theta"]["p"] < 0.05
                       and core_result[best_baseline]["vs_theta"]["p"] < 0.05
                       and core_result["theta"]["top1"] > core_result[best_baseline]["top1"]),
    }
    (OUT / "census-report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("within_census", "across_blocks", "gate")}, indent=1))


if __name__ == "__main__":
    main()

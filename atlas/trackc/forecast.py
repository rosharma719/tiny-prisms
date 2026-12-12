"""Track C / Track B forecasting of plateau escape (ITERATION_2_PLAN.md, Track C addendum).

    .venv/bin/python -m atlas.trackc.forecast features --set discovery      # cache checkpoint features
    .venv/bin/python -m atlas.trackc.forecast fit                          # fit and freeze on discovery
    .venv/bin/python -m atlas.trackc.forecast features --set confirmation
    .venv/bin/python -m atlas.trackc.forecast evaluate                     # confirmation, within condition

`fit` uses discovery data only and writes frozen models; `evaluate` refuses to refit.
"""

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from ..stage2.common import cpu_setup, write_results
from ..stage9.extended import save
from .features import extract

DISCOVERY = Path("runs/stage9_extended")
CONFIRMATION = Path("runs/trackc_confirm")
OUTPUT = Path("runs/trackc")
PREDICTION_STEPS = (2_500, 5_000, 7_500, 10_000, 15_000, 20_000, 30_000)
DISCOVERY_WINDOW = (2_000, 30_000)
INTERVAL = 2_500
THRESHOLD = 0.9
PENALTIES = (0.01, 0.1, 1.0, 10.0)
FOLDS = 5
BOOTSTRAP = 2_000
CONFIRMATION_CONDITIONS = {"C1": (16, 0.01, 0.01), "C2": (48, 0.003, 0.1), "C3": (48, 0.003, 0.01)}
SETS = {
    "F0": ["config"], "F1": ["config", "geometry"], "F2": ["config", "gradient", "optimization"],
    "F3": ["config", "activation"], "F4": ["config", "behavioral"],
    "F5": ["config", "geometry", "gradient", "optimization", "activation", "behavioral"],
    "F6": ["config", "mechanistic"],
    "F7": ["config", "geometry", "gradient", "optimization", "activation", "behavioral", "mechanistic"],
    "F8": ["config", "theta"], "F9": ["config", "geometry", "gradient", "optimization", "activation", "behavioral",
                                      "mechanistic", "theta"],
    "Fraw": ["config", "rawpca"], "Frandom": ["config", "thetarandom"],
}
NON_MECHANISTIC = ("F0", "F1", "F2", "F3", "F4", "F5")
MECHANISTIC = ("F6", "F7")
THETA_SETS = ("F8", "F9")
NON_THETA = ("F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "Fraw", "Frandom")


@dataclass
class Run:
    run_id: str
    width: int
    rate: float
    decay: float
    budget: int
    trace: list
    checkpoints: dict = field(default_factory=dict)  # step -> path

    def event(self, key):
        return next((r["step"] for r in self.trace if r[key] is not None and r[key] >= THRESHOLD), None)

    @property
    def condition(self):
        return (self.width, self.rate, self.decay)


def _rows(path):
    return [r for r in pq.read_table(path).to_pylist() if r["set"] == "validation"]


def _checkpoints(folder):
    return {int(p.stem[4:]): p for p in folder.glob("step*.pt")}


def discovery_runs():
    """24 distinct discovery runs. `reproduce` runs are prefixes of `extended` width-48 runs, and the
    width-16 `extended` runs are the first half of the resumed `sweep-lr0.003` runs, so they are merged."""
    runs = []
    for row_set, condition, width, rate, decay in (
            ("width48", "extended", 48, 0.003, 0.01), ("width48", "decay0.1", 48, 0.003, 0.1),
            ("width48", "decay1.0", 48, 0.003, 1.0)):
        rows = [r for r in _rows(DISCOVERY / f"{row_set}.parquet") if r["condition"] == condition]
        for seed in sorted({r["seed"] for r in rows}):
            trace = sorted((r for r in rows if r["seed"] == seed), key=lambda r: r["step"])
            runs.append(Run(f"{condition}-w{width}-s{seed}", width, rate, decay, trace[-1]["step"], trace,
                            _checkpoints(DISCOVERY / "checkpoints" / f"{condition}-w{width}-s{seed}")))
    first = _rows(DISCOVERY / "width16.parquet")
    for table, prefix in (("sweep16", "sweep"), ("confirm16", "confirm")):
        rows = _rows(DISCOVERY / f"{table}.parquet")
        for rate, seed in sorted({(r["rate"], r["seed"]) for r in rows}):
            name = f"{prefix}-lr{rate:g}-w16-s{seed}"
            trace = [r for r in rows if r["rate"] == rate and r["seed"] == seed]
            checkpoints = _checkpoints(DISCOVERY / "checkpoints" / name)
            if prefix == "sweep" and rate == 0.003:
                trace += [r for r in first if r["seed"] == seed and r["step"] < 50_000]
                checkpoints = {**_checkpoints(DISCOVERY / "checkpoints" / f"extended-w16-s{seed}"), **checkpoints}
            trace = sorted(trace, key=lambda r: r["step"])
            runs.append(Run(name, 16, rate, 0.01, trace[-1]["step"], trace, checkpoints))
    return runs


def confirmation_runs():
    runs = []
    for tag, (width, rate, decay) in CONFIRMATION_CONDITIONS.items():
        rows = _rows(CONFIRMATION / f"{tag}.parquet")
        for seed in sorted({r["seed"] for r in rows}):
            name = f"{tag}-lr{rate:g}-w{width}-s{seed}"
            trace = sorted((r for r in rows if r["seed"] == seed), key=lambda r: r["step"])
            runs.append(Run(name, width, rate, decay, trace[-1]["step"], trace,
                            _checkpoints(CONFIRMATION / "checkpoints" / name)))
    return runs


def prediction_steps(run, discovery):
    if discovery:
        return sorted(s for s in run.checkpoints if DISCOVERY_WINDOW[0] <= s <= DISCOVERY_WINDOW[1])
    return [s for s in PREDICTION_STEPS if s in run.checkpoints]


def _slope(points):
    if len(points) < 2:
        return 0.0
    x, y = np.array([p[0] for p in points], float), np.array([p[1] for p in points], float)
    return float(np.polyfit(x / 1e4, y, 1)[0])


def trace_features(run, step):
    seen = [r for r in run.trace if r["step"] <= step]
    last = seen[-3:]
    losses = [(r["step"], r["train_loss"]) for r in last if r.get("train_loss") is not None]
    algebra = [(r["step"], r["local_algebra"]) for r in last]
    paired = [(r["step"], r["worst_paired"]) for r in last]
    now = seen[-1]
    slope = _slope(algebra)
    remaining = (THRESHOLD - now["local_algebra"]) / slope if slope > 1e-9 else 1e3
    return {"config/step": step / 1e4, "config/width": run.width, "config/log_rate": math.log10(run.rate),
            "config/decay": run.decay,
            "optimization/train_loss": losses[-1][1] if losses else float("nan"),
            "optimization/train_loss_slope": _slope(losses),
            "behavioral/local_algebra": now["local_algebra"], "behavioral/paired": now["worst_paired"],
            "behavioral/best_algebra": max(r["local_algebra"] for r in seen),
            "behavioral/best_paired": max(r["worst_paired"] for r in seen),
            "behavioral/algebra_slope": slope, "behavioral/paired_slope": _slope(paired),
            "behavioral/log_extrapolated_updates": math.log1p(max(0.0, min(remaining, 1e3)))}


def cache_features(runs, path, discovery):
    """Checkpoint features (cheap, ~0.05 CPU s each) for every prediction step and every T3 anchor."""
    rows = []
    for run in runs:
        steps = set(prediction_steps(run, discovery))
        anchor = t3_anchor(run)
        if anchor is not None:
            steps.add(anchor)
        for step in sorted(steps):
            state = torch.load(run.checkpoints[step], weights_only=True)["model"]
            rows.append({"run_id": run.run_id, "step": step, **extract(state, run.width)})
    save(path, rows)


def t3_anchor(run):
    a = run.event("local_algebra")
    if a is None:
        return None
    before = [s for s in run.checkpoints if s <= a]
    return max(before) if before else None


def load_features(path):
    return {(r["run_id"], r["step"]): r for r in pq.read_table(path).to_pylist()}


def family(name):
    return name.split("/")[0]


# ---------- models ----------

def fit_logistic(x, y, penalty, weights=None):
    x = torch.as_tensor(x, dtype=torch.double)
    y = torch.as_tensor(y, dtype=torch.double)
    w = torch.zeros(x.shape[1], dtype=torch.double, requires_grad=True)
    b = torch.zeros((), dtype=torch.double, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, b], max_iter=500, tolerance_grad=1e-9, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y) + penalty * (w ** 2).sum() / len(y)
        loss.backward()
        return loss

    optimizer.step(closure)
    return w.detach().numpy(), float(b.detach())


def logits(model, x):
    w, b = model
    return np.asarray(x, float) @ w + b


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def person_period(examples, horizon_bins):
    """Expand (features, start, event, budget) into discrete-time hazard rows with interval indicators."""
    xs, ys, index = [], [], []
    for i, (x, start, event, budget) in enumerate(examples):
        for j in range(1, (budget - start) // INTERVAL + 1):
            low, high = start + (j - 1) * INTERVAL, start + j * INTERVAL
            indicator = np.zeros(horizon_bins)
            indicator[min(j, horizon_bins) - 1] = 1
            xs.append(np.concatenate([x, indicator]))
            happened = event is not None and low < event <= high
            ys.append(float(happened))
            index.append((i, j))
            if happened:
                break
    return np.array(xs), np.array(ys), index


def survival_curve(model, x, start, budget, horizon_bins):
    curve, alive = [], 1.0
    for j in range(1, (budget - start) // INTERVAL + 1):
        indicator = np.zeros(horizon_bins)
        indicator[min(j, horizon_bins) - 1] = 1
        alive *= 1 - sigmoid(logits(model, np.concatenate([x, indicator])[None]))[0]
        curve.append(alive)
    return np.array(curve)


def brier(curve, start, event):
    times = start + INTERVAL * np.arange(1, len(curve) + 1)
    observed = np.array([1.0 if event is None or event > t else 0.0 for t in times])
    return float(((observed - curve) ** 2).mean()) if len(curve) else float("nan")


def auroc(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels, bool)
    pos, neg = scores[labels], scores[~labels]
    if not len(pos) or not len(neg):
        return float("nan")
    greater = (pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()
    return float(greater / (len(pos) * len(neg)))


# ---------- datasets ----------

def examples(runs, features, discovery, target):
    """Rows of (run, step, feature dict, start, event, budget) for T1/T2 (risk set) or T3."""
    out = []
    for run in runs:
        a, b = run.event("local_algebra"), run.event("worst_paired")
        if target == "T3":
            anchor = t3_anchor(run)
            if anchor is None or (run.run_id, anchor) not in features:
                continue
            out.append((run, anchor, {**features[(run.run_id, anchor)], **trace_features(run, anchor)}, anchor, b))
            continue
        for step in prediction_steps(run, discovery):
            if a is not None and a <= step:
                continue  # already escaped: not in the risk set
            out.append((run, step, {**features[(run.run_id, step)], **trace_features(run, step)}, step, a))
    return out


def matrix(rows, columns, stats=None):
    x = np.array([[float(r[2].get(c, float("nan"))) for c in columns] for r in rows])
    if stats is None:
        mean, std = np.nanmean(x, 0), np.nanstd(x, 0)
        std[~np.isfinite(std) | (std < 1e-9)] = 1.0
        mean[~np.isfinite(mean)] = 0.0
        stats = (mean, std)
    x = (x - stats[0]) / stats[1]
    x[~np.isfinite(x)] = 0.0
    return x, stats


def columns_for(set_name, sample):
    families = set(SETS[set_name])
    return sorted(k for k in sample if "/" in k and family(k) in families)


def project(vector, mean, components, size=16):
    """Project onto the leading principal components, zero-padded to a fixed size."""
    out = np.zeros(size)
    values = (vector - mean) @ components[:size].T
    out[:len(values)] = values
    return out


def raw_weights(row):
    state = torch.load(row[0].checkpoints[row[1]], weights_only=True)["model"]
    return torch.cat([v.flatten().float() for v in state.values()]).numpy()


def add_projections(rows, discovery_rows, theta=None):
    """PCA of raw weights (per width, fitted on discovery) and of Theta embeddings when available."""
    for width in sorted({r[0].width for r in discovery_rows}):
        fit = np.array([raw_weights(r) for r in discovery_rows if r[0].width == width])
        mean = fit.mean(0)
        _, _, components = np.linalg.svd(fit - mean, full_matrices=False)
        for r in rows:
            if r[0].width == width:
                projected = project(raw_weights(r), mean, components)
                r[2].update({f"rawpca/{i}": v for i, v in enumerate(projected)})
    for key, prefix in (("theta", "theta"), ("theta_random", "thetarandom")):
        if theta is None or key not in theta:
            continue
        table = theta[key]
        fit = np.array([table[(r[0].run_id, r[1])] for r in discovery_rows if (r[0].run_id, r[1]) in table])
        if not len(fit):
            continue
        mean = fit.mean(0)
        _, _, components = np.linalg.svd(fit - mean, full_matrices=False)
        for r in rows:
            if (r[0].run_id, r[1]) in table:
                projected = project(np.array(table[(r[0].run_id, r[1])]), mean, components)
                r[2].update({f"{prefix}/{i}": v for i, v in enumerate(projected)})


def folds(rows):
    ids = sorted({r[0].run_id for r in rows})
    order = np.random.default_rng(94000).permutation(len(ids))
    fold = {ids[i]: k % FOLDS for k, i in enumerate(order)}
    return np.array([fold[r[0].run_id] for r in rows])


def train(rows, columns, target, penalty):
    x, stats = matrix(rows, columns)
    if target == "T1":
        y = np.array([r[4] is not None for r in rows], float)
        return fit_logistic(x, y, penalty), stats
    bins = max((r[0].budget - r[3]) // INTERVAL for r in rows)
    xs, ys, _ = person_period([(x[i], r[3], r[4], r[0].budget) for i, r in enumerate(rows)], bins)
    return fit_logistic(xs, ys, penalty), stats, bins


def predict(model, rows, columns, target):
    x, _ = matrix(rows, columns, model[1])
    if target == "T1":
        return [float(v) for v in logits(model[0], x)]
    return [brier(survival_curve(model[0], x[i], r[3], r[0].budget, model[2]), r[3], r[4]) for i, r in enumerate(rows)]


def cv_loss(rows, columns, target, penalty):
    fold = folds(rows)
    losses = []
    for k in range(FOLDS):
        train_rows = [r for r, f in zip(rows, fold) if f != k]
        test_rows = [r for r, f in zip(rows, fold) if f == k]
        if not test_rows or not train_rows:
            continue
        model = train(train_rows, columns, target, penalty)
        if target == "T1":
            y = np.array([r[4] is not None for r in test_rows], float)
            p = np.clip(sigmoid(np.array(predict(model, test_rows, columns, target))), 1e-6, 1 - 1e-6)
            losses.extend(-(y * np.log(p) + (1 - y) * np.log(1 - p)))
        else:
            losses.extend(predict(model, test_rows, columns, target))
    return float(np.nanmean(losses))


def bootstrap(values_by_run, statistic, seed=94100):
    ids = sorted(values_by_run)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(BOOTSTRAP):
        sample = [values_by_run[ids[i]] for i in rng.integers(len(ids), size=len(ids))]
        value = statistic([v for group in sample for v in group])
        if np.isfinite(value):
            estimates.append(value)
    return (float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))) if estimates else (None, None)


def load_theta():
    """Embeddings from atlas.thetabridge.embed, keyed by encoder then (run_id, step)."""
    table = {}
    for name in ("discovery", "confirmation"):
        path = OUTPUT / f"theta_{name}.parquet"
        if path.exists():
            for r in pq.read_table(path).to_pylist():
                table.setdefault(r["encoder"], {})[(r["run_id"], r["step"])] = r["embedding"]
    return table or None


def fit_command(args):
    features = load_features(OUTPUT / "features_discovery.parquet")
    runs = discovery_runs()
    theta = load_theta()
    frozen = {}
    for target in ("T1", "T2", "T3"):
        rows = examples(runs, features, True, target)
        add_projections(rows, rows, theta)
        for name in SETS:
            columns = columns_for(name, rows[0][2])
            if {family(c) for c in columns} != set(SETS[name]):
                continue  # a family is unavailable (e.g. Theta embeddings not yet computed)
            scores = {p: cv_loss(rows, columns, target, p) for p in PENALTIES}
            penalty = min(scores, key=scores.get)
            frozen[f"{target}/{name}"] = {"penalty": penalty, "columns": columns, "cv": scores}
            print(f"{target} {name}: penalty {penalty}, discovery CV {scores[penalty]:.4f} ({len(columns)} features, "
                  f"{len(rows)} rows, {len({r[0].run_id for r in rows})} runs)", flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "frozen.json").write_text(json.dumps(frozen, indent=1) + "\n")


def evaluate_command(args):
    frozen = json.loads((OUTPUT / "frozen.json").read_text())
    discovery_features = load_features(OUTPUT / "features_discovery.parquet")
    confirmation_features = load_features(OUTPUT / "features_confirmation.parquet")
    theta = load_theta()
    discovery, confirmation = discovery_runs(), confirmation_runs()
    results = []
    for key, spec in frozen.items():
        target, name = key.split("/")
        train_rows = examples(discovery, discovery_features, True, target)
        test_rows = examples(confirmation, confirmation_features, False, target)
        add_projections(train_rows, train_rows, theta)
        add_projections(test_rows, train_rows, theta)
        model = train(train_rows, spec["columns"], target, spec["penalty"])
        values = predict(model, test_rows, spec["columns"], target)
        for tag, condition in CONFIRMATION_CONDITIONS.items():
            chosen = [(r, v) for r, v in zip(test_rows, values) if r[0].condition == condition]
            if not chosen:
                continue
            by_run = {}
            for r, v in chosen:
                by_run.setdefault(r[0].run_id, []).append((v, r[4] is not None))
            if target == "T1":
                stat = lambda pairs: auroc([p[0] for p in pairs], [p[1] for p in pairs])
            else:
                stat = lambda pairs: float(np.nanmean([p[0] for p in pairs]))
            flat = [p for group in by_run.values() for p in group]
            low, high = bootstrap(by_run, stat)
            results.append({"target": target, "set": name, "condition": tag, "value": stat(flat), "low": low,
                            "high": high, "rows": len(flat), "runs": len(by_run),
                            "positives": sum(p[1] for p in flat)})
    write_results(OUTPUT / "confirmation_results.parquet", results)
    for r in results:
        print(f"{r['target']} {r['set']:7s} {r['condition']}: {r['value']:.4f} [{r['low']}, {r['high']}] "
              f"rows {r['rows']} runs {r['runs']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("features", "fit", "evaluate"))
    parser.add_argument("--set", choices=("discovery", "confirmation"), default="discovery")
    args = parser.parse_args()
    cpu_setup()
    if args.command == "features":
        runs = discovery_runs() if args.set == "discovery" else confirmation_runs()
        cache_features(runs, OUTPUT / f"features_{args.set}.parquet", args.set == "discovery")
    elif args.command == "fit":
        fit_command(args)
    else:
        evaluate_command(args)


if __name__ == "__main__":
    main()

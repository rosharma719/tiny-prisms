"""Track C positive control: forecasting grokking in modular addition (ITERATION_2_PLAN.md, Track C
positive-control addendum). It uses the same model class, penalties grid, metrics and within-condition
evaluation as the affine forecaster (atlas/trackc/forecast.py).

    .venv/bin/python -m atlas.trackc.modadd train --set discovery
    .venv/bin/python -m atlas.trackc.modadd fit
    .venv/bin/python -m atlas.trackc.modadd train --set confirmation
    .venv/bin/python -m atlas.trackc.modadd evaluate
"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import process_time

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from ..stage2.common import write_results
from ..stage9.extended import save
from . import forecast as fc
from .features import spectrum

P = 59
STEPS = 20_000
EVAL_EVERY = 100
THRESHOLD = 0.95
RATE, BETAS = 1e-3, (0.9, 0.98)
KEY_FREQUENCIES = 6
OUTPUT = Path("runs/trackc_modadd")
PREDICTION_STEPS = (2_000, 4_000, 6_000, 8_000, 10_000, 12_000)
DISCOVERY = [(fraction, 1.0, seed) for fraction in (0.32, 0.35, 0.38, 0.45) for seed in range(6)]
CONFIRMATION = {"M1": [(0.33, 1.0, seed) for seed in range(100, 124)],
                "M2": [(0.36, 1.0, seed) for seed in range(200, 224)]}
SETS = {k: v for k, v in fc.SETS.items() if k in ("F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7")}

A, B = (t.flatten() for t in torch.meshgrid(torch.arange(P), torch.arange(P), indexing="ij"))
Y = (A + B) % P


class Adder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(P, 128)
        self.hidden = nn.Linear(256, 256)
        self.out = nn.Linear(256, P)

    def activations(self, index):
        return F.relu(self.hidden(torch.cat([self.embed(A[index]), self.embed(B[index])], -1)))

    def forward(self, index):
        return self.out(self.activations(index))


def split(fraction, seed):
    order = torch.randperm(P * P, generator=torch.Generator().manual_seed(seed))
    count = int(fraction * P * P)
    return order[:count], order[count:]


def name(fraction, decay, seed):
    return f"f{fraction:g}-wd{decay:g}-s{seed}"


def train_run(job):
    fraction, decay, seed, folder = job
    torch.set_num_threads(1)
    train, test = split(fraction, seed)
    torch.manual_seed(seed)
    model = Adder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=decay, betas=BETAS)
    run_folder = folder / "checkpoints" / name(fraction, decay, seed)
    run_folder.mkdir(parents=True, exist_ok=True)
    rows, start = [], process_time()
    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(train), Y[train])
        loss.backward()
        optimizer.step()
        if step in PREDICTION_STEPS or step == STEPS:
            torch.save({"step": step, "model": model.state_dict()}, run_folder / f"step{step:06d}.pt")
        if step % EVAL_EVERY == 0:
            with torch.no_grad():
                rows.append({"run_id": name(fraction, decay, seed), "fraction": fraction, "decay": decay, "seed": seed,
                             "step": step, "train_loss": loss.item(),
                             "train_accuracy": model(train).argmax(-1).eq(Y[train]).float().mean().item(),
                             "test_accuracy": model(test).argmax(-1).eq(Y[test]).float().mean().item()})
    return rows, process_time() - start


@dataclass
class Run:
    run_id: str
    fraction: float
    decay: float
    seed: int
    trace: list
    folder: Path
    budget: int = STEPS

    @property
    def condition(self):
        return (self.fraction, self.decay)

    @property
    def grok(self):
        """First evaluation from which test accuracy stays >= 95% to the end of the budget."""
        for i, row in enumerate(self.trace):
            if all(r["test_accuracy"] >= THRESHOLD for r in self.trace[i:]):
                return row["step"]
        return None

    def checkpoint(self, step):
        return torch.load(self.folder / "checkpoints" / self.run_id / f"step{step:06d}.pt", weights_only=True)["model"]


def runs(set_name):
    folder = OUTPUT / set_name
    rows = pq.read_table(folder / "traces.parquet").to_pylist()
    out = []
    for run_id in sorted({r["run_id"] for r in rows}):
        trace = sorted((r for r in rows if r["run_id"] == run_id), key=lambda r: r["step"])
        out.append(Run(run_id, trace[0]["fraction"], trace[0]["decay"], trace[0]["seed"], trace, folder))
    return out


def fourier_basis():
    t = torch.arange(P).double()
    rows = [torch.ones(P, dtype=torch.double) / math.sqrt(P)]
    for k in range(1, (P - 1) // 2 + 1):
        rows += [torch.cos(2 * math.pi * k * t / P) * math.sqrt(2 / P), torch.sin(2 * math.pi * k * t / P) * math.sqrt(2 / P)]
    return torch.stack(rows)  # orthonormal, P x P


BASIS = fourier_basis()


def checkpoint_features(model, train):
    out = {}
    for key, value in model.named_parameters():
        if value.ndim == 2:
            out.update({f"geometry/{key}/{k}": v for k, v in spectrum(value.detach()).items()})
        else:
            out[f"geometry/{key}/fro"] = value.detach().norm().item()
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(train), Y[train])
    loss.backward()
    out["gradient/loss"] = loss.item()
    for key, value in model.named_parameters():
        out[f"gradient/{key}"] = value.grad.norm().item()
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        everything = torch.arange(P * P)
        hidden = model.activations(everything)
        out["activation/active"] = (hidden > 0).float().mean().item()
        out["activation/effective_rank"] = _effective_rank(hidden)
        # Mechanistic (Nanda et al. 2023): Fourier sparsity of the embedding, and restricted / excluded losses
        # using the key frequencies with the most embedding power.
        power = (BASIS @ model.embed.weight.double()).pow(2).sum(1)
        per_frequency = power[1::2] + power[2::2]
        out["mechanistic/fourier_top_share"] = (per_frequency.topk(KEY_FREQUENCIES).values.sum() /
                                                per_frequency.sum()).item()
        out["mechanistic/fourier_entropy"] = _entropy(per_frequency / per_frequency.sum())
        keys = (per_frequency.topk(KEY_FREQUENCIES).indices + 1).tolist()
        logits = model(everything).double().reshape(P, P, P)
        restricted = _restrict(logits, keys)
        excluded = logits - restricted + restricted.mean(-1, keepdim=True)
        flat = Y.reshape(P, P)
        mask = torch.zeros(P * P, dtype=torch.bool)
        mask[train] = True
        mask = mask.reshape(P, P)
        out["mechanistic/restricted_loss"] = F.cross_entropy(restricted[mask], flat[mask]).item()
        out["mechanistic/excluded_loss"] = F.cross_entropy(excluded[mask], flat[mask]).item()
    return out


def _restrict(logits, keys):
    """Keep the components of logits along cos/sin(w (a + b - c)) for the key frequencies, plus the mean."""
    t = torch.arange(P).double()
    s = (t[:, None, None] + t[None, :, None] - t[None, None, :])
    out = logits.mean(-1, keepdim=True).expand_as(logits).clone()
    for k in keys:
        for wave in (torch.cos(2 * math.pi * k * s / P), torch.sin(2 * math.pi * k * s / P)):
            out = out + (logits * wave).sum() / (wave * wave).sum() * wave
    return out


def _effective_rank(features):
    values = torch.linalg.svdvals(features - features.mean(0)) ** 2
    return math.exp(_entropy(values / values.sum()))


def _entropy(p):
    p = p.clamp_min(1e-12)
    return float(-(p * p.log()).sum())


def trace_features(run, step):
    seen = [r for r in run.trace if r["step"] <= step]
    last = seen[-3:]
    pts = lambda key: [(r["step"], r[key]) for r in last]
    now = seen[-1]
    slope = fc._slope(pts("test_accuracy"))
    remaining = (THRESHOLD - now["test_accuracy"]) / slope if slope > 1e-9 else 1e3
    return {"config/step": step / 1e4, "config/fraction": run.fraction, "config/decay": run.decay,
            "optimization/train_loss": now["train_loss"], "optimization/train_loss_slope": fc._slope(pts("train_loss")),
            "behavioral/train_accuracy": now["train_accuracy"], "behavioral/test_accuracy": now["test_accuracy"],
            "behavioral/best_test": max(r["test_accuracy"] for r in seen),
            "behavioral/test_slope": slope, "behavioral/log_extrapolated_updates": math.log1p(max(0.0, min(remaining, 1e3)))}


def examples(run_list, feature_table):
    out = []
    for run in run_list:
        event = run.grok
        for step in PREDICTION_STEPS:
            if event is not None and event <= step:
                continue
            out.append((run, step, {**feature_table[(run.run_id, step)], **trace_features(run, step)}, step, event))
    return out


def feature_table(run_list):
    table = {}
    for run in run_list:
        train, _ = split(run.fraction, run.seed)
        for step in PREDICTION_STEPS:
            model = Adder()
            model.load_state_dict(run.checkpoint(step))
            table[(run.run_id, step)] = checkpoint_features(model, train)
    return table


def train_command(args):
    folder = OUTPUT / args.set
    jobs = DISCOVERY if args.set == "discovery" else [j for jobs in CONFIRMATION.values() for j in jobs]
    rows, cpu = [], 0.0
    with ProcessPoolExecutor(args.workers) as pool:
        for result, seconds in pool.map(train_run, [(*job, folder) for job in jobs]):
            rows.extend(result)
            cpu += seconds
            save(folder / "traces.parquet", rows)
    (folder / "cost.json").write_text(json.dumps({"cpu_hours": cpu / 3600, "runs": len(jobs)}) + "\n")
    print(f"{args.set}: {len(jobs)} runs, {cpu / 3600:.2f} CPU core-hours", flush=True)


def fit_command(args):
    run_list = runs("discovery")
    rows = examples(run_list, feature_table(run_list))
    frozen = {}
    for name in SETS:
        columns = fc.columns_for(name, rows[0][2])
        for target in ("T1", "T2"):
            scores = {p: fc.cv_loss(rows, columns, target, p) for p in fc.PENALTIES}
            penalty = min(scores, key=scores.get)
            frozen[f"{target}/{name}"] = {"penalty": penalty, "columns": columns, "cv": scores}
            print(f"{target} {name}: penalty {penalty}, discovery CV {scores[penalty]:.4f} ({len(columns)} features, "
                  f"{len(rows)} rows)", flush=True)
    (OUTPUT / "frozen.json").write_text(json.dumps(frozen, indent=1) + "\n")


def evaluate_command(args):
    frozen = json.loads((OUTPUT / "frozen.json").read_text())
    discovery, confirmation = runs("discovery"), runs("confirmation")
    train_rows = examples(discovery, feature_table(discovery))
    test_rows = examples(confirmation, feature_table(confirmation))
    results = []
    for key, spec in frozen.items():
        target, name = key.split("/")
        model = fc.train(train_rows, spec["columns"], target, spec["penalty"])
        values = fc.predict(model, test_rows, spec["columns"], target)
        for tag, jobs in CONFIRMATION.items():
            condition = (jobs[0][0], jobs[0][1])
            by_run = {}
            for r, v in zip(test_rows, values):
                if r[0].condition == condition:
                    by_run.setdefault(r[0].run_id, []).append((v, r[4] is not None))
            if target == "T1":
                stat = lambda pairs: fc.auroc([p[0] for p in pairs], [p[1] for p in pairs])
            else:
                stat = lambda pairs: float(np.nanmean([p[0] for p in pairs]))
            flat = [p for group in by_run.values() for p in group]
            low, high = fc.bootstrap(by_run, stat)
            results.append({"target": target, "set": name, "condition": tag, "value": stat(flat), "low": low,
                            "high": high, "rows": len(flat), "runs": len(by_run), "positives": sum(p[1] for p in flat)})
    write_results(OUTPUT / "confirmation_results.parquet", results)
    for r in results:
        print(f"{r['target']} {r['set']} {r['condition']}: {r['value']:.4f} [{r['low']}, {r['high']}] "
              f"rows {r['rows']} runs {r['runs']} positives {r['positives']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("train", "fit", "evaluate"))
    parser.add_argument("--set", choices=("discovery", "confirmation"), default="discovery")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    {"train": train_command, "fit": fit_command, "evaluate": evaluate_command}[args.command](args)


if __name__ == "__main__":
    main()

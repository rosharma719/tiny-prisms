"""Tables for the overnight review: Gate 1 arms, dynamics reference and conditional (Gate 2) arms.

    python -m atlas.census.overnight_tables [results-dir]
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np

EDITS = ("shift@1", "swap@1", "shift@2", "swap@2")


def gate1(root):
    files = sorted(glob.glob(str(root / "gate1-*.json"))) + sorted(glob.glob(str(root.parent / "runpod-2026-12-14" / "*-seed?.json")))
    rows = []
    for f in files:
        d = json.loads(Path(f).read_text())
        for key, v in d.get("final", {}).items():
            if "test" not in v:
                continue
            iv = v["test"]["interventions"]
            rows.append({"file": Path(f).stem, "model": key, "exact16": v["test"]["graph_exact"],
                         "exact64": round(v["size"]["graph_exact"] * 32), "exact128": round(v["eval_128"]["graph_exact"] * 32),
                         **{e: (round(iv[e]["recomputed_right"] * iv[e]["recomputed"]), iv[e]["recomputed"]) for e in EDITS}})
    return rows


def dynamics(root):
    d = json.loads((root / "dynamics-reference.json").read_text())
    out = {}
    for split in ("seeds", "algorithms"):
        agg = {}
        for fold, nets in d[split].items():
            view = fold.split("-")[1]
            for arms in nets.values():
                for arm, v in arms.items():
                    agg.setdefault(f"{arm}-{view}", []).append((v["rollout"], v["agreement"]))
        for arm in ("persistence", "scratch"):
            agg[arm] = [(v[arm]["rollout"], v[arm]["agreement"]) for v in d["per_network"].values()]
        out[split] = {a: {"rollout_median": float(np.median([r for r, _ in v])), "agreement": float(np.mean([g for _, g in v])), "n": len(v)}
                      for a, v in agg.items()}
    return out


def conditional(root):
    out = {}
    for f in sorted(root.glob("conditional-*.json")):
        c = json.loads(f.read_text())
        for fold, arms in c["folds"].items():
            for arm, v in arms.items():
                T = v["teachers"].values()
                out.setdefault(fold, {}).setdefault(arm, []).append({
                    "rollout": float(np.mean([t["native"]["rollout"] for t in T])),
                    "agreement": float(np.mean([t["native"]["agreement"] for t in T])),
                    "edit": (sum(t.get("heldout_zero_row_correct", 0) for t in T), sum(t.get("heldout_zero_row_recomputed", 0) for t in T))})
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments/06-composable-faculties/results/runpod-2026-12-15-late")
    print(json.dumps({"gate1": gate1(root), "dynamics": dynamics(root), "conditional": conditional(root)}, indent=1))

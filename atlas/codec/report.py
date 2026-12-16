"""Summarize codec runs (runs/codec/codec-*.json) against GPTQ on the same held-out networks.

For each arm, condition, split, evidence budget and code precision: networks passing preservation
(>= 99% decision agreement and >= 95% exact executions on 16-node graphs), mean agreement and exact
executions, pooled recomputed-decision agreement on trained and on held-out edit families, and storage
(marginal per network, and amortized with the shared decoder spread over the 36-network population).

    python -m atlas.codec.report
"""
import json
from pathlib import Path

import numpy as np

OUT = Path("runs/codec")
TRAIN_FAMILIES = ("shift@1", "swap@1", "shift@2", "swap@2")
HELDOUT_FAMILIES = ("shift@3", "swap@3", "delete@1", "delete@2", "negate@1", "negate@2")


def pooled(rows, fams, key="families"):
    right = sum(r[key][f][0] for r in rows for f in fams)
    count = sum(r[key][f][1] for r in rows for f in fams)
    return right / count if count else float("nan")


def gptq_rows(frontier, nets):
    out = {}
    for method in ("gptq8", "gptq4", "gptq3", "gptq2", "fp16"):
        sel = [r for n in nets for r in frontier["networks"][n] if r["method"] == method]
        tr = sum((r[f"{f}_right"] or 0) * r[f"{f}_recomputed"] for r in sel for f in TRAIN_FAMILIES) / max(
            1, sum(r[f"{f}_recomputed"] for r in sel for f in TRAIN_FAMILIES))
        ho = sum((r[f"{f}_right"] or 0) * r[f"{f}_recomputed"] for r in sel for f in HELDOUT_FAMILIES) / max(
            1, sum(r[f"{f}_recomputed"] for r in sel for f in HELDOUT_FAMILIES))
        out[method] = {"n": len(sel), "pass": sum(r["agree_eval16"] >= 0.99 and r["exact_eval16"] >= 0.95 for r in sel),
                       "agree": np.mean([r["agree_eval16"] for r in sel]), "exact": np.mean([r["exact_eval16"] for r in sel]),
                       "trained": tr, "heldout": ho, "kib": np.mean([r["bits"] for r in sel]) / 8 / 1024}
    return out


def main():
    frontier = json.loads((OUT / "frontier-v2.json").read_text())
    runs = sorted(OUT.glob("codec-*.json"))
    header = (f"{'arm':8s} {'cond':8s} {'split':5s} {'ev':>4s} {'bits':>4s} {'KiB':>6s} {'amort':>6s}  pass   "
              f"agree   exact  edits-trained  edits-heldout")
    seen_splits = {}
    print(header)
    for path in runs:
        res = json.loads(path.read_text())
        a = res["args"]
        rows = res["rows"]
        if not rows:
            continue
        nets = sorted({r["net"] for r in rows})
        seen_splits.setdefault(a["split"], nets)
        keys = sorted({(r["evidence"], r["bits"] or 0) for r in rows})
        for ev, bits in keys:
            sel = [r for r in rows if r["evidence"] == ev and (r["bits"] or 0) == bits]
            ok = sum(r["agree"] >= 0.99 and r["exact"] >= 0.95 for r in sel)
            print(f"{a['arm']:8s} {a['cond']:8s} {a['split']:5s} {ev:4d} {bits or '-':>4} "
                  f"{np.mean([r['marginal_kib'] for r in sel]):6.2f} {np.mean([r['amortized_kib'] for r in sel]):6.1f}  "
                  f"{ok:2d}/{len(sel):<2d} {np.mean([r['agree'] for r in sel]):.4f}  {np.mean([r['exact'] for r in sel]):.3f}"
                  f"  {pooled(sel, TRAIN_FAMILIES):.3f}          {pooled(sel, HELDOUT_FAMILIES):.3f}")
    for split, nets in seen_splits.items():
        print(f"\nGPTQ on the same {len(nets)} held-out networks ({split} split):")
        for m, s in gptq_rows(frontier, nets).items():
            print(f"  {m:6s} {s['kib']:6.1f} KiB  pass {s['pass']:2d}/{s['n']:<2d} agree {s['agree']:.4f} exact {s['exact']:.3f}"
                  f"  edits-trained {s['trained']:.3f}  edits-heldout {s['heldout']:.3f}")


if __name__ == "__main__":
    main()

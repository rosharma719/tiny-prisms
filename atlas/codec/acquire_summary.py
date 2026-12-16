"""Summarize recipient acquisition: curves, paired arm contrasts, native/scratch references.

Pairing unit: (source teacher, recipient seed, target). Scratch is paired on (target, seed).
AUC = trapezoid mean of exact over the recorded steps (normalized to [0, 1]).
Intervals: t over units (units share teachers; treat as within-population, not independent).
"""
import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23,
       11: 2.20, 12: 2.18, 15: 2.13, 17: 2.11, 20: 2.09, 26: 2.06}
METRICS = ("auc", "exact0", "exact", "heldout", "self_edit", "exact32")


def auc(curve, key="exact"):
    s = [c["step"] for c in curve]
    v = [c[key] or 0.0 for c in curve]
    area = sum((s[i+1]-s[i]) * (v[i]+v[i+1]) / 2 for i in range(len(s)-1))
    return area / (s[-1]-s[0])


def summarize(j):
    c = j["curve"]
    return {"auc": auc(c), "exact0": c[0]["exact"], "exact": c[-1]["exact"],
            "heldout": c[-1]["heldout_families"], "self_edit": c[-1]["self_edit_heldout"],
            "exact32": c[-1]["exact32"]}


def ci(xs):
    n = len(xs)
    m = st.mean(xs)
    if n < 2:
        return m, float("nan"), float("nan")
    h = T95.get(n-1, 2.0) * st.stdev(xs) / n ** 0.5
    return m, m-h, m+h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    a = p.parse_args()
    runs = [json.loads(f.read_text()) for f in Path(a.dir).glob("*.json") if not f.name.startswith("args")]
    rec, native, scratch = {}, {}, {}
    for j in runs:
        tgt = j["target"].split("/")[1]
        s = summarize(j)
        if j["kind"] == "recipient":
            src = j["source"].split("/")[1]
            rec[(src, j["source"], j["seed"], tgt, j["arm"])] = (s, j["source_metrics"])
        elif j["kind"] == "native":
            native[(j["source"], tgt)] = s
        else:
            scratch[(tgt, j["seed"])] = s
    print(f"{len(rec)} recipient, {len(native)} native, {len(scratch)} scratch runs\n")

    # Means per source task x arm, pooled over targets.
    arms = sorted({k[4] for k in rec})
    print("Means over (teacher, seed, target); exact0 = before fine-tuning")
    print(f"{'source':13s} {'init':9s} {'n':>3s} " + " ".join(f"{m:>9s}" for m in METRICS))
    for src in sorted({k[0] for k in rec}):
        for arm in arms:
            v = [s for k, (s, _) in rec.items() if k[0] == src and k[4] == arm]
            if v:
                print(f"{src:13s} {arm:9s} {len(v):3d} " + " ".join(f"{st.mean([x[m] or 0 for x in v]):9.3f}" for m in METRICS))
        v = [s for (net, tgt), s in native.items() if net.split('/')[1] == src]
        if v:
            print(f"{src:13s} {'native':9s} {len(v):3d} " + " ".join(f"{st.mean([x[m] or 0 for x in v]):9.3f}" for m in METRICS))
    tg = {k[3] for k in rec}
    v = [s for (t, _), s in scratch.items() if t in tg]
    if v:
        print(f"{'(any)':13s} {'scratch':9s} {len(v):3d} " + " ".join(f"{st.mean([x[m] or 0 for x in v]):9.3f}" for m in METRICS))

    # Paired contrasts against b, and against scratch, per source task.
    print("\nPaired contrasts (mean [95% interval], units > 0)")
    for src in sorted({k[0] for k in rec}):
        units = sorted({k[1:4] for k in rec if k[0] == src})
        for other, base in (("bt", "b"), ("bc", "b"), ("btc", "b"), ("btc", "bt"), ("b", "scratch"), ("btc", "scratch"),
                            ("btc", "native"), ("b", "native")):
            for m in ("auc", "exact", "self_edit"):
                d = []
                for net, seed, tgt in units:
                    def get(arm):
                        if arm == "scratch":
                            return scratch.get((tgt, seed))
                        if arm == "native":
                            return native.get((net, tgt))
                        r = rec.get((src, net, seed, tgt, arm))
                        return r and r[0]
                    x, y = get(other), get(base)
                    if x and y:
                        d.append((x[m] or 0) - (y[m] or 0))
                if len(d) > 1:
                    mu, lo, hi = ci(d)
                    print(f"  {src:13s} {other:>4s}-{base:8s} {m:9s} {mu:+.3f} [{lo:+.3f}, {hi:+.3f}]  {sum(x > 0 for x in d)}/{len(d)}")

    # Does source causal fidelity predict acquisition, beyond source exactness?
    print("\nAcross recipients: correlation of acquisition AUC with source metrics (pooled targets)")
    for src in sorted({k[0] for k in rec}):
        xs = [(sm.get("exact") or 0, sm.get("self_edit_heldout") or 0, sm.get("heldout_families") or 0, s["auc"])
              for k, (s, sm) in rec.items() if k[0] == src]
        if len(xs) > 3:
            cols = list(zip(*xs))
            r = lambda u, v: st.correlation(u, v) if st.pstdev(u) > 0 and st.pstdev(v) > 0 else float("nan")
            print(f"  {src:13s} r(auc, src exact)={r(cols[0], cols[3]):+.2f}  r(auc, src self-edit)={r(cols[1], cols[3]):+.2f}"
                  f"  r(auc, src teacher-edit)={r(cols[2], cols[3]):+.2f}  n={len(xs)}")


if __name__ == "__main__":
    main()

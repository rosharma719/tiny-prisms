"""Summaries of the decoder-first experiment (atlas/codec/executor.py), answering, in order:

  1. Does computational knowledge accumulate?  For each family ordering and number of training families,
     acquisition of the held-out algorithms' networks by a code fitted on the frozen pretrained executor,
     against the frozen random executor (and scratch, finetune) at matched evidence and steps:
     area under the acquisition curve (exact execution; held-out intervention fidelity), graph-loops
     to reach fixed thresholds, final values; overall and per held-out algorithm.
  2. Stage 0 ceiling, sharing, conditioning, latent sweep, objective ablation.
  3. Where computation resides: component oracles from atlas/codec/failure.py.

    python -m atlas.codec.summary
"""
import json
import math
from collections import defaultdict
from pathlib import Path

OUT = Path("runs/codec")
METRICS = (("exact", "exact"), ("heldout_families", "interv"))
THRESHOLDS = {"exact": (0.25, 0.5, 0.75), "heldout_families": (0.25, 0.5, 0.75)}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def load_rows(pattern):
    rows = []
    for f in sorted(OUT.glob(pattern)):
        d = json.loads(f.read_text())
        args = d.get("args", {})
        for r in d.get("rows", []):
            rows.append({**r, "_file": f.name, "_args": args})
    return rows


def curve_points(r, key):
    c = r.get("curve") or {}
    pts = sorted((int(k), v[key]) for k, v in c.items() if v and v.get(key) is not None)
    return pts


def auc(pts):
    """Normalized area under the curve over [0, last step] (trapezoid)."""
    if len(pts) < 2:
        return pts[0][1] if pts else None
    area = sum((s1 - s0) * (v0 + v1) / 2 for (s0, v0), (s1, v1) in zip(pts, pts[1:]))
    return area / (pts[-1][0] - pts[0][0])


def loops_to(pts, thr, per_step):
    for s, v in pts:
        if v >= thr:
            return s * per_step
    return math.inf


def task(name):
    return name.split("/")[1]


def describe(rows, label):
    """Per (evidence): AUC, final and graph-loops-to-threshold per metric, overall and per task."""
    out = {}
    for ev in sorted({r["evidence"] for r in rows}):
        rs = [r for r in rows if r["evidence"] == ev]
        per = min(16, ev) * 22
        entry = {"n": len(rs)}
        for key, short in METRICS:
            pts = [curve_points(r, key) for r in rs]
            entry[f"auc_{short}"] = mean([auc(p) for p in pts])
            entry[f"final_{short}"] = mean([p[-1][1] if p else None for p in pts])
            for thr in THRESHOLDS[key]:
                hits = [loops_to(p, thr, per) for p in pts]
                entry[f"reach_{short}_{thr}"] = sum(h < math.inf for h in hits) / max(1, len(hits))
                done = [h for h in hits if h < math.inf]
                entry[f"loops_{short}_{thr}"] = mean(done) if done else None
            entry[f"by_task_auc_{short}"] = {t: mean([auc(curve_points(r, key)) for r in rs if task(r["net"]) == t])
                                            for t in sorted({task(r["net"]) for r in rs})}
        out[ev] = entry
    return out


def teacher_class(net, size="16", sizes=None):
    """From measured teacher dynamics (results of atlas/codec/teacher_sizes.py), never from algorithm names:
    qualified = correct (exact >= 0.95 at the loop-8 read-out) and settled (>= 0.95 unchanged loops 8->16);
    unsettled = correct but not settled; unqualified = incorrect, incomplete or unstable."""
    if sizes is None or net not in sizes:
        return "unknown"
    v = sizes[net][size]
    correct, settled = v["per_loop"][7]["exact"] >= 0.95, v["settled_by_8"] >= 0.95
    return "qualified" if correct and settled else ("unsettled" if correct else "unqualified")


def load_sizes():
    for f in (OUT / "teacher-sizes.json", Path("experiments/07-causal-codec/results/teacher-sizes.json")):
        if f.exists():
            return json.loads(f.read_text())
    return None


def accumulation():
    sizes = load_sizes()
    rows = [r for r in load_rows("executor-fit-*.json") if r["set"] == "held_algo"]
    print("\n=== 1. Accumulation, by teacher class at 16 nodes (preregistered aggregate = 'all') ===")
    classes = {}
    for r in rows:
        classes.setdefault(teacher_class(r["net"], "16", sizes), set()).add(r["net"])
    print({k: sorted(v) for k, v in classes.items()})
    out = {"all": accumulation_panel(rows)}
    for c in ("qualified", "unsettled", "unqualified"):
        sub = [r for r in rows if teacher_class(r["net"], "16", sizes) == c]
        if sub and len(sub) < len(rows):
            print(f"\n##### panel: {c} teachers #####")
            out[c] = accumulation_panel(sub)
    return out


def accumulation_panel(rows):
    groups = defaultdict(list)
    for r in rows:
        a = r["_args"]
        if a.get("conditioning", "film") != "film" or a.get("K") != 128 or a.get("objective", "btc") != "btc":
            continue
        if r["fit"] == "pretrained" and (r.get("bits") in (16, None)):
            fam = a.get("families") or 8
            groups[(f"pretrained fam{fam}", a.get("order", 1) if fam != 8 else "-")].append(r)
        elif r["fit"] in ("untrained", "scratch", "finetune") and a.get("families") in (None, 8) and r.get("bits") in (16, None):
            groups[(r["fit"], "-")].append(r)
    print("\n=== Accumulation: acquisition of the held-out algorithms (film, K=128, btc) ===")
    print("auc = mean of the curve over fit steps 0..300; reach = share of networks reaching the threshold;"
          " loops = graph-loops to reach it (among those that do)")
    order = sorted(groups, key=lambda k: (k[0].startswith("pretrained"), k[0], str(k[1])))
    summary = {}
    base = {}
    for k in order:
        summary[k] = describe(groups[k], k)
        if k[0] == "untrained":
            base = {r["net"] + f"@{r['evidence']}": r for r in groups[k]}
    for ev in sorted({e for v in summary.values() for e in v}):
        print(f"\n-- evidence {ev} graphs --")
        print(f"{'arm':22s} {'order':5s} {'n':>3s}  {'auc exact':>9s} {'auc interv':>10s}  {'final exact':>11s} {'final interv':>12s}"
              f"  {'adv auc exact':>13s} {'adv auc interv':>14s}  reach exact>=.5  reach interv>=.5")
        for k in order:
            e = summary[k].get(ev)
            if not e:
                continue
            adv = {}
            for key, short in METRICS:
                diffs = []
                for r in groups[k]:
                    b = base.get(r["net"] + f"@{ev}")
                    if r["evidence"] == ev and b is not None:
                        diffs.append(auc(curve_points(r, key)) - auc(curve_points(b, key)))
                adv[short] = mean(diffs)
            print(f"{k[0]:22s} {str(k[1]):5s} {e['n']:3d}  {e['auc_exact']:9.3f} {e['auc_interv']:10.3f}  {e['final_exact']:11.3f}"
                  f" {e['final_interv']:12.3f}  {adv['exact']:13.3f} {adv['interv']:14.3f}  {e['reach_exact_0.5']:14.2f}"
                  f"  {e['reach_interv_0.5']:15.2f}")
        tasks = sorted({t for k in order for t in summary[k].get(ev, {}).get("by_task_auc_interv", {})})
        print("per held-out algorithm, auc interv | auc exact:")
        for k in order:
            e = summary[k].get(ev)
            if e:
                print(f"  {k[0]:20s} {str(k[1]):5s} " + "  ".join(
                    f"{t[:12]:12s} {e['by_task_auc_interv'].get(t, float('nan')):.2f}|{e['by_task_auc_exact'].get(t, float('nan')):.2f}"
                    for t in tasks))
    return {f"{k[0]}|{k[1]}": v for k, v in summary.items()}


def stage0():
    rows = load_rows("executor-indep-*.json")
    sizes = load_sizes()
    print("\n=== Stage 0: independent blocks, 512 graphs (teacher class at 16 / 32 nodes) ===")
    for r in rows:
        print(f"{r['net']:32s} [{teacher_class(r['net'], '16', sizes)}/{teacher_class(r['net'], '32', sizes)}] steps {r['steps']:5d} exact {r['exact']:.3f} exact32 {r['exact32']:.3f} agree {r['agree']:.4f} "
              f"traj {r['trajectory']:.3f} trained-interv {r['trained_families']:.3f} heldout-interv {r['heldout_families']:.3f}")
    return rows


def table(rows, keys, title):
    print(f"\n=== {title} ===")
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(k) if not k.startswith("_") else r["_args"].get(k[1:]) for k in keys)].append(r)
    for k in sorted(groups, key=str):
        rs = groups[k]
        print("  " + " ".join(f"{str(x):>10s}" for x in k) + f"  n {len(rs):3d}  exact {mean([r['exact'] for r in rs]):.3f}"
              f"  exact32 {mean([r.get('exact32') for r in rs]):.3f}  agree {mean([r['agree'] for r in rs]):.4f}"
              f"  traj {mean([r.get('trajectory') for r in rs]):.3f}  interv-trained {mean([r['trained_families'] for r in rs]):.3f}"
              f"  interv-heldout {mean([r['heldout_families'] for r in rs]):.3f}  rate {mean([r.get('rate_bits') for r in rs]):.0f} b")


def main():
    acc = accumulation()
    s0 = stage0()
    train = load_rows("executor-shared-*.json")
    table([r for r in train if r["set"] == "train"], ["_conditioning", "_K", "_objective", "bits"], "Sharing: training networks, own codes")
    fits = load_rows("executor-fit-*.json")
    table([r for r in fits if r["_args"].get("K") == 128 and r["_args"].get("objective", "btc") == "btc" and not r["_args"].get("families")
           and r.get("bits") in (16, None)], ["_conditioning", "set", "fit", "evidence"], "Conditioning (K=128, btc) and baselines")
    table([r for r in fits if r["_args"].get("conditioning") == "film" and r["_args"].get("objective", "btc") == "btc"
           and not r["_args"].get("families") and r["fit"] in ("pretrained", "untrained") and r["evidence"] == 16],
          ["_K", "fit", "bits", "set"], "Latent sweep (film, btc, evidence 16): K x bits")
    table([r for r in fits if r["_args"].get("conditioning") == "film" and r["_args"].get("K") == 128 and not r["_args"].get("families")
           and r["fit"] == "pretrained" and r.get("bits") == 16], ["_objective", "set", "evidence"],
          "Objective ablation (film, K=128, pretrained codes): familiar (held_net) vs unseen (held_algo)")
    for f in sorted(OUT.glob("failure-*.json")):
        from atlas.codec.failure import report
        print(f"\n=== Where computation resides: {f.name} ===")
        report(json.loads(f.read_text()))
    (OUT / "summary-executor.json").write_text(json.dumps({"accumulation": acc, "stage0": s0}, indent=1, default=str))


if __name__ == "__main__":
    main()

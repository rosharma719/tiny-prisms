"""Summarise the primitive experiment over seeds."""
import glob, json
from collections import defaultdict

runs = defaultdict(list)
for f in sorted(glob.glob("runs/computejepa/prim/*.json")):
    r = json.load(open(f)); runs[r["arm"]].append(r)
f = lambda v: f"{100*sum(v)/len(v):.0f}" + (f" ({100*min(v):.0f}-{100*max(v):.0f})" if len(v) > 1 else "")
print("| arm | seeds | " + " | ".join(f"K={k}, len {L}" for k in ("4", "16", "32") for L in ("5", "12")) + " | exact, K=32, len 5 / 8 / 12 | training pairs, K=16, len 5 |")
print("|---|---|" + "---|" * 8)
for arm in ("whole", "traced", "prims", "scratch"):
    rs = runs.get(arm)
    if not rs: continue
    row = [arm, str(len(rs))]
    row += [f([r["results"][k][L]["token_acc"] for r in rs]) for k in ("4", "16", "32") for L in ("5", "12")]
    row.append(" / ".join(f([r["results"]["32"][L]["exact"] for r in rs]) for L in ("5", "8", "12")))
    tp = [r["training_pairs_K16"]["5"]["token_acc"] for r in rs if "training_pairs_K16" in r]
    row.append(f(tp) if tp else "—")
    print("| " + " | ".join(row) + " |")

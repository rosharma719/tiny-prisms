"""Average v2 run results over seeds: mean and spread (min..max) per method."""
import glob
import json
import sys
from collections import defaultdict


def load(prefix):
    runs = defaultdict(list)
    for f in sorted(glob.glob(f"runs/computejepa/v2/{prefix}_*.json")):
        r = json.load(open(f))
        runs[r["method"]].append(r)
    return runs


def fmt(vals):
    m = sum(vals) / len(vals)
    return f"{100*m:.0f}" + (f" ({100*min(vals):.0f}-{100*max(vals):.0f})" if len(vals) > 1 else "")


def table(prefix):
    runs = load(prefix)
    Ks = ["1", "2", "4", "8", "16", "32"]
    lines = ["| method | seeds | " + " | ".join(f"K={k}" for k in Ks) + " | seen programs, new seed, K=16 | swap: donor / recipient | input-only R² / predictor R² |",
             "|---|---|" + "---|" * len(Ks) + "---|---|---|"]
    for meth, rs in sorted(runs.items()):
        row = [meth, str(len(rs))]
        row += [fmt([r["heldout"][k]["token_acc"] for r in rs]) for k in Ks]
        seen = [r["seen_new_seed"]["16"]["token_acc"] for r in rs if "seen_new_seed" in r]
        row.append(fmt(seen) if seen else "—")
        sw = [r["swap_heldout_K16"] for r in rs if "swap_heldout_K16" in r]
        row.append(f"{fmt([s['swap_donor'] for s in sw])} / {fmt([s['swap_recipient'] for s in sw])}" if sw else "—")
        io = [r["input_only"] for r in rs if "input_only" in r]
        row.append(f"{sum(i['r2_input_only'] for i in io)/len(io):.2f} / {sum(i['r2_predictor'] for i in io)/len(io):.2f}" if io else "—")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(f"\n### {p}\n")
        print(table(p))

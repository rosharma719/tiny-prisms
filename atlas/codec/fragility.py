"""Where does conventional compression break the census processors? (codec priority 1)

The census block has two kinds of discrete decisions: 64 threshold bits per node pair and direction
(sign of the first 64 outputs of matrices a and b), and integer count comparisons built from those
bits (more / same). Counts are integers, so only the threshold bits can flip under small weight
error. Questions, over all 36 graph processors (eval16 graphs of each task, as in frontier.py):

  margins     how close the teacher's threshold pre-activations sit to 0 (share within 1e-3/1e-2/1e-1
              of the per-network scale)
  flips       teacher-forced from the teacher's own states, share of threshold bits and count
              decisions a compressed block flips, per loop, and how flips depend on the teacher margin
  divergence  rollout vs teacher-forced decision agreement per loop (compounding), and the share of
              graphs whose rollout state error jumps by >10x within one loop (discontinuity)
  restore     GPTQ-4 with one matrix restored to full precision, and with only one matrix quantized
  protect     GPTQ-4 with the 64 threshold output columns of a and b kept at fp16 or 8 bits, against an
              equal-storage control that protects 64 witness columns instead

    python -m atlas.codec.fragility --device cuda
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from atlas.codec import frontier as Fr
from atlas.census.simulator import census_loop, gelu, hard, lin, norm

OUT = Path("runs/codec")


def probe_loop(b, z, m):
    """census_loop, also returning threshold pre-activations [B, 2, h, N, N] and count differences."""
    t = norm(z)
    xa, xc = lin(t, b["a"], b["ba"]), lin(t, b["b"], b["bb"])
    h = b["th_t"].shape[0]
    A, C = (xa[:, :h] > 0).float(), (xc[:, :h] > 0).float()
    count = torch.matmul(A * m[:, None, None, :], C * m[:, None, :, None])
    d = count[:, 0::2] - count[:, 1::2]
    return census_loop(b, z, m), torch.stack([xa[:, :h], xc[:, :h]], 1), d


def compressed(blk, kind, norms, hess, protect=None, protect_bits=16, only=None, restore=None):
    out = dict(blk)
    h = blk["th_t"].shape[0]
    for k in Fr.MATRICES:
        if (only is not None and k != only) or k == restore:
            continue
        w = blk[k]
        if kind == "gptq4":
            q, _ = Fr.gptq(w, hess[k], 4)
        elif kind == "gptq8":
            q, _ = Fr.gptq(w, hess[k], 8)
        else:
            q, _ = Fr.quantize(w, 8)
        if protect is not None and k in ("a", "b"):
            cols = torch.arange(h) if protect == "threshold" else torch.arange(h, 2 * h)
            keep = w[:, cols].half().float() if protect_bits == 16 else Fr.quantize(w[:, cols], protect_bits)[0]
            q = q.clone()
            q[:, cols] = keep
        out[k] = q
    return {k: (v.half().float() if k not in Fr.MATRICES else v) for k, v in out.items()}


def protect_bits_cost(protect_bits, base_bits=4, h=64, d=128):
    """Extra matrix bits for keeping 2 x h columns of a and b at protect_bits instead of base_bits."""
    return 2 * h * d * (protect_bits - base_bits) + (2 * 16 * h if protect_bits < 16 else 0)


def fidelity(cblk, ctx):
    """Decision agreement and exact executions (eval16), pooled recomputed agreement over edit families."""
    head, outputs, x, ref, edits = ctx["head"], ctx["outputs"], ctx["x"], ctx["ref"], ctx["edits"]
    dec, _ = Fr.run(cblk, head, outputs, x)
    agree = total = 0
    exact = torch.ones(len(x["m"]), dtype=torch.bool, device=x["m"].device)
    for n, _ in outputs:
        eq = dec[n] == ref[n]
        agree, total = agree + int(eq.sum()), total + eq.numel()
        exact &= eq[:, -1].reshape(len(eq), -1).all(-1)
    right = count = 0
    for fam, (start, at, want, recomputed) in edits.items():
        got, _ = Fr.run(cblk, head, outputs, ctx["xe"], z=start, loops=Fr.LOOPS - at)
        for n, _ in outputs:
            r = recomputed[n]
            count += int(r.sum())
            right += int(((got[n][:, -1] == want[n]) & r).sum())
    return {"agree": agree / total, "exact": exact.float().mean().item(), "recomputed_right": right,
            "recomputed": count}


def context(entry, data, device):
    from safetensors.numpy import load_file
    from atlas.census.dynamics import decide, readout

    flat = load_file(Fr.ZOO / entry["name"] / "model.safetensors")
    t = {k: torch.from_numpy(np.asarray(v, np.float32)).to(device) for k, v in flat.items()}
    head = {k: v for k, v in t.items() if not k.startswith("blk/")}
    blk = {k[4:]: v for k, v in t.items() if k.startswith("blk/")}
    outputs = [tuple(o) for o in entry["outputs"]]
    task = entry["task"]
    xs = {s: {k: torch.from_numpy(data[f"{task}/{s}/{k}"]).to(device) for k in Fr.KEYS} for s in ("calib16", "eval16")}
    norms, hess = Fr.activation_norms(blk, head, xs["calib16"])
    ref, states = Fr.run(blk, head, outputs, xs["eval16"])
    net = type("N", (), {"head": head})()
    edits = {}
    for fam in Fr.FAMILIES:
        kind, at = fam.split("@")[0], int(fam.split("@")[1])
        start = Fr.edit(states[at], np.random.default_rng(1000 + at + 17 * len(kind)), kind)
        want, _ = Fr.run(blk, head, outputs, xs["eval16"], z=start, loops=Fr.LOOPS - at)
        rec = {}
        for n, k in outputs:
            copied = decide(readout(net, start, k, n), k)
            w = want[n][:, -1]
            rec[n] = (w != ref[n][:, -1]) & (w != copied)
        edits[fam] = (start, at, {n: v[:, -1] for n, v in want.items()}, rec)
    return {"blk": blk, "head": head, "outputs": outputs, "x": xs["eval16"], "xe": xs["eval16"], "ref": ref,
            "states": states, "edits": edits, "norms": norms, "hess": hess}


@torch.no_grad()
def analyse(entry, data, device):
    ctx = context(entry, data, device)
    blk, x, m, states = ctx["blk"], ctx["x"], ctx["x"]["m"], ctx["states"]
    res = {"name": entry["name"], "task": entry["task"]}

    # Margins and check that probe_loop reproduces census_loop.
    pre, scale = [], None
    for loop in range(Fr.LOOPS):
        z1, p, _ = probe_loop(blk, states[loop], m)
        assert torch.allclose(z1, states[loop + 1], atol=1e-5), "probe_loop differs from census_loop"
        pre.append(p)
    pre = torch.stack(pre, 1)  # B, L, 2, h, N, N
    scale = pre.abs().median().item()
    res["margin_scale"] = scale
    res["near_threshold"] = {str(e): (pre.abs() < e * scale).float().mean().item() for e in (1e-3, 1e-2, 1e-1)}

    variants = {"int8": compressed(blk, "int8", ctx["norms"], ctx["hess"]),
                "gptq8": compressed(blk, "gptq8", ctx["norms"], ctx["hess"]),
                "gptq4": compressed(blk, "gptq4", ctx["norms"], ctx["hess"])}
    for name, cblk in variants.items():
        flips, count_flips, by_margin = [], [], {}
        for loop in range(Fr.LOOPS):
            _, p, d = probe_loop(blk, states[loop], m)
            _, q, dq = probe_loop(cblk, states[loop], m)
            f = (p > 0) != (q > 0)
            flips.append(f.float().mean().item())
            count_flips.append((((d > 0) != (dq > 0)) | ((d == 0) != (dq == 0))).float().mean().item())
            rel = p.abs() / scale
            for lo, hi in ((0, 1e-2), (1e-2, 1e-1), (1e-1, 1), (1, 1e9)):
                sel = (rel >= lo) & (rel < hi)
                k = f"{lo:g}-{hi:g}"
                a, n = by_margin.get(k, (0, 0))
                by_margin[k] = (a + int((f & sel).sum()), n + int(sel.sum()))
        # Rollout vs teacher-forced agreement per loop, and per-graph error jumps.
        z, zr = states[0], []
        for loop in range(Fr.LOOPS):
            z = census_loop(cblk, z, m)
            zr.append(z)
        err = torch.stack([((zr[l] - states[l + 1]) ** 2).flatten(1).mean(1) /
                           states[l + 1].var().clamp_min(1e-8) for l in range(Fr.LOOPS)], 1)  # B, L
        jump = ((err[:, 1:] > 10 * err[:, :-1].clamp_min(1e-12)) & (err[:, 1:] > 1e-3)).any(1)
        roll_agree, local_agree = [], []
        from atlas.census.dynamics import decide, readout
        net = type("N", (), {"head": ctx["head"]})()
        for l in range(Fr.LOOPS):
            local = census_loop(cblk, states[l], m)
            ra = la = tot = 0
            for n, kind in ctx["outputs"]:
                want = ctx["ref"][n][:, l]
                ra += int((decide(readout(net, zr[l], kind, n), kind) == want).sum())
                la += int((decide(readout(net, local, kind, n), kind) == want).sum())
                tot += want.numel()
            roll_agree.append(ra / tot)
            local_agree.append(la / tot)
        res[name] = {"bit_flips_per_loop": flips, "count_flips_per_loop": count_flips,
                     "flip_rate_by_teacher_margin": {k: a / n if n else None for k, (a, n) in by_margin.items()},
                     "rollout_agree_per_loop": roll_agree, "local_agree_per_loop": local_agree,
                     "rollout_err_per_loop": err.mean(0).tolist(), "graphs_with_jump": jump.float().mean().item(),
                     **fidelity(cblk, ctx)}

    res["restore_one"] = {k: fidelity(compressed(blk, "gptq4", ctx["norms"], ctx["hess"], restore=k), ctx)
                          for k in Fr.MATRICES}
    res["only_one"] = {k: fidelity(compressed(blk, "gptq4", ctx["norms"], ctx["hess"], only=k), ctx)
                       for k in Fr.MATRICES}
    res["protect"] = {}
    for target in ("threshold", "witness"):
        for bits in (16, 8):
            c = compressed(blk, "gptq4", ctx["norms"], ctx["hess"], protect=target, protect_bits=bits)
            res["protect"][f"{target}@{bits}"] = {**fidelity(c, ctx),
                                                  "extra_kib": protect_bits_cost(bits) / 8 / 1024}
    return res


def gate(f):
    return f["agree"] >= 0.99 and f["exact"] >= 0.95


def report(rows):
    n = len(rows)
    near = {e: np.mean([r["near_threshold"][e] for r in rows]) for e in rows[0]["near_threshold"]}
    print(f"\nteacher threshold pre-activations within e x median |x| of 0: " +
          ", ".join(f"{e}: {v:.2e}" for e, v in near.items()))
    for v in ("int8", "gptq8", "gptq4"):
        bf = np.mean([r[v]["bit_flips_per_loop"] for r in rows], 0)
        cf = np.mean([r[v]["count_flips_per_loop"] for r in rows], 0)
        ra = np.mean([r[v]["rollout_agree_per_loop"] for r in rows], 0)
        la = np.mean([r[v]["local_agree_per_loop"] for r in rows], 0)
        er = np.mean([r[v]["rollout_err_per_loop"] for r in rows], 0)
        bym = {k: np.mean([r[v]["flip_rate_by_teacher_margin"][k] for r in rows
                           if r[v]["flip_rate_by_teacher_margin"][k] is not None])
               for k in rows[0][v]["flip_rate_by_teacher_margin"]}
        print(f"\n{v}: preserve {sum(gate(r[v]) for r in rows)}/{n}, recomputed "
              f"{sum(r[v]['recomputed_right'] for r in rows) / sum(r[v]['recomputed'] for r in rows):.3f}, "
              f"graphs with >10x one-loop error jump {np.mean([r[v]['graphs_with_jump'] for r in rows]):.3f}")
        print("  loop            " + " ".join(f"{l + 1:7d}" for l in range(len(bf))))
        print("  bit flips       " + " ".join(f"{v_:7.1e}" for v_ in bf))
        print("  count flips     " + " ".join(f"{v_:7.1e}" for v_ in cf))
        print("  state 1-R2      " + " ".join(f"{v_:7.1e}" for v_ in er))
        print("  agree local     " + " ".join(f"{v_:7.4f}" for v_ in la))
        print("  agree rollout   " + " ".join(f"{v_:7.4f}" for v_ in ra))
        print("  flip rate by teacher |margin|/median: " + ", ".join(f"{k}: {b:.2e}" for k, b in bym.items()))
    def line(label, fs):
        rr = sum(f["recomputed_right"] for f in fs) / max(1, sum(f["recomputed"] for f in fs))
        print(f"  {label:22s} preserve {sum(gate(f) for f in fs):2d}/{n}  agree {np.mean([f['agree'] for f in fs]):.4f}  "
              f"exact {np.mean([f['exact'] for f in fs]):.3f}  recomputed {rr:.3f}")
    print("\nGPTQ-4 with one matrix restored to full precision:")
    for k in Fr.MATRICES:
        line(f"restore {k}", [r["restore_one"][k] for r in rows])
    print("GPTQ-4 applied to one matrix only:")
    for k in Fr.MATRICES:
        line(f"only {k}", [r["only_one"][k] for r in rows])
    print("GPTQ-4 with 64 output columns of a and b protected (extra KiB):")
    for k in rows[0]["protect"]:
        line(f"{k} (+{rows[0]['protect'][k]['extra_kib']:.1f})", [r["protect"][k] for r in rows])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    torch.set_grad_enabled(False)
    data = np.load(OUT / "frontier-graphs.npz")
    index = json.loads((Fr.TRAJ / "index.json").read_text())[: a.limit or None]
    rows = []
    for entry in index:
        rows.append(analyse(entry, data, a.device))
        (OUT / "fragility.json").write_text(json.dumps(rows, indent=1))
        print(entry["name"], flush=True)
    report(rows)


if __name__ == "__main__":
    main()

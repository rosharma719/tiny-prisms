"""Experiment A: the conventional compression frontier for the 36 census graph processors.

What does it cost, in bits, to keep a census processor's computation, natural and counterfactual,
with compressors that know nothing about computation? Any learned codec must beat this frontier.

Teachers: the 36 census graph networks (12 CLRS graph tasks x 3 seeds), executed through the torch
port qualified against native JAX in atlas/codec/qualify.py. Only the looped processor block
(146,424 parameters: six matrices, 145,408 entries, plus 1,016 bias/threshold entries) is compressed;
the input embedding and read-out heads stay exact and are not charged. Vectors are stored at 16 bits
in every method.

Methods (per matrix): fp16; round-to-nearest INT8/4/3/2 with per-output-channel fp16 scales;
GPTQ INT8/4/3/2 (same storage; error-compensating, using calibration input second moments);
magnitude pruning and activation-aware (Wanda: |W| x input-channel norm, per output) pruning at
50/70/80/90% (fp16 values + 1-bit mask); truncated SVD at ranks 64/32/16/8 (fp16 factors).
Activation norms come from calibration graphs disjoint from evaluation.

Scores against the uncompressed teacher, on each task's own CLRS sampler:
  natural  decision agreement over all outputs and loops 1-8, and exact whole executions (every
           loop-8 decision of a graph), at 16 nodes (training size) and 32 nodes (generalization)
  edits    the teacher's state after loop `at` is edited (shift/swap @1,2,3; held-out delete/negate
           @1,2, as in the overnight review); the compressed block continues from the same edited
           state. Recomputed decisions: loop-8 decisions the edit changes that also differ from what
           the edited state itself reads. Scored: share of recomputed decisions reproduced.
Gates (from the codec proposal): preservation >= 99% agreement and >= 95% exact executions;
causal fidelity >= 90% recomputed agreement in every family with >= 50 recomputed decisions.

    PYTHONPATH=runs/census/src/cold-attention:runs/census/tfstub:. runs/census/jax-env/bin/python -m atlas.codec.frontier graphs
    python -m atlas.codec.frontier run --device cuda
"""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

ZOO = Path("runs/census/cold-attention")
TRAJ = Path("runs/census/trajectories")
OUT = Path("runs/codec")
KEYS = ("A", "adj", "pos", "s1", "m")
SPLITS = {"calib16": (16, 32, 910_001), "eval16": (16, 128, 910_002), "eval32": (32, 32, 910_003)}
FAMILIES = ("shift@1", "swap@1", "shift@2", "swap@2", "shift@3", "swap@3",
            "delete@1", "delete@2", "negate@1", "negate@2")
MATRICES = ("a", "b", "g", "o", "f1", "f2")
LOOPS = 8


def graphs():
    from witness_clrs import data as D
    from witness_clrs import generate as G
    from witness_clrs import weights as W

    index = json.loads((TRAJ / "index.json").read_text())
    arrays = {}
    for task in sorted({e["task"] for e in index}):
        _, cfg = W.load(ZOO / f"census/{task}/seed0")
        for split, (nodes, num, seed) in SPLITS.items():
            d = G.pack(G.sample(task, num, nodes, seed), nodes)
            x = D.model_inputs(cfg["model"], d, np.arange(num))
            for k in KEYS:
                arrays[f"{task}/{split}/{k}"] = np.asarray(x[k], np.float32)
        print(task, {s: arrays[f"{task}/{s}/A"].shape for s in SPLITS}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "frontier-graphs.npz", **arrays)


# ----------------------------------------------------------------------------------------- compressors
def storage_bits(blk, matrix_bits):
    vectors = sum(v.numel() for k, v in blk.items() if k not in MATRICES)
    return 16 * vectors + matrix_bits


def quantize(w, bits):
    """Symmetric round-to-nearest per output channel; w is (in, out) as used by lin()."""
    q = 2 ** (bits - 1) - 1
    scale = (w.abs().amax(0, keepdim=True) / q).clamp_min(1e-12)
    return (w / scale).round().clamp(-q - 1, q) * scale, bits * w.numel() + 16 * w.shape[1]


def prune(w, sparsity, score):
    """Zero the lowest-scoring fraction within each output column (Wanda's per-output comparison group)."""
    k = int(round(sparsity * w.shape[0]))
    if k == 0:
        return w.clone(), 16 * w.numel()
    idx = score.argsort(0)[:k]
    out = w.clone()
    out.scatter_(0, idx, 0.0)
    return out, 16 * (w.numel() - k * w.shape[1]) + w.numel()


def gptq(w, H, bits, damp=0.01):
    """GPTQ (Frantar et al. 2023; the practical form of Optimal Brain Compression): quantize input
    dimensions in order with per-output-channel scales, pushing each one's error onto the not yet
    quantized inputs through the inverse input Hessian H = sum x x^T from calibration executions."""
    import torch
    W = w.T.clone().double()  # (out, in)
    H = H.clone().double()
    dead = H.diagonal() == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * H.diagonal().mean() * torch.eye(len(H), dtype=H.dtype, device=H.device)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    q = 2 ** (bits - 1) - 1
    scale = (W.abs().amax(1) / q).clamp_min(1e-12)
    Q = torch.zeros_like(W)
    for i in range(W.shape[1]):
        col = W[:, i]
        Q[:, i] = (col / scale).round().clamp(-q - 1, q) * scale
        err = (col - Q[:, i]) / Hinv[i, i]
        W[:, i:] -= err[:, None] * Hinv[i, i:][None, :]
    return Q.T.float(), bits * w.numel() + 16 * w.shape[1]


def low_rank(w, rank):
    import torch
    rank = min(rank, *w.shape)
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    return (u[:, :rank] * s[:rank]) @ vh[:rank], 16 * rank * (w.shape[0] + w.shape[1])


def methods():
    yield "fp32", None
    yield "fp16", ("fp16",)
    for b in (8, 4, 3, 2):
        yield f"int{b}", ("int", b)
    for b in (8, 4, 3, 2):
        yield f"gptq{b}", ("gptq", b)
    for s in (0.5, 0.7, 0.8, 0.9):
        yield f"magnitude{int(s * 100)}", ("magnitude", s)
        yield f"wanda{int(s * 100)}", ("wanda", s)
    for r in (64, 32, 16, 8):
        yield f"svd{r}", ("svd", r)


def compress(blk, spec, norms, hessians):
    import torch
    if spec is None:
        return blk, 32 * sum(v.numel() for v in blk.values())
    out, bits = dict(blk), 0
    for k in MATRICES:
        w = blk[k]
        if spec[0] == "fp16":
            nw, b = w.half().float(), 16 * w.numel()
        elif spec[0] == "int":
            nw, b = quantize(w, spec[1])
        elif spec[0] == "gptq":
            nw, b = gptq(w, hessians[k], spec[1])
        elif spec[0] == "magnitude":
            nw, b = prune(w, spec[1], w.abs())
        elif spec[0] == "wanda":
            nw, b = prune(w, spec[1], w.abs() * norms[k][:, None])
        else:
            nw, b = low_rank(w, spec[1])
        out[k], bits = nw, bits + b
    out = {k: (v.half().float() if k not in MATRICES else v) for k, v in out.items()}
    return out, storage_bits(blk, bits)


# ----------------------------------------------------------------------------------------- execution
def activation_norms(blk, head, x):
    """Per-input-channel L2 norms of every matrix's input, and its input second moments (GPTQ's Hessian)."""
    import torch
    from atlas.census import simulator as S

    names = {id(blk[k]): k for k in MATRICES}
    sums = {k: torch.zeros(blk[k].shape[0], device=blk[k].device) for k in MATRICES}
    hess = {k: torch.zeros(blk[k].shape[0], blk[k].shape[0], device=blk[k].device, dtype=torch.float64)
            for k in MATRICES}
    original = S.lin

    def recording(t, w, b=None):
        if id(w) in names:
            k = names[id(w)]
            sums[k] += (t ** 2).sum(dim=(0, 2, 3))
            X = t.permute(0, 2, 3, 1).reshape(-1, t.shape[1]).double()
            hess[k] += X.T @ X
        return original(t, w, b)

    S.lin = recording
    try:
        z = S.embed(head, x)
        for _ in range(LOOPS):
            z = S.census_loop(blk, z, x["m"])
    finally:
        S.lin = original
    return {k: v.sqrt() for k, v in sums.items()}, hess


def run(blk, head, outputs, x, z=None, loops=LOOPS):
    """Decisions per output after each loop: {name: [B, loops, ...]}, and the final state."""
    import torch
    from atlas.census.dynamics import decide, readout
    from atlas.census.simulator import census_loop, embed

    net = type("N", (), {"head": head})()
    z = embed(head, x) if z is None else z
    dec = {n: [] for n, _ in outputs}
    states = [z]
    for _ in range(loops):
        z = census_loop(blk, z, x["m"])
        states.append(z)
        for n, kind in outputs:
            dec[n].append(decide(readout(net, z, kind, n), kind))
    return {n: torch.stack(v, 1) for n, v in dec.items()}, states


def edit(z, rng, kind):
    import torch
    z = z.clone()
    n = z.shape[-1]
    for i in range(z.shape[0]):
        if kind == "delete":
            z[i, :, int(rng.integers(n))] = 0
        elif kind == "negate":
            u = int(rng.integers(n))
            z[i, :, :, u] = -z[i, :, :, u]
        elif kind == "shift":
            u = int(rng.integers(n))
            z[i, :, u] = torch.roll(z[i, :, u], -1, dims=-1)
        else:
            u, v = (int(k) for k in rng.choice(n, 2, replace=False))
            z[i, :, [u, v]] = z[i, :, [v, u]]
    return z


def score_network(entry, data, device, edit_graphs):
    import torch
    from safetensors.numpy import load_file
    from atlas.census.dynamics import decide, readout

    flat = load_file(ZOO / entry["name"] / "model.safetensors")
    t = {k: torch.from_numpy(np.asarray(v, np.float32)).to(device) for k, v in flat.items()}
    head = {k: v for k, v in t.items() if not k.startswith("blk/")}
    blk = {k[4:]: v for k, v in t.items() if k.startswith("blk/")}
    outputs = [tuple(o) for o in entry["outputs"]]
    net = type("N", (), {"head": head})()
    task = entry["task"]
    x = {s: {k: torch.from_numpy(data[f"{task}/{s}/{k}"]).to(device) for k in KEYS} for s in SPLITS}
    norms, hessians = activation_norms(blk, head, x["calib16"])

    # Teacher references: natural decisions, and edited continuations from fixed edited states.
    ref = {s: run(blk, head, outputs, x[s]) for s in ("eval16", "eval32")}
    xe = {k: v[:edit_graphs] for k, v in x["eval16"].items()}
    states = [z[:edit_graphs] for z in ref["eval16"][1]]
    natural_last = {n: v[:edit_graphs, -1] for n, v in ref["eval16"][0].items()}
    edits = {}
    for fam in FAMILIES:
        kind, at = fam.split("@")[0], int(fam.split("@")[1])
        start = edit(states[at], np.random.default_rng(1000 + at + 17 * len(kind)), kind)
        want, _ = run(blk, head, outputs, xe, z=start, loops=LOOPS - at)
        recomputed = {}
        for n, k in outputs:
            copied = decide(readout(net, start, k, n), k)
            w = want[n][:, -1]
            recomputed[n] = (w != natural_last[n]) & (w != copied)
        edits[fam] = (start, at, {n: v[:, -1] for n, v in want.items()}, recomputed)

    rows = []
    for name, spec in methods():
        cblk, bits = compress(blk, spec, norms, hessians)
        row = {"method": name, "bits": bits, "ratio": 32 * 146424 / bits}
        for s in ("eval16", "eval32"):
            dec, _ = run(cblk, head, outputs, x[s])
            agree = total = 0
            exact = torch.ones(len(x[s]["m"]), dtype=torch.bool, device=device)
            for n, _ in outputs:
                eq = dec[n] == ref[s][0][n]
                agree, total = agree + int(eq.sum()), total + eq.numel()
                exact &= eq[:, -1].reshape(len(eq), -1).all(-1)
            row[f"agree_{s}"] = agree / total
            row[f"exact_{s}"] = exact.float().mean().item()
        for fam, (start, at, want, recomputed) in edits.items():
            got, _ = run(cblk, head, outputs, xe, z=start, loops=LOOPS - at)
            right = count = 0
            for n, _ in outputs:
                r = recomputed[n]
                count += int(r.sum())
                right += int(((got[n][:, -1] == want[n]) & r).sum())
            row[f"{fam}_recomputed"] = count
            row[f"{fam}_right"] = right / count if count else None
        rows.append(row)
    return rows


def summarize(results):
    by_method = {}
    for net, rows in results.items():
        for r in rows:
            by_method.setdefault(r["method"], []).append(r)
    summary = []
    for m, rows in by_method.items():
        s = {"method": m, "ratio": float(np.mean([r["ratio"] for r in rows])),
             "kib": float(np.mean([r["bits"] for r in rows])) / 8 / 1024}
        for k in ("agree_eval16", "exact_eval16", "agree_eval32", "exact_eval32"):
            s[k] = float(np.mean([r[k] for r in rows]))
            s[k + "_min"] = float(np.min([r[k] for r in rows]))
        preserve = [r["agree_eval16"] >= 0.99 and r["exact_eval16"] >= 0.95 for r in rows]
        causal = []  # None: no family with >= 50 recomputed decisions (insufficient evidence, not a failure)
        for r in rows:
            fams = [r[f"{f}_right"] for f in FAMILIES if r[f"{f}_recomputed"] >= 50]
            causal.append(None if not fams else min(fams) >= 0.90)
        for f in FAMILIES:  # pooled over networks: right decisions / recomputed decisions
            n = sum(r[f"{f}_recomputed"] for r in rows)
            k = sum((r[f"{f}_right"] or 0) * r[f"{f}_recomputed"] for r in rows)
            s[f] = k / n if n else None
            s[f + "_n"] = n
        s["pass_preservation"] = int(sum(preserve))
        s["causal_evidence"] = int(sum(c is not None for c in causal))
        s["pass_causal"] = int(sum(c is True for c in causal))
        s["pass_both"] = int(sum(p and c is True for p, c in zip(preserve, causal)))
        summary.append(s)
    return summary


def main_run(args):
    import torch
    torch.set_grad_enabled(False)
    data = np.load(OUT / "frontier-graphs.npz")
    index = json.loads((TRAJ / "index.json").read_text())
    if args.limit:
        index = index[: args.limit]
    out = OUT / args.out
    results = json.loads(out.read_text())["networks"] if out.exists() and args.resume else {}
    for entry in index:
        if entry["name"] in results:
            continue
        t0 = perf_counter()
        results[entry["name"]] = score_network(entry, data, args.device, args.edit_graphs)
        out.write_text(json.dumps({"networks": results, "summary": summarize(results)}, indent=1))
        print(f"{entry['name']:42s} {perf_counter() - t0:6.1f}s", flush=True)
    summary = summarize(results)
    out.write_text(json.dumps({"networks": results, "summary": summary}, indent=1))
    print(f"\n{'method':12s} {'KiB':>6s} {'ratio':>6s}  agree16 exact16  agree32 exact32 | "
          f"shift@1 swap@2 delete@1 negate@1 | pass P, C (of evidenced), both, of {len(results)}")
    for s in summary:
        f = lambda v: "  -  " if v is None else f"{v:.3f}"
        print(f"{s['method']:12s} {s['kib']:6.1f} {s['ratio']:6.1f}  {s['agree_eval16']:.4f}  {s['exact_eval16']:.3f}   "
              f"{s['agree_eval32']:.4f}  {s['exact_eval32']:.3f}  | {f(s['shift@1'])}  {f(s['swap@2'])}  "
              f"{f(s['delete@1'])}   {f(s['negate@1'])}  | {s['pass_preservation']}, {s['pass_causal']}/{s['causal_evidence']}, {s['pass_both']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    sub.add_parser("graphs")
    r = sub.add_parser("run")
    r.add_argument("--device", default="cuda")
    r.add_argument("--edit-graphs", type=int, default=64)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--out", default="frontier.json")
    r.add_argument("--resume", action="store_true")
    a = p.parse_args()
    graphs() if a.step == "graphs" else main_run(a)

"""Why does an approximate reconstruction keep ~99% of decisions but lose exact execution?

Separates three failure modes for a reconstructed census block (a codec reconstruction saved by
`codec.py run --save`, or a GPTQ reconstruction as the reference point) against its teacher, on the
eval16 graphs, in the teacher's own (raw or aligned) coordinates:

  structure    per-loop autonomous agreement; final-loop errors per execution; the exact-execution rate
               errors would give if independent (mean over executions of p^n) next to the observed one.
  forced       teacher forcing: the reconstruction runs one loop from the teacher's state at every loop.
               Local accuracy (forced) against compounding (autonomous).
  precision    oracle threshold correction: while running autonomously, every threshold bit of a and b
               whose reconstructed pre-activation lies within tau x (median |pre-activation|) is replaced
               by the bit the teacher's weights give on the same state. Sweeping tau gives the bits of
               side information needed for exact execution (log2 of choosing the corrected positions).
               tau = inf replaces every bit: if that does not recover execution, the error is not in
               the discrete decisions but in the continuous path (gates, min-plus, MLP).
  propagation  the teacher's own sensitivity: one threshold bit flipped at loop l (a random bit, and
               the bit nearest its threshold), share of executions whose final outputs change.
  causal       intervention fidelity (trained and held-out edit families), plain and under the tau=inf
               oracle: does correcting the decisions also restore the response to interventions?

    python -m atlas.codec.failure --pt runs/codec/codec-WFC-aligned-algo-K64-s0.pt --evidence 128
    python -m atlas.codec.failure --gptq 4 --split algo --cond raw
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from atlas.codec import frontier as Fr
from atlas.census.simulator import gelu, lin, norm

OUT = Path("runs/codec")
TAUS = (0.0, 0.001, 0.01, 0.1, 1.0, math.inf)


def loop(b, z, m, bt=None, tau=0.0, flip=None, xor=None, oracle=()):
    """census_loop (forward only). bt, tau: replace bits with |pre-activation| < tau by the teacher's.
    flip: (rows, which, c, i, j) single bits to invert; xor: bool mask [B, 2, h, N, N] of bits to invert.
    oracle: components the teacher (bt) computes on this same state instead of b: "minplus" (min-plus
    path incl. thresholds), "gate", "out" (projection o), "mlp".
    Returns the state, corrections per row and (with bt) bits differing from the teacher's per row."""
    t = norm(z)
    xa, xc = lin(t, b["a"], b["ba"]), lin(t, b["b"], b["bb"])
    h = b["th_t"].shape[0]
    A, C = (xa[:, :h] > 0).float(), (xc[:, :h] > 0).float()
    fixed = torch.zeros(len(z), device=z.device)
    differ = torch.zeros(len(z), device=z.device)
    if bt is not None:
        TA = (lin(t, bt["a"], bt["ba"])[:, :h] > 0).float()
        TC = (lin(t, bt["b"], bt["bb"])[:, :h] > 0).float()
        differ = (A != TA).flatten(1).sum(1) + (C != TC).flatten(1).sum(1)
    if bt is not None and tau > 0:
        ma, mc = xa[:, :h].abs() < tau, xc[:, :h].abs() < tau
        fixed = ((A != TA) & ma).flatten(1).sum(1) + ((C != TC) & mc).flatten(1).sum(1)
        A, C = torch.where(ma, TA, A), torch.where(mc, TC, C)
    if xor is not None:
        A = torch.where(xor[:, 0], 1 - A, A)
        C = torch.where(xor[:, 1], 1 - C, C)
    if flip is not None:
        rows, which, c, i, j = flip
        for X, w in ((A, 0), (C, 1)):
            s = which == w
            X[rows[s], c[s], i[s], j[s]] = 1 - X[rows[s], c[s], i[s], j[s]]
    count = torch.matmul(A * m[:, None, None, :], C * m[:, None, :, None])
    d = count[:, 0::2] - count[:, 1::2]
    counts = torch.stack([(d > 0).float(), (d == 0).float()], 2).reshape(count.shape)
    mp = bt if "minplus" in oracle else b
    if mp is not b:
        xa, xc = lin(t, bt["a"], bt["ba"]), lin(t, bt["b"], bt["bb"])
    th = mp["th_t"].clamp(0, 1)
    ca, cc = torch.nn.functional.softplus(-xa[:, h:]), torch.nn.functional.softplus(-xc[:, h:])
    n, best = z.shape[-1], []
    chunk = max(1, min(h, 2 ** 23 // (z.shape[0] * n ** 3)))
    for k in range(0, h, chunk):
        P, Q = ca[:, k:k + chunk, :, :, None], cc[:, k:k + chunk, None, :, :]
        v = torch.maximum(P, Q) + th[k:k + chunk, None, None, None] * torch.minimum(P, Q)
        best.append(v.masked_fill(m[:, None, None, :, None] == 0, math.inf).amin(3))
    y = torch.cat([counts, torch.exp(-torch.cat(best, 1))], 1)
    G = bt if "gate" in oracle else b
    O = bt if "out" in oracle else b
    M = bt if "mlp" in oracle else b
    z = z + torch.sigmoid(lin(t, G["g"], G["bg"])) * lin(y, O["o"], O["bo"])
    return z + lin(gelu(lin(norm(z), M["f1"], M["bf1"])), M["f2"], M["bf2"]), fixed, differ


def decisions(head, outputs, z):
    from atlas.census.dynamics import decide, readout
    net = type("N", (), {"head": head})()
    return {n: decide(readout(net, z, k, n), k) for n, k in outputs}


def rollout(b, head, outputs, x, z=None, loops=Fr.LOOPS, bt=None, tau=0.0, flip_at=None, flip=None, xors=None,
            differ=None, oracle=()):
    """xors: {loop: bool mask}; differ: a list collecting, per loop, the bits differing from bt's."""
    from atlas.census.simulator import embed
    z = embed(head, x) if z is None else z
    dec = {n: [] for n, _ in outputs}
    fixed = torch.zeros(len(z), device=z.device)
    for l in range(loops):
        z, f, d = loop(b, z, x["m"], bt, tau, flip if l == flip_at else None, (xors or {}).get(l), oracle)
        fixed += f
        if differ is not None:
            differ.append(d)
        for n, d in decisions(head, outputs, z).items():
            dec[n].append(d)
    return {n: torch.stack(v, 1) for n, v in dec.items()}, fixed


def compare(dec, ref, outputs):
    """Per-loop agreement, final-loop wrong decisions per execution, decisions per execution, exact."""
    per_loop = 0
    wrong = n_dec = 0
    for n, _ in outputs:
        eq = dec[n] == ref[n]
        eq = eq.reshape(eq.shape[0], eq.shape[1], -1)
        per_loop = per_loop + eq.float().mean((0, 2)) * eq.shape[2]
        f = eq[:, -1]
        wrong = wrong + (~f).sum(1)
        n_dec += f.shape[1]
    per_loop = per_loop / sum(ref[n][0, 0].numel() for n, _ in outputs)
    return per_loop.tolist(), wrong, n_dec


def first_divergence(dec, ref, outputs, B):
    """Loop (1..8) of the first decision differing from the teacher's, per execution; 0 = never. Histogram + mean."""
    diff = torch.zeros(B, Fr.LOOPS, dtype=torch.bool, device=next(iter(ref.values())).device)
    for n, _ in outputs:
        diff |= (dec[n] != ref[n]).reshape(B, Fr.LOOPS, -1).any(-1)
    first = torch.where(diff.any(1), diff.float().argmax(1) + 1, torch.zeros(B, device=diff.device)).long()
    return {"histogram": torch.bincount(first, minlength=Fr.LOOPS + 1).tolist(),
            "mean_loop_if_diverged": first[first > 0].float().mean().item() if (first > 0).any() else None}


def disagree(dec, ref, outputs, B):
    """[B, LOOPS] bool: any decision differs from the teacher's at that loop."""
    d = torch.zeros(B, Fr.LOOPS, dtype=torch.bool, device=next(iter(ref.values())).device)
    for n, _ in outputs:
        d |= (dec[n] != ref[n]).reshape(B, Fr.LOOPS, -1).any(-1)
    return d


def recovery(dec, ref, outputs, B):
    """Error recovery: of executions that disagree at loop l, the share that agree again at some later loop, and
    at the final loop. Local divergences that heal are recoverable; ones that persist to loop 8 are not."""
    d = disagree(dec, ref, outputs, B)
    out = []
    for l in range(Fr.LOOPS - 1):
        hit = d[:, l]
        if hit.any():
            later = ~d[hit, l + 1:]
            out.append({"loop": l + 1, "diverged": int(hit.sum()), "agree_again": later.any(1).float().mean().item(),
                        "agree_at_end": later[:, -1].float().mean().item()})
    return out


@torch.no_grad()
def stability(sb, tb, head, outputs, x):
    """Dynamical stability: relative state discrepancy ||s - s*|| / ||s*|| per loop, autonomous rollouts of the
    reconstruction against the teacher (grows = unstable, shrinks = self-correcting)."""
    _, ss = Fr.run(sb, head, outputs, x)
    _, ts = Fr.run(tb, head, outputs, x)
    return [((s - t).flatten(1).norm(dim=1) / t.flatten(1).norm(dim=1).clamp_min(1e-8)).mean().item() for s, t in zip(ss[1:], ts[1:])]


@torch.no_grad()
def profile(tb, head, outputs, x, states, scales=(0.01, 0.1, 0.5), starts=(1, 2, 4)):
    """Temporal profile of the teacher's sensitivity: Gaussian state perturbations of relative size delta at loop t,
    and D(k) = share of decisions at loop t+k that differ from the unperturbed run, for every k up to loop 8.
    Transient sensitivity decays in k; persistent sensitivity does not."""
    gen = torch.Generator(device="cpu").manual_seed(0)
    ref, _ = Fr.run(tb, head, outputs, x)
    out = {}
    for t in starts:
        z = states[t]
        for sc in scales:
            noise = torch.randn(z.shape, generator=gen).to(z.device) * sc * z.std()
            got, _ = Fr.run(tb, head, outputs, x, z=z + noise, loops=Fr.LOOPS - t)
            D = []
            for k in range(Fr.LOOPS - t):
                diff = sum(int((got[n][:, k] != ref[n][:, t + k]).sum()) for n, _ in outputs)
                D.append(diff / sum(ref[n][:, t + k].numel() for n, _ in outputs))
            out[f"t{t}-d{sc}"] = D
    return out


def side_bits(fixed, positions):
    """log2 C(positions, k) per execution: bits to name which decisions the oracle corrected."""
    k = fixed.double()
    return (torch.lgamma(torch.tensor(positions + 1.0, dtype=torch.float64)) - torch.lgamma(k + 1)
            - torch.lgamma(positions - k + 1)) / math.log(2)


@torch.no_grad()
def diagnose(sb, ctx):
    head, outputs, x, ref, tb = ctx["head"], ctx["outputs"], ctx["x"], ctx["ref"], ctx["blk"]
    m = x["m"]
    h = tb["th_t"].shape[0]
    _, states = Fr.run(tb, head, outputs, x)
    out = {}

    dec, _ = rollout(sb, head, outputs, x)
    per_loop, wrong, n_dec = compare(dec, ref, outputs)
    out["first_divergence"] = first_divergence(dec, ref, outputs, len(m))
    out["recovery"] = recovery(dec, ref, outputs, len(m))
    out["stability"] = stability(sb, tb, head, outputs, x)
    out["profile"] = profile(tb, head, outputs, x, states)
    p = 1 - wrong.float().mean().item() / n_dec
    out["structure"] = {"per_loop_agree": per_loop, "final_agree": p, "decisions_per_execution": n_dec,
                        "exact": (wrong == 0).float().mean().item(), "exact_if_independent": p ** n_dec,
                        "wrong_per_failed_execution": wrong[wrong > 0].float().mean().item() if (wrong > 0).any() else 0.0,
                        "wrong_histogram": torch.bincount(wrong.clamp(max=20), minlength=21).tolist()}

    forced = {n: [] for n, _ in outputs}
    for l in range(Fr.LOOPS):
        z, _, _ = loop(sb, states[l], m)
        for n, d in decisions(head, outputs, z).items():
            forced[n].append(d)
    forced = {n: torch.stack(v, 1) for n, v in forced.items()}
    f_loop, f_wrong, _ = compare(forced, ref, outputs)
    exact_l = torch.ones(len(m), Fr.LOOPS, dtype=torch.bool, device=m.device)
    for n, _ in outputs:
        exact_l &= (forced[n] == ref[n]).reshape(len(m), Fr.LOOPS, -1).all(-1)
    fd_forced = first_divergence(forced, ref, outputs, len(m))
    out["forced"] = {"first_divergence": fd_forced, "per_loop_agree": f_loop, "final_exact": (f_wrong == 0).float().mean().item(),
                     "every_loop_exact": exact_l.all(1).float().mean().item(),
                     "per_loop_exact": exact_l.float().mean(0).tolist()}

    t0 = norm(states[1])  # scale for tau: median |pre-activation| of the reconstruction on teacher states
    med = torch.cat([lin(t0, sb["a"], sb["ba"])[:, :h].abs().flatten(), lin(t0, sb["b"], sb["bb"])[:, :h].abs().flatten()])
    med = med[torch.randperm(len(med), device=med.device)[:1_000_000]].median().item()
    positions = 2 * h * m.shape[-1] ** 2 * Fr.LOOPS
    out["precision"] = []
    for r in TAUS:
        d, fixed = rollout(sb, head, outputs, x, bt=tb, tau=r * med if r > 0 else 0.0)
        _, w, _ = compare(d, ref, outputs)
        out["precision"].append({"tau": r, "exact": (w == 0).float().mean().item(),
                                 "final_agree": 1 - w.float().mean().item() / n_dec,
                                 "corrections_per_execution": fixed.mean().item(),
                                 "side_bits_per_execution": side_bits(fixed, positions).mean().item()})

    rng = torch.Generator(device="cpu").manual_seed(0)
    B, N = len(m), m.shape[-1]
    out["propagation"] = {"random": [], "nearest": []}
    for l in range(Fr.LOOPS):
        rows = torch.arange(B, device=m.device)
        which = torch.randint(2, (B,), generator=rng).to(m.device)
        c = torch.randint(h, (B,), generator=rng).to(m.device)
        i, j = (torch.randint(N, (B,), generator=rng).to(m.device) for _ in range(2))
        d, _ = rollout(tb, head, outputs, x, flip_at=l, flip=(rows, which, c, i, j))
        _, w, _ = compare(d, ref, outputs)
        out["propagation"]["random"].append({"loop": l + 1, "changed": (w > 0).float().mean().item(),
                                             "wrong_per_execution": w.float().mean().item()})
        t = norm(states[l])
        xs = torch.stack([lin(t, tb["a"], tb["ba"])[:, :h], lin(t, tb["b"], tb["bb"])[:, :h]], 1).abs()
        idx = xs.flatten(1).argmin(1)
        which, rest = idx // (h * N * N), idx % (h * N * N)
        c, i, j = rest // (N * N), (rest // N) % N, rest % N
        d, _ = rollout(tb, head, outputs, x, flip_at=l, flip=(rows, which, c, i, j))
        _, w, _ = compare(d, ref, outputs)
        out["propagation"]["nearest"].append({"loop": l + 1, "changed": (w > 0).float().mean().item(),
                                              "wrong_per_execution": w.float().mean().item()})

    out["importance"] = importance(sb, ctx, states)

    # component oracles: the teacher computes one component (on the reconstruction's own state)
    out["components"] = {}
    for label, comps, tau in COMPONENTS:
        d, _ = rollout(sb, head, outputs, x, bt=tb, tau=tau, oracle=comps)
        _, w, _ = compare(d, ref, outputs)
        fam = {}
        for f, (start, at, want, rec) in ctx["edits"].items():
            got, _ = rollout(sb, head, outputs, ctx["xe"], z=start, loops=Fr.LOOPS - at, bt=tb, tau=tau, oracle=comps)
            fam[f] = (sum(int(((got[n][:, -1] == want[n]) & rec[n]).sum()) for n, _ in outputs),
                      sum(int(rec[n].sum()) for n, _ in outputs))
        out["components"][label] = {"exact": (w == 0).float().mean().item(), "final_agree": 1 - w.float().mean().item() / n_dec,
                                    "intervention": sum(v[0] for v in fam.values()) / max(1, sum(v[1] for v in fam.values()))}

    from atlas.codec.codec import HELDOUT_FAMILIES, TRAIN_FAMILIES
    out["causal"] = {}
    for label, tau in (("plain", 0.0), ("oracle_bits", math.inf)):
        fam = {}
        for f, (start, at, want, rec) in ctx["edits"].items():
            got, _ = rollout(sb, head, outputs, ctx["xe"], z=start, loops=Fr.LOOPS - at, bt=tb, tau=tau)
            right = sum(int(((got[n][:, -1] == want[n]) & rec[n]).sum()) for n, _ in outputs)
            fam[f] = (right, sum(int(rec[n].sum()) for n, _ in outputs))
        pool = lambda fs: sum(fam[f][0] for f in fs) / max(1, sum(fam[f][1] for f in fs))
        out["causal"][label] = {"trained": pool(TRAIN_FAMILIES), "heldout": pool(HELDOUT_FAMILIES), "families": fam}
    return out


GROUPS_K = (1, 2, 4, 8, 16, 32)
COMPONENTS = (("none", (), 0.0), ("bits", (), math.inf), ("minplus", ("minplus",), 0.0), ("gate", ("gate",), 0.0),
              ("out", ("out",), 0.0), ("mlp", ("mlp",), 0.0), ("continuous", ("minplus", "gate", "out", "mlp"), 0.0),
              ("bits+continuous", ("minplus", "gate", "out", "mlp"), math.inf))


def masks(B, h, N, k, mode, gen, dev, loop_of=None, counts=None):
    """Bool masks {loop: [B, 2, h, N, N]} with k flipped threshold bits per execution.
    dispersed: uniform over loops, matrices, channels, positions; clustered: k consecutive positions of
    one channel at one loop; loop: dispersed within loop `loop_of`; node: one node's row at one loop,
    random channels; channel: one channel at one loop, random positions; matched: counts[l][b] bits
    at loop l of execution b, dispersed within that loop."""
    L, per = Fr.LOOPS, 2 * h * N * N
    out = {l: torch.zeros(B, 2, h, N, N, dtype=torch.bool) for l in range(L)}
    r = lambda hi, n=None: torch.randint(hi, (n,) if n else (1,), generator=gen)
    for b in range(B):
        if mode == "matched":
            for l in range(L):
                c = int(counts[l][b])
                if c:
                    out[l][b].view(-1)[torch.randperm(per, generator=gen)[:c]] = True
            continue
        l0 = int(r(L)) if loop_of is None else loop_of
        if mode == "dispersed":
            flat = torch.randperm(L * per, generator=gen)[:k]
            for f in flat.tolist():
                out[f // per][b].view(-1)[f % per] = True
        elif mode == "loop":
            out[l0][b].view(-1)[torch.randperm(per, generator=gen)[:k]] = True
        elif mode == "clustered":
            w, c = int(r(2)), int(r(h))
            start = int(r(N * N - k + 1))
            out[l0][b, w, c].view(-1)[start:start + k] = True
        elif mode == "node":
            i = int(r(N))
            for _ in range(k):
                out[l0][b, int(r(2)), int(r(h)), i, int(r(N))] = True
        elif mode == "channel":
            w, c = int(r(2)), int(r(h))
            out[l0][b, w, c].view(-1)[torch.randperm(N * N, generator=gen)[:k]] = True
    return {l: v.to(dev) for l, v in out.items()}


@torch.no_grad()
def importance(sb, ctx, states):
    """Causal importance of threshold-bit errors in the teacher: exact executions after k flipped bits,
    by arrangement; and random errors matched in count, per loop and execution, to the reconstruction's."""
    head, outputs, x, ref, tb = ctx["head"], ctx["outputs"], ctx["x"], ctx["ref"], ctx["blk"]
    B, N, h, dev = len(x["m"]), x["m"].shape[-1], tb["th_t"].shape[0], x["m"].device
    gen = torch.Generator().manual_seed(0)

    def exact(xors):
        d, _ = rollout(tb, head, outputs, x, xors=xors)
        _, w, _ = compare(d, ref, outputs)
        return (w == 0).float().mean().item()

    res = {mode: {k: exact(masks(B, h, N, k, mode, gen, dev)) for k in GROUPS_K} for mode in ("dispersed", "clustered")}
    res["by_loop_k8"] = [exact(masks(B, h, N, 8, "loop", gen, dev, loop_of=l)) for l in range(Fr.LOOPS)]
    res["node_k8"] = exact(masks(B, h, N, 8, "node", gen, dev))
    res["channel_k8"] = exact(masks(B, h, N, 8, "channel", gen, dev))
    differ = []
    d, _ = rollout(sb, head, outputs, x, bt=tb, differ=differ)
    _, w, _ = compare(d, ref, outputs)
    counts = [v.cpu() for v in differ]
    res["reconstruction"] = {"exact": (w == 0).float().mean().item(),
                             "differing_bits_per_loop": [float(v.float().mean()) for v in counts]}
    res["matched_random"] = exact(masks(B, h, N, 0, "matched", gen, dev, counts=counts))
    return res


def check_loop(ctx):
    """The re-implemented loop must match census_loop exactly."""
    from atlas.census.simulator import census_loop, embed
    z = embed(ctx["head"], ctx["x"])
    a = census_loop(ctx["blk"], z, ctx["x"]["m"])
    b, _, _ = loop(ctx["blk"], z, ctx["x"]["m"])
    assert (a - b).abs().max().item() < 1e-5, (a - b).abs().max().item()


def students(a, test, flats, teachers_blk, ctxs, dev):
    """Yield (name, reconstructed block) for the requested source."""
    if a.gptq:
        from atlas.codec.linear import gptq_block
        for e in test:
            yield e["name"], gptq_block(ctxs[e["name"]]["blk"], ctxs[e["name"]]["hess"], a.gptq)
        return
    from atlas.codec.codec import Decoder, GROUPS, quantize_codes
    saved = torch.load(a.pt, map_location=dev)
    if "blocks" in saved:  # executor.py indep: Stage 0 blocks (aligned coordinates)
        for e in test:
            if e["name"] in saved["blocks"]:
                yield e["name"], {k: v.to(dev) for k, v in saved["blocks"][e["name"]].items()}
        return
    if "executor" in saved:  # atlas/codec/executor.py shared: the executor with a fitted (or trained) code
        from atlas.codec.executor import Executor, qcode
        args = saved["args"]
        ex = Executor(args["K"], seed=args["seed"], conditioning=args.get("conditioning", "film")).to(dev)
        ex.load_state_dict(saved["executor"])
        for e in test:
            name = e["name"]
            z = saved["codes"].get(name)
            if z is None:
                z = saved.get("fitted", {}).get(name, {}).get(f"pretrained-{a.evidence}")
            if z is not None:
                yield name, {k: v.detach() for k, v in ex(qcode(z.to(dev), a.bits)).items()}
        return
    for e in test:
        name = e["name"]
        if name not in saved["nets"]:
            continue
        item = saved["nets"][name][a.evidence]
        if saved["dec"] is None:  # scratch: the fitted block itself
            yield name, {k: v.to(dev) for k, v in item.items()}
            continue
        sd = saved["dec"]
        dec = Decoder({g: sd[f"mu.{g}"] for g in GROUPS}, {g: sd[f"B.{g}"] for g in GROUPS}).to(dev)
        dec.like = teachers_blk[name]
        z, _ = quantize_codes({g: v.to(dev) for g, v in item.items()}, a.bits)
        yield name, {k: v.detach() for k, v in dec(z).items()}


def main():
    from safetensors.numpy import load_file
    from atlas.codec.codec import split_networks
    from atlas.codec.linear import context_from
    from atlas.codec.rebasin import align

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pt", help="a codec .pt saved with --save")
    p.add_argument("--gptq", type=int, help="diagnose GPTQ at this many bits instead")
    p.add_argument("--split", default="algo")
    p.add_argument("--cond", default="raw")
    p.add_argument("--evidence", type=int, default=128)
    p.add_argument("--bits", type=int, default=16)
    p.add_argument("--size", default="eval16", choices=["eval16", "eval32"], help="evaluation graphs")
    p.add_argument("--which", choices=["all", "train", "held"], default="held", help="executor: which networks")
    p.add_argument("--limit", type=int, default=None, help="at most this many test networks")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.pt:
        args = torch.load(a.pt, map_location="cpu")["args"]
        a.split, a.cond = args.get("split", "algo"), args.get("cond", "aligned")
        if "nets" in args and "K" not in args:  # indep blocks: held-out algorithms, aligned
            a.split, a.cond = "algo", "aligned"
        if "conditioning" in args or "K" in args and "arm" not in args:  # executor: aligned, all its networks
            a.split = "executor"
    dev = a.device
    evals = np.load(OUT / "frontier-graphs.npz")
    index = json.loads((Fr.TRAJ / "index.json").read_text())
    flats = {e["name"]: {k: np.asarray(v, np.float32) for k, v in load_file(Fr.ZOO / e["name"] / "model.safetensors").items()}
             for e in index}
    if a.split == "executor":
        train, test = split_networks(index, "algo")
        test = test + train  # trained codes (seeds 0, 1), fitted codes (seed 2 and held-out algorithms)
    else:
        train, test = split_networks(index, a.split)
    if a.cond == "aligned":
        ref = flats[f"census/{sorted({e['task'] for e in train})[0]}/seed0"]
        flats = {n: align(ref, f)[0] for n, f in flats.items()}
    if a.pt and "blocks" in torch.load(a.pt, map_location="cpu"):
        test = [e for e in test if e["name"] in torch.load(a.pt, map_location="cpu")["blocks"]]
    if a.split == "executor":
        sv = torch.load(a.pt, map_location="cpu")
        have = set(sv["codes"]) | {n for n, f in sv.get("fitted", {}).items() if f"pretrained-{a.evidence}" in f}
        test = [e for e in test if e["name"] in have and (a.which == "all" or (e["name"] in sv["codes"]) == (a.which == "train"))]
    test = test[:a.limit] if a.limit else test
    ctxs = {e["name"]: context_from(e, flats[e["name"]], evals, dev, split=a.size) for e in test}
    check_loop(next(iter(ctxs.values())))
    tag = (f"gptq{a.gptq}-{a.cond}-{a.split}" if a.gptq else f"{Path(a.pt).stem}-ev{a.evidence}-b{a.bits}") + \
        ("" if a.size == "eval16" else f"-{a.size}")
    rows = {}
    for name, sb in students(a, test, flats, {n: c["blk"] for n, c in ctxs.items()}, ctxs, dev):
        r = diagnose(sb, ctxs[name])
        rows[name] = r
        s, f, pr = r["structure"], r["forced"], r["precision"]
        print(f"{name:40s} agree {s['final_agree']:.4f} exact {s['exact']:.3f} (indep {s['exact_if_independent']:.3f}) "
              f"| forced exact {f['final_exact']:.3f} | oracle exact "
              + " ".join(f"{q['tau']}:{q['exact']:.2f}" for q in pr)
              + f" | causal {r['causal']['plain']['heldout']:.2f}->{r['causal']['oracle_bits']['heldout']:.2f}", flush=True)
        (OUT / f"failure-{tag}.json").write_text(json.dumps(rows, indent=1))
    report(rows)


def report(rows):
    mean = lambda xs: sum(xs) / max(1, len(xs))
    R = list(rows.values())
    print(f"\n{len(R)} networks")
    print(f"exact {mean([r['structure']['exact'] for r in R]):.3f}   if independent {mean([r['structure']['exact_if_independent'] for r in R]):.3f}"
          f"   final agree {mean([r['structure']['final_agree'] for r in R]):.4f}"
          f"   wrong per failed execution {mean([r['structure']['wrong_per_failed_execution'] for r in R]):.2f}")
    print("recovery after divergence at loop l (agree again later | agree at loop 8): " + " ".join(
        f"L{l}:{mean([x['agree_again'] for r in R for x in r['recovery'] if x['loop'] == l]):.2f}|"
        f"{mean([x['agree_at_end'] for r in R for x in r['recovery'] if x['loop'] == l]):.2f}" for l in range(1, Fr.LOOPS)))
    print("state discrepancy by loop " + " ".join(f"{mean([r['stability'][l] for r in R]):.3f}" for l in range(Fr.LOOPS)))
    for key in R[0]["profile"]:
        print(f"teacher perturbation profile {key:10s} D(k) " + " ".join(f"{mean([r['profile'][key][k] for r in R]):.3f}"
                                                                  for k in range(len(R[0]['profile'][key]))))
    for label, key in (("autonomous", None), ("forced", "forced")):
        h = [sum(x) for x in zip(*[(r[key]["first_divergence"] if key else r["first_divergence"])["histogram"] for r in R])]
        print(f"first divergent loop ({label}): never {h[0]}  " + " ".join(f"L{l}:{h[l]}" for l in range(1, len(h))))
    print("autonomous agree by loop " + " ".join(f"{mean([r['structure']['per_loop_agree'][l] for r in R]):.3f}" for l in range(Fr.LOOPS)))
    print("forced     agree by loop " + " ".join(f"{mean([r['forced']['per_loop_agree'][l] for r in R]):.3f}" for l in range(Fr.LOOPS)))
    print("forced     exact by loop " + " ".join(f"{mean([r['forced']['per_loop_exact'][l] for r in R]):.3f}" for l in range(Fr.LOOPS)))
    print("oracle threshold correction (tau x median |pre-activation|):")
    for k, tau in enumerate(TAUS):
        q = [r["precision"][k] for r in R]
        print(f"  tau {tau:>6}: exact {mean([x['exact'] for x in q]):.3f}  agree {mean([x['final_agree'] for x in q]):.4f}"
              f"  corrections/exec {mean([x['corrections_per_execution'] for x in q]):8.1f}  side bits/exec {mean([x['side_bits_per_execution'] for x in q]):9.1f}")
    for kind in ("random", "nearest"):
        print(f"teacher, one {kind:7s} bit flipped at loop 1..8: changed " + " ".join(
            f"{mean([r['propagation'][kind][l]['changed'] for r in R]):.2f}" for l in range(Fr.LOOPS)))
    print("component oracle (teacher computes it on the reconstruction's state): exact / intervention")
    for label, _, _ in COMPONENTS:
        print(f"  {label:16s} exact {mean([r['components'][label]['exact'] for r in R]):.3f}  "
              f"intervention {mean([r['components'][label]['intervention'] for r in R]):.3f}")
    imp = [r["importance"] for r in R]
    for mode in ("dispersed", "clustered"):
        print(f"teacher exact after k {mode:9s} flips " + " ".join(f"k{k}:{mean([i[mode][k] for i in imp]):.2f}" for k in GROUPS_K))
    print("teacher exact, 8 flips at loop 1..8  " + " ".join(f"{mean([i['by_loop_k8'][l] for i in imp]):.2f}" for l in range(Fr.LOOPS)))
    print(f"teacher exact, 8 flips on one node row {mean([i['node_k8'] for i in imp]):.2f}, in one channel {mean([i['channel_k8'] for i in imp]):.2f}")
    print(f"reconstruction exact {mean([i['reconstruction']['exact'] for i in imp]):.3f} vs teacher with matched random flips "
          f"{mean([i['matched_random'] for i in imp]):.3f}; differing bits per loop "
          + " ".join(f"{mean([i['reconstruction']['differing_bits_per_loop'][l] for i in imp]):.0f}" for l in range(Fr.LOOPS)))
    for label in ("plain", "oracle_bits"):
        print(f"causal {label:11s}: trained {mean([r['causal'][label]['trained'] for r in R]):.3f}  heldout {mean([r['causal'][label]['heldout'] for r in R]):.3f}")


if __name__ == "__main__":
    main()

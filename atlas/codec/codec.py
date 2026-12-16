"""Codec priorities 3-5: a direct-code additive decoder trained on a causal rate-distortion objective.

Decoder: each block tensor group g (the six matrices, and all vectors as one group) is
    W_g(z) = mu_g + z_g @ B_g,   z_g in R^K,
with shared mean mu and bases B learned across training networks, and a per-network code z (7 x K
numbers). Codes are optimized directly (no encoder). After training, the decoder is frozen and codes
are fitted for held-out networks from a limited evidence budget, then quantized to b bits per symbol.

Objective, per network: D_causal = rollout state error (normalized per loop) + decision cross-entropy
through the teacher's own read-out head + teacher-forced one-step error, plus, for causal arms, the
same terms on edited continuations from training edit families (shift, swap at loops 1, 2). Families
shift@3, swap@3, delete@1,2 and negate@1,2 are never trained on and are reported separately.
Weight reconstruction is an optional auxiliary term.

Arms (identical decoder capacity, steps, graphs and code budget):
  W    weights only (a small, matched-population Theta-style baseline)
  WF   weights + natural function
  WFC  weights + natural function + causal (edited continuations)
  BFC  function + causal only; mean and bases start from the census block's random initialization,
       never from teacher weights (white-box: sees the teacher's internal states and edits them)
  BB   black-box: the teacher's read-out decisions only, on natural inputs; no internal states, no edits
Information every arm receives: the teacher's architecture (the decoded block is a census block), its
input embedding and read-out heads (algorithm-specific, exact, uncharged), and graphs from its task's
own CLRS sampler. W/WF/WFC also see its weights; WF/WFC/BFC its internal states (in raw or aligned
coordinates); WFC/BFC edits of those states at node coordinates.
Conditions: raw teacher coordinates, or aligned by Git Re-Basin to a training reference.
Splits: seed (decoder on seeds 0, 1 of all 12 algorithms; codes for seed 2) and algo (decoder on the
training algorithms of partition 0 of atlas/codec/linear.py, all seeds; codes for the held-out ones).
Baselines on the same test networks and evidence: scratch (a full census block from random
initialization trained on the same evidence and loss) and random (the decoder with untrained random
bases, codes fitted the same way).

    (training graphs: atlas/codec/graphs.py)
    python -m atlas.codec.codec run --arm WFC --cond aligned --split algo
"""
import argparse
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from atlas.codec import frontier as Fr

OUT = Path("runs/codec")
TRAIN_FAMILIES = ("shift@1", "swap@1", "shift@2", "swap@2")
HELDOUT_FAMILIES = ("shift@3", "swap@3", "delete@1", "delete@2", "negate@1", "negate@2")
GROUPS = ("a", "b", "g", "o", "f1", "f2", "vec")
VECTORS = ("ba", "bb", "bf1", "bf2", "bg", "bo", "th_t")


# ------------------------------------------------------------------------------------------ decoder
def group_flat(blk, g):
    return torch.cat([blk[k].flatten() for k in VECTORS]) if g == "vec" else blk[g].flatten()


def ungroup(flat, like):
    out = {}
    for g in GROUPS:
        if g == "vec":
            i = 0
            for k in VECTORS:
                n = like[k].numel()
                out[k] = flat[g][..., i:i + n].reshape(like[k].shape)
                i += n
        else:
            out[g] = flat[g].reshape(like[g].shape)
    return out


class Decoder(torch.nn.Module):
    def __init__(self, mu, bases):
        super().__init__()
        self.mu = torch.nn.ParameterDict({g: torch.nn.Parameter(mu[g].clone()) for g in GROUPS})
        self.B = torch.nn.ParameterDict({g: torch.nn.Parameter(bases[g].clone()) for g in GROUPS})
        self.like = None

    def forward(self, z):
        return ungroup({g: self.mu[g] + z[g] @ self.B[g] for g in GROUPS}, self.like)


def init_from_weights(blocks, K):
    """Mean and top-K principal directions per group of the training blocks; codes = projections."""
    mu, B, codes = {}, {}, {n: {} for n in blocks}
    for g in GROUPS:
        X = torch.stack([group_flat(b, g) for b in blocks.values()])
        m = X.mean(0)
        _, S, Vh = torch.linalg.svd(X - m, full_matrices=False)
        k = min(K, len(Vh))
        basis = torch.zeros(K, X.shape[1], device=X.device)
        basis[:k] = Vh[:k] * (S[:k, None] / len(X) ** 0.5)  # scaled so codes are O(1)
        if k < K:
            basis[k:] = torch.randn(K - k, X.shape[1], device=X.device) * 1e-3 * X.std()
        mu[g], B[g] = m, basis
        for i, n in enumerate(blocks):
            codes[n][g] = torch.linalg.lstsq(basis[:k].T, (X[i] - m)[:, None]).solution[:, 0].contiguous()
            if k < K:
                codes[n][g] = torch.cat([codes[n][g], torch.zeros(K - k, device=X.device)])
    return mu, B, codes


def init_random(like, K, device, seed=0):
    from atlas.census.simulator import Replica
    rep = Replica(seed=seed).p
    blk = {k: v.detach().to(device) for k, v in rep.items()}
    mu = {g: group_flat(blk, g) for g in GROUPS}
    g_ = torch.Generator(device="cpu").manual_seed(seed + 1)
    B = {g: (torch.randn(K, mu[g].numel(), generator=g_) * 0.02 * (mu[g].std().item() + 1e-2)).to(device) for g in GROUPS}
    return mu, B


# ------------------------------------------------------------------------------------------ losses
def decision_loss(head, outputs, z, target):
    from atlas.census.dynamics import readout
    net = type("N", (), {"head": head})()
    loss = 0
    for n, kind in outputs:
        lg = readout(net, z, kind, n)
        t = target[n]
        if kind in ("nmask", "emask"):
            loss = loss + F.binary_cross_entropy_with_logits(lg, t.float())
        else:
            loss = loss + F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t.reshape(-1).long())
    return loss


class Teacher:
    def __init__(self, entry, flat, graphs, device):
        t = {k: torch.from_numpy(np.asarray(v, np.float32)).to(device) for k, v in flat.items()}
        self.head = {k: v for k, v in t.items() if not k.startswith("blk/")}
        self.blk = {k[4:]: v for k, v in t.items() if k.startswith("blk/")}
        self.outputs = [tuple(o) for o in entry["outputs"]]
        self.x = {k: torch.from_numpy(graphs[f"{entry['task']}/train16/{k}"]).to(device) for k in Fr.KEYS}
        self.name, self.entry, self.flat = entry["name"], entry, flat

    def batch(self, idx):
        return {k: v[idx] for k, v in self.x.items()}


def causal_loss(teacher, blk, x, causal, rng, states_seen=True):
    """Distortion of the decoded block `blk` against the teacher on graphs x. With states_seen=False
    (black-box), only the teacher's read-out decisions are targets: no internal states, no state edits;
    rollouts still start from the teacher's input embedding (the input encoder is supplied)."""
    from atlas.census.simulator import census_loop
    with torch.no_grad():
        dec, states = Fr.run(teacher.blk, teacher.head, teacher.outputs, x)
    m = x["m"]
    loss = 0
    z = states[0]
    for l in range(Fr.LOOPS):
        tgt = states[l + 1]
        v = tgt.var().clamp_min(1e-6)
        z = census_loop(blk, z, m)
        if states_seen:
            one = census_loop(blk, states[l], m)
            loss = loss + (F.mse_loss(z, tgt) + F.mse_loss(one, tgt)) / v / Fr.LOOPS
        loss = loss + decision_loss(teacher.head, teacher.outputs, z, {n: d[:, l] for n, d in dec.items()}) / Fr.LOOPS
    if causal:
        fam = rng.choice(TRAIN_FAMILIES)
        kind, at = fam.split("@")[0], int(fam.split("@")[1])
        start = Fr.edit(states[at], np.random.default_rng(rng.randrange(1 << 30)), kind)
        with torch.no_grad():
            want, wstates = Fr.run(teacher.blk, teacher.head, teacher.outputs, x, z=start, loops=Fr.LOOPS - at)
        z = start
        for l in range(Fr.LOOPS - at):
            z = census_loop(blk, z, m)
            loss = loss + F.mse_loss(z, wstates[l + 1]) / wstates[l + 1].var().clamp_min(1e-6) / (Fr.LOOPS - at)
            loss = loss + decision_loss(teacher.head, teacher.outputs, z, {n: d[:, l] for n, d in want.items()}) / (Fr.LOOPS - at)
    return loss


def weight_loss(teacher, blk):
    return sum(F.mse_loss(blk[k], teacher.blk[k]) / teacher.blk[k].pow(2).mean().clamp_min(1e-8) for k in blk) / len(blk)


def arm_loss(arm, teacher, blk, x, rng):
    loss = 0
    if "W" in arm:
        loss = loss + weight_loss(teacher, blk)
    if arm == "BB":
        loss = loss + causal_loss(teacher, blk, x, causal=False, rng=rng, states_seen=False)
    elif "F" in arm:
        loss = loss + causal_loss(teacher, blk, x, causal="C" in arm, rng=rng)
    return loss


# ------------------------------------------------------------------------------------------ rate
def quantize_codes(z, bits):
    if bits >= 16:
        return {g: v.half().float() for g, v in z.items()}, 16 * sum(v.numel() for v in z.values())
    out, total = {}, 0
    for g, v in z.items():
        lo, hi = v.min(), v.max()
        step = (hi - lo).clamp_min(1e-12) / (2 ** bits - 1)
        out[g] = lo + ((v - lo) / step).round() * step
        total += bits * v.numel() + 32  # symbols + fp16 range
    return out, total


# ------------------------------------------------------------------------------------------ evaluation
@torch.no_grad()
def evaluate(blk, ctx):
    head, outputs, x = ctx["head"], ctx["outputs"], ctx["x"]
    dec, _ = Fr.run(blk, head, outputs, x)
    agree = total = 0
    exact = torch.ones(len(x["m"]), dtype=torch.bool, device=x["m"].device)
    for n, _ in outputs:
        eq = dec[n] == ctx["ref"][n]
        agree, total = agree + int(eq.sum()), total + eq.numel()
        exact &= eq[:, -1].reshape(len(eq), -1).all(-1)
    fam = {}
    for f, (start, at, want, rec) in ctx["edits"].items():
        got, _ = Fr.run(blk, head, outputs, ctx["xe"], z=start, loops=Fr.LOOPS - at)
        right = count = 0
        for n, _ in outputs:
            count += int(rec[n].sum())
            right += int(((got[n][:, -1] == want[n]) & rec[n]).sum())
        fam[f] = (right, count)
    pool = lambda fs: sum(fam[f][0] for f in fs) / max(1, sum(fam[f][1] for f in fs))
    return {"agree": agree / total, "exact": exact.float().mean().item(), "families": fam,
            "trained_families": pool(TRAIN_FAMILIES), "heldout_families": pool(HELDOUT_FAMILIES)}


# ------------------------------------------------------------------------------------------ driver
def split_networks(index, split):
    from atlas.codec.linear import folds
    if split == "seed":
        train = [e for e in index if not e["name"].endswith("seed2")]
        test = [e for e in index if e["name"].endswith("seed2")]
    else:
        held = set(folds(index)[0])
        train = [e for e in index if e["task"] not in held]
        test = [e for e in index if e["task"] in held]
    return train, test


def fit_codes(arm, dec, teacher, z0, steps, evidence, rng, lr=3e-2):
    z = {g: v.clone().requires_grad_(True) for g, v in z0.items()}
    opt = torch.optim.Adam(z.values(), lr)
    pool = torch.arange(evidence, device=dec.mu["a"].device)
    for _ in range(steps):
        idx = pool[torch.randint(len(pool), (min(16, evidence),), device=pool.device)]
        loss = arm_loss(arm, teacher, dec(z), teacher.batch(idx), rng)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return {g: v.detach() for g, v in z.items()}


def main_run(a):
    from safetensors.numpy import load_file
    from atlas.codec.linear import context_from
    from atlas.codec.rebasin import align

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = a.device
    graphs = np.load(OUT / "codec-graphs.npz")
    evals = np.load(OUT / "frontier-graphs.npz")
    index = json.loads((Fr.TRAJ / "index.json").read_text())
    flats = {e["name"]: {k: np.asarray(v, np.float32) for k, v in load_file(Fr.ZOO / e["name"] / "model.safetensors").items()}
             for e in index}
    train, test = split_networks(index, a.split)
    if a.cond == "aligned":
        ref = flats[f"census/{sorted({e['task'] for e in train})[0]}/seed0"]
        flats = {n: align(ref, f)[0] for n, f in flats.items()}
    teachers = {e["name"]: Teacher(e, flats[e["name"]], graphs, dev) for e in train + test}
    like = teachers[train[0]["name"]].blk
    t0 = perf_counter()
    log = []

    if a.arm in ("W", "WF", "WFC", "BFC", "BB", "random"):
        if a.arm in ("BFC", "BB", "random"):
            mu, B = init_random(like, a.K, dev, seed=a.seed)
            codes = {e["name"]: {g: torch.zeros(a.K, device=dev) for g in GROUPS} for e in train}
        else:
            mu, B, codes = init_from_weights({e["name"]: teachers[e["name"]].blk for e in train}, a.K)
        dec = Decoder(mu, B).to(dev)
        dec.like = like
        if a.arm != "random":  # random: untrained bases, the pretraining control
            z = {n: {g: torch.nn.Parameter(v.clone()) for g, v in c.items()} for n, c in codes.items()}
            params = list(dec.parameters()) + [p for c in z.values() for p in c.values()]
            opt = torch.optim.Adam([{"params": list(dec.parameters()), "lr": a.lr},
                                    {"params": [p for c in z.values() for p in c.values()], "lr": a.code_lr}])
            names = [e["name"] for e in train]
            for step in range(a.steps):
                loss = 0.0
                opt.zero_grad(set_to_none=True)
                for n in rng.sample(names, a.nets):  # backward per network: same gradient, less memory
                    tch = teachers[n]
                    idx = torch.randint(len(tch.x["m"]), (a.batch,), device=dev)
                    l = arm_loss(a.arm, tch, dec(z[n]), tch.batch(idx), rng) / a.nets
                    l.backward()
                    loss += float(l)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                if step % 250 == 0 or step == a.steps - 1:
                    log.append({"step": step, "loss": float(loss), "seconds": perf_counter() - t0})
                    print(json.dumps(log[-1]), flush=True)
        dec.requires_grad_(False)

    results = {"args": vars(a), "train": [e["name"] for e in train], "log": log, "rows": []}
    out = OUT / f"codec-{a.arm}-{a.cond}-{a.split}-K{a.K}-s{a.seed}.json"
    shared_bits = 16 * sum(p.numel() for p in dec.parameters()) if a.arm != "scratch" else 0
    if a.test_seeds is not None:
        test = [e for e in test if int(e["name"].rsplit("seed", 1)[1]) in a.test_seeds]
    saved = {"args": vars(a), "dec": None if a.arm == "scratch" else {k: v.cpu() for k, v in dec.state_dict().items()},
             "nets": {}}
    for e in test:
        tch = teachers[e["name"]]
        ctx = context_from(e, flats[e["name"]], evals, dev)
        for evidence in a.evidence:
            t1 = perf_counter()
            if a.arm == "scratch":
                from atlas.census.simulator import Replica
                p = {k: torch.nn.Parameter(v.detach().to(dev).clone()) for k, v in Replica(seed=a.seed).p.items()}
                opt = torch.optim.Adam(p.values(), 1e-3)
                pool = torch.arange(evidence, device=dev)
                for _ in range(a.scratch_steps):
                    idx = pool[torch.randint(len(pool), (min(16, evidence),), device=dev)]
                    loss = causal_loss(tch, dict(p), tch.batch(idx), causal=True, rng=rng)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(p.values(), 1.0)
                    opt.step()
                blk = {k: v.detach() for k, v in p.items()}
                saved["nets"].setdefault(e["name"], {})[evidence] = {k: v.cpu() for k, v in blk.items()}
                fd = evaluate(blk, ctx)
                results["rows"].append({"net": e["name"], "evidence": evidence, "bits": None,
                                        "fit_steps": a.scratch_steps, "fit_graph_loops": a.scratch_steps * min(16, evidence) * 22,
                                        "marginal_kib": 146424 * 16 / 8 / 1024, "amortized_kib": 146424 * 16 / 8 / 1024,
                                        "fit_seconds": perf_counter() - t1, **fd})
            else:
                if a.arm in ("BFC", "BB", "random"):
                    z0 = {g: torch.zeros(a.K, device=dev) for g in GROUPS}
                else:  # weight-evidence arms start from the network's projection on the bases
                    z0 = {g: torch.linalg.lstsq(dec.B[g].T, (group_flat(tch.blk, g) - dec.mu[g])[:, None]).solution[:, 0]
                          for g in GROUPS}
                fit_arm = "BFC" if a.arm == "random" else a.arm  # random: the BFC objective on untrained bases
                zt = fit_codes(fit_arm, dec, tch, z0, a.code_steps, evidence, rng)
                saved["nets"].setdefault(e["name"], {})[evidence] = {g: v.cpu() for g, v in zt.items()}
                for bits in a.bits:
                    zq, rbits = quantize_codes(zt, bits)
                    fd = evaluate(dec(zq), ctx)
                    results["rows"].append({"net": e["name"], "evidence": evidence, "bits": bits, "fit_steps": a.code_steps,
                                            "fit_graph_loops": a.code_steps * min(16, evidence) * 22,
                                            "marginal_kib": rbits / 8 / 1024,
                                            "amortized_kib": (rbits + shared_bits / 36) / 8 / 1024,
                                            "fit_seconds": perf_counter() - t1, **fd})
            r = results["rows"][-1]
            print(f"{e['name']:42s} ev {evidence:4d}  agree {r['agree']:.4f} exact {r['exact']:.3f} "
                  f"trained-fam {r['trained_families']:.3f} heldout-fam {r['heldout_families']:.3f}", flush=True)
            out.write_text(json.dumps(results, indent=1))
    out.write_text(json.dumps(results, indent=1))
    if a.save:  # decoder and unquantized codes (scratch: the fitted blocks), for atlas/codec/failure.py
        torch.save(saved, out.with_suffix(".pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", choices=["W", "WF", "WFC", "BFC", "BB", "random", "scratch"], required=True)
    r.add_argument("--cond", choices=["raw", "aligned"], default="aligned")
    r.add_argument("--split", choices=["seed", "algo"], default="algo")
    r.add_argument("--K", type=int, default=64)
    r.add_argument("--steps", type=int, default=2000)
    r.add_argument("--nets", type=int, default=2)
    r.add_argument("--batch", type=int, default=16)
    r.add_argument("--lr", type=float, default=1e-3)
    r.add_argument("--code-lr", type=float, default=1e-2)
    r.add_argument("--code-steps", type=int, default=400)
    r.add_argument("--scratch-steps", type=int, default=1000)
    r.add_argument("--evidence", type=int, nargs="+", default=[4, 16, 128])
    r.add_argument("--bits", type=int, nargs="+", default=[4, 8, 16])
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--test-seeds", type=int, nargs="+", default=None, help="restrict held-out networks to these seeds")
    r.add_argument("--save", action="store_true", help="also save the decoder and fitted codes (.pt)")
    r.add_argument("--device", default="cuda")
    a = p.parse_args()
    main_run(a)

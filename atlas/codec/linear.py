"""Codec priority 2: alignment as an experimental variable, and linear cross-network baselines.

Conditions: raw weights, and weights aligned by Git Re-Basin weight matching (atlas/codec/rebasin.py)
to a reference chosen from the training partition only. Every aligned network is verified to make
exactly the teacher's decisions before use.

Splits, over 3 algorithm partitions (12 graph algorithms shuffled with a fixed seed, 4 held out per
fold, so each algorithm is held out once):
  algo  train on the 8 training algorithms x 3 seeds (24 networks), test on the 4 held-out x 3 (12)
  seed  train on the 8 training algorithms' seeds 0, 1 (16), test on their seed 2 (8)

Methods (block weights as one 146,424-vector; heads exact and uncharged, as in frontier.py):
  mean        the training mean alone (no per-network bits)
  pca{k}      mean + top-k training principal directions; code = k fp16 coefficients
  res-gptq{b} mean + GPTQ b-bit residual (same per-network bits as plain GPTQ at b bits)
  gptq{b}     plain GPTQ (the frontier), for reference on the same test networks
Storage: marginal bits per network, and amortized = marginal + shared bits / 36 (the whole census
population shares the codec), so shared knowledge is not hidden in the decoder.

    python -m atlas.codec.linear --device cuda
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file

from atlas.codec import frontier as Fr
from atlas.codec.fragility import fidelity
from atlas.codec.rebasin import align

OUT = Path("runs/codec")
POP = 36
PARAMS = 146424


def flats():
    index = json.loads((Fr.TRAJ / "index.json").read_text())
    return index, {e["name"]: {k: np.asarray(v, np.float32) for k, v in
                               load_file(Fr.ZOO / e["name"] / "model.safetensors").items()} for e in index}


def folds(index, n_folds=3, seed=0):
    tasks = sorted({e["task"] for e in index})
    random.Random(seed).shuffle(tasks)
    size = len(tasks) // n_folds
    return [tasks[i * size:(i + 1) * size] for i in range(n_folds)]


def to_torch(flat, device):
    t = {k: torch.from_numpy(np.asarray(v, np.float32)).to(device) for k, v in flat.items()}
    return {k: v for k, v in t.items() if not k.startswith("blk/")}, {k[4:]: v for k, v in t.items() if k.startswith("blk/")}


KEYS_ORDER = None


def vec(blk):
    return torch.cat([blk[k].flatten().double() for k in KEYS_ORDER])


def unvec(v, like):
    out, i = {}, 0
    for k in KEYS_ORDER:
        n = like[k].numel()
        out[k] = v[i:i + n].view_as(like[k]).float()
        i += n
    return out


@torch.no_grad()
def context_from(entry, flat, data, device, split="eval16"):
    """fragility.context for an arbitrary (possibly aligned) flat parameter dict."""
    from atlas.census.dynamics import decide, readout
    head, blk = to_torch(flat, device)
    outputs = [tuple(o) for o in entry["outputs"]]
    xs = {s: {k: torch.from_numpy(data[f"{entry['task']}/{s}/{k}"]).to(device) for k in Fr.KEYS}
          for s in ("calib16", "eval16")}
    norms, hess = Fr.activation_norms(blk, head, xs["calib16"])
    if split != "eval16":
        xs[split] = {k: torch.from_numpy(data[f"{entry['task']}/{split}/{k}"]).to(device) for k in Fr.KEYS}
    ref, states = Fr.run(blk, head, outputs, xs[split])
    net = type("N", (), {"head": head})()
    edits = {}
    for fam in Fr.FAMILIES:
        kind, at = fam.split("@")[0], int(fam.split("@")[1])
        start = Fr.edit(states[at], np.random.default_rng(1000 + at + 17 * len(kind)), kind)
        want, _ = Fr.run(blk, head, outputs, xs[split], z=start, loops=Fr.LOOPS - at)
        rec = {}
        for n, k in outputs:
            w = want[n][:, -1]
            rec[n] = (w != ref[n][:, -1]) & (w != decide(readout(net, start, k, n), k))
        edits[fam] = (start, at, {n: v[:, -1] for n, v in want.items()}, rec)
    return {"blk": blk, "head": head, "outputs": outputs, "x": xs[split], "xe": xs[split], "ref": ref,
            "edits": edits, "hess": hess}


def gptq_block(blk, hess, bits, base=None):
    """GPTQ on every matrix of blk - base (base: shared mean block or None); vectors at fp16."""
    out = {}
    for k, w in blk.items():
        b0 = base[k] if base is not None else torch.zeros_like(w)
        if k in Fr.MATRICES:
            q, _ = Fr.gptq(w - b0, hess[k], bits)
            out[k] = b0 + q
        else:
            out[k] = (b0 + (w - b0).half().float())
    return out


@torch.no_grad()
def main():
    global KEYS_ORDER
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda")
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2])
    a = p.parse_args()
    data = np.load(OUT / "frontier-graphs.npz")
    index, raw = flats()
    by_name = {e["name"]: e for e in index}
    KEYS_ORDER = sorted(k[4:] for k in raw[index[0]["name"]] if k.startswith("blk/"))
    parts = folds(index)
    results = {"partitions": parts, "rows": [], "alignment": {}}
    out_path = OUT / "linear.json"
    for f in a.folds:
        test_algos = set(parts[f])
        train_algos = sorted({e["task"] for e in index} - test_algos)
        ref_name = f"census/{train_algos[0]}/seed0"
        for cond in ("raw", "aligned"):
            nets = {}
            for name, flat in raw.items():
                if cond == "aligned":
                    al, perm, dist = align(raw[ref_name], flat)
                    results["alignment"][f"{f}/{name}"] = dist
                    nets[name] = al
                else:
                    nets[name] = flat
            blocks = {name: to_torch(nets[name], a.device)[1] for name in nets}
            if cond == "aligned":  # every aligned network must make exactly the teacher's decisions
                for name in nets:
                    e = by_name[name]
                    x = {k: torch.from_numpy(data[f"{e['task']}/eval16/{k}"]).to(a.device) for k in Fr.KEYS}
                    outs = [tuple(o) for o in e["outputs"]]
                    before, _ = Fr.run(*reversed(to_torch(raw[name], a.device)), outs, x)
                    after, _ = Fr.run(*reversed(to_torch(nets[name], a.device)), outs, x)
                    for n in before:
                        assert torch.equal(before[n], after[n]), f"alignment changed {name}"
            for split in ("algo", "seed"):
                if split == "algo":
                    train = [n for n in nets if by_name[n]["task"] in train_algos]
                    test = [n for n in nets if by_name[n]["task"] in test_algos]
                else:
                    train = [n for n in nets if by_name[n]["task"] in train_algos and not n.endswith("seed2")]
                    test = [n for n in nets if by_name[n]["task"] in train_algos and n.endswith("seed2")]
                X = torch.stack([vec(blocks[n]) for n in train])
                mu = X.mean(0)
                U = torch.linalg.svd(X - mu, full_matrices=False)[2]  # principal directions, rows
                like = blocks[train[0]]
                mean_blk = unvec(mu, like)
                for name in test:
                    ctx = context_from(by_name[name], nets[name], data, a.device)
                    w = vec(ctx["blk"])
                    methods = {"mean": (mean_blk, 0, PARAMS * 16)}
                    for k in (4, 16, len(train) - 1):
                        c = U[:k] @ (w - mu)
                        c = c.half().double()
                        methods[f"pca{k}"] = (unvec(mu + U[:k].T @ c, like), 16 * k, (k + 1) * PARAMS * 16)
                    for b in (2, 3, 4):
                        gbits = b * 145408 + 16 * 952 + 16 * 1016  # per-output-channel scales (952) and vectors, as frontier
                        methods[f"res-gptq{b}"] = (gptq_block(ctx["blk"], ctx["hess"], b, base=mean_blk), gbits, PARAMS * 16)
                        methods[f"gptq{b}"] = (gptq_block(ctx["blk"], ctx["hess"], b), gbits, 0)
                    for m, (cblk, marginal, shared) in methods.items():
                        fd = fidelity(cblk, ctx)
                        results["rows"].append({"fold": f, "cond": cond, "split": split, "net": name, "method": m,
                                                "marginal_kib": marginal / 8 / 1024,
                                                "amortized_kib": (marginal + shared / POP) / 8 / 1024, **fd})
                out_path.write_text(json.dumps(results, indent=1))
                print(f"fold {f} {cond:7s} {split}: {len(train)} train, {len(test)} test", flush=True)
    report(results)


def report(results):
    rows = results["rows"]
    if results["alignment"]:
        d = np.array([[v["before"], v["after"]] for v in results["alignment"].values()])
        print(f"\nalignment: relative distance to reference {d[:, 0].mean():.3f} -> {d[:, 1].mean():.3f}")
    keys = sorted({(r["split"], r["method"], r["cond"]) for r in rows},
                  key=lambda t: (t[0], t[1].replace("res-", "~"), t[2]))
    print(f"\n{'split':5s} {'method':10s} {'cond':8s} {'marg KiB':>8s} {'amort':>7s}  preserve  agree   exact  recomputed")
    for split, m, cond in keys:
        sel = [r for r in rows if (r["split"], r["method"], r["cond"]) == (split, m, cond)]
        rr = sum(r["recomputed_right"] for r in sel) / max(1, sum(r["recomputed"] for r in sel))
        ok = sum(r["agree"] >= 0.99 and r["exact"] >= 0.95 for r in sel)
        print(f"{split:5s} {m:10s} {cond:8s} {np.mean([r['marginal_kib'] for r in sel]):8.2f} "
              f"{np.mean([r['amortized_kib'] for r in sel]):7.1f}  {ok:3d}/{len(sel):<3d}  "
              f"{np.mean([r['agree'] for r in sel]):.4f} {np.mean([r['exact'] for r in sel]):.3f}  {rr:.3f}")


if __name__ == "__main__":
    main()

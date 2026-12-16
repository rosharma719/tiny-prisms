"""Per-handoff diagnosis of graph stitching (analysis of saved graph_prh checkpoints).

Run from repository root after graph_prh has written checkpoints:
    python -m atlas.stitch.graph_handoff --run runs/graph-prh-4090 --objectives direct rollout jepa

For every alternating composition we record, at every step t:
  pre  = accuracy of the state handed to the executing network, read by that network's
         decoder, against the gold state before operation t (what the receiver "sees");
  post = accuracy after the executing network applies operation t, against gold t+1.
A collapse in `pre` at a handoff isolates the interface; a collapse in `post` with
intact `pre` isolates native execution on a handed-off state.

Bridges compared (all shared node-wise ridge maps, as in graph_prh):
  fresh_n : fitted on n freshly encoded graph pairs  (graph_prh's bridge)
  trans_n : fitted on states the SENDER produced by executing 1-3 of its own operations,
            mapped to the receiver's encoding of the same gold state. If trans succeeds where
            fresh fails, the representations are compatible but transition dynamics leave
            the manifold the fresh bridge was fitted on.
  shuf_n  : fresh bridge with node correspondence rolled by one (correspondence control).
Plus oracle (receiver re-encodes gold), decode (receiver encodes sender's argmax readout)
and identity (no bridge). None of these is assumed to be a bound: they are reported side by side.
"""
import argparse
import json
import random
from pathlib import Path

import torch

from atlas.stitch.graph_prh import Operator, gold, generator, ridge, sample

ARCHS = ("gnn", "attention")


def load(run, tag, device):
    nets, sets, settings = [], [], None
    for arch in ARCHS:
        ck = torch.load(Path(run) / f"{tag}-{arch}.pt", map_location=device, weights_only=True)
        net = Operator(ck["settings"]["width"], arch).to(device)
        net.load_state_dict(ck["model"])
        nets.append(net.eval().requires_grad_(False))
        sets.append(tuple(ck["ops"]))
        settings = ck["settings"]
    return nets, sets, settings


def score(net, h, y):
    eq = net.decode(h).argmax(-1) == y
    return eq.float().mean().item(), eq.all(-1).float().mean().item()


@torch.no_grad()
def bridges(nets, sets, n_graphs, s, rng, g):
    """Return {name: (fwd A->B, bwd B->A)} for fresh, shuffled and transition-fitted bridges."""
    x, adj = sample(n_graphs, s["n"], s["degree"], nets[0].embed.weight.device, g)
    ha, hb = nets[0].encode(x, adj), nets[1].encode(x, adj)
    out = {"fresh": (ridge(ha, hb), ridge(hb, ha)),
           "shuf": (ridge(ha, hb.roll(1, 1)), ridge(hb.roll(1, 1), ha))}
    trans = []
    for j in (0, 1):  # sender j executes its own ops; receiver 1-j encodes the same gold state
        src, dst = [], []
        for depth in (1, 2, 3):
            xs, adj_s = sample(n_graphs, s["n"], s["degree"], x.device, g)
            h, y = nets[j].encode(xs, adj_s), xs
            for _ in range(depth):
                op = rng.choice(sets[j])
                h, y = nets[j].step(h, adj_s, op), gold(y, adj_s, op)
            src.append(h)
            dst.append(nets[1 - j].encode(y, adj_s))
        trans.append(ridge(torch.cat(src), torch.cat(dst)))
    out["trans"] = tuple(trans)
    return out


@torch.no_grad()
def trajectory(nets, sets, x, adj, seq, mode, bridge):
    truth = [x]
    for op in seq:
        truth.append(gold(truth[-1], adj, op))
    h = nets[0].encode(x, adj)
    pre, post = [], []
    for t, op in enumerate(seq):
        j = t % 2
        if t:
            if mode == "oracle":
                h = nets[j].encode(truth[t], adj)
            elif mode == "decode":
                h = nets[j].encode(nets[1 - j].decode(h).argmax(-1), adj)
            elif mode != "identity":
                h = bridge[1 - j](h)  # sender is 1-j: fwd if sender is A(0), bwd if sender is B(1)
        pre.append(score(nets[j], h, truth[t]))
        h = nets[j].step(h, adj, op)
        post.append(score(nets[j], h, truth[t + 1]))
    return pre, post


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="runs/graph-prh-4090")
    p.add_argument("--objectives", nargs="+", default=["direct", "rollout", "jepa"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layout", default="split")
    p.add_argument("--device", default="cuda")
    p.add_argument("--align", type=int, nargs="+", default=[4, 16, 64])
    p.add_argument("--lengths", type=int, nargs="+", default=[2, 4, 8, 16])
    p.add_argument("--test", type=int, default=256)
    p.add_argument("--sequences", type=int, default=6)
    a = p.parse_args()
    torch.set_float32_matmul_precision("high")
    for objective in a.objectives:
        tag = f"{a.layout}-{objective}-s{a.seed}"
        nets, sets, s = load(a.run, tag, a.device)
        rng = random.Random(a.seed + 123)
        g = generator(a.device, a.seed + 456)
        fitted = {n: bridges(nets, sets, n, s, rng, g) for n in a.align}
        modes = [("oracle", None), ("decode", None), ("identity", None)]
        for n in a.align:
            modes += [(f"{k}_{n}", fitted[n][k]) for k in ("fresh", "trans", "shuf")]
        rows = []
        for size in (s["n"], 2 * s["n"], 4 * s["n"]):
            for length in a.lengths:
                acc = {}
                for _ in range(a.sequences):
                    x, adj = sample(a.test, size, s["degree"], a.device, g)
                    seq = [rng.choice(sets[t % 2]) for t in range(length)]
                    for mode, bridge in modes:
                        pre, post = trajectory(nets, sets, x, adj, seq, mode.split("_")[0], bridge)
                        cur = acc.setdefault(mode, [[0.0, 0.0, 0.0, 0.0] for _ in range(length)])
                        for t in range(length):
                            for k, v in enumerate(pre[t] + post[t]):
                                cur[t][k] += v / a.sequences
                for mode, steps in acc.items():
                    rows.append({"size": size, "length": length, "mode": mode,
                                 "steps": [{"t": t, "pre_node": r[0], "pre_exact": r[1],
                                            "post_node": r[2], "post_exact": r[3]}
                                           for t, r in enumerate(steps)]})
        out = Path(a.run) / f"handoff-{tag}.json"
        out.write_text(json.dumps({"objective": objective, "sets": sets, "settings": vars(a),
                                   "rows": rows}, indent=1))
        print("wrote", out, flush=True)
        # Compact view: length-8 trajectories at the training size, exact accuracy pre/post per step.
        for r in rows:
            if r["size"] == s["n"] and r["length"] == max(l for l in a.lengths if l <= 8):
                cells = " ".join(f"{st['pre_exact']:.2f}/{st['post_exact']:.2f}" for st in r["steps"])
                print(f"{objective:8s} {r['mode']:10s} {cells}", flush=True)


if __name__ == "__main__":
    main()

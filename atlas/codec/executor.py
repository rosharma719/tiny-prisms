"""Decoder-first computational compression: a shared recurrent executor conditioned on per-network codes.

No encoder, no operation labels, no primitives. The executor is a census block (the teachers' own
architecture, so states, trajectories and interventions are directly comparable) whose shared weights
are modulated by a per-network code z in R^K: every linear map gets a per-output-channel scale and
shift (FiLM), y -> y * (1 + z @ G_l) + z @ H_l, and the min-plus thresholds a shift z @ T. Codes are
optimized directly. Information each fit receives is that of the codec's BFC arm: the teacher's input
embedding and read-out heads (uncharged), its internal states (aligned coordinates) and edits of them.

Stages (see experiments/07-causal-codec/README.md):
  indep    Stage 0: an independent census block per network from random initialization, trained to
           convergence on all 512 training graphs. Is the computation reconstructible at all?
  shared   Stages 1-4: one executor + codes on the training networks (seeds 0, 1 of the training
           algorithms of partition 0). Then, with the executor frozen, codes are fitted for unseen
           networks of the training algorithms (seed 2) and for every network of the held-out algorithms,
           at several evidence budgets, and quantized to several bit widths. Rate is restricted by K and,
           with --qat, by quantizing codes during training.
           Baselines per held-out network, same evidence and steps: codes fitted on an untrained
           executor of the same shape, and an independent block trained from scratch.

    python -m atlas.codec.executor shared --K 128
    python -m atlas.codec.executor indep --nets census/bfs/seed2 census/dfs/seed2
"""
import argparse
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from atlas.codec import frontier as Fr
from atlas.codec.codec import Teacher, causal_loss, evaluate

OUT = Path("runs/codec")
LAYERS = {"a": "ba", "b": "bb", "g": "bg", "o": "bo", "f1": "bf1", "f2": "bf2"}


class Executor(torch.nn.Module):
    """Shared census block conditioned on a code z in R^K. Conditioning (the hypothesis it encodes):
      additive  W_l + reshape(z @ B_l): computations share a parameter-space basis (the codec's decoder
                on a trained block)
      inject    every linear's output shifted by z @ H_l at every recurrent step (== z as constant extra
                input channels): shared machinery, different persistent instructions
      film      outputs scaled and shifted, y * (1 + z @ G_l) + z @ H_l: shared mechanisms, selectively
                gated
    All three also shift the min-plus thresholds by z @ T."""

    def __init__(self, K, seed=0, conditioning="film"):
        super().__init__()
        from atlas.census.simulator import Replica
        rep = Replica(seed=seed).p
        self.p = torch.nn.ParameterDict({k: torch.nn.Parameter(v.detach().clone()) for k, v in rep.items()})
        self.K, self.conditioning = K, conditioning
        if K:  # small random conditioning maps, so codes act from the start (also in the untrained baseline)
            g = torch.Generator().manual_seed(seed + 7)
            r = lambda *s: torch.nn.Parameter(torch.randn(*s, generator=g) / K ** 0.5)
            if conditioning == "film":
                self.G = torch.nn.ParameterDict({w: r(K, rep[w].shape[1]) for w in LAYERS})
            if conditioning in ("film", "inject"):
                self.H = torch.nn.ParameterDict({w: r(K, rep[w].shape[1]) for w in LAYERS})
            if conditioning == "additive":
                self.B = torch.nn.ParameterDict({w: torch.nn.Parameter(torch.randn(K, rep[w].numel(), generator=g)
                                                                       * float(rep[w].std()) / K ** 0.5) for w in LAYERS})
            self.T = r(K, rep["th_t"].shape[0])

    def forward(self, z=None):
        if not self.K:
            return dict(self.p)
        out = dict(self.p)
        for w, bias in LAYERS.items():
            if self.conditioning == "film":
                gamma, beta = 1 + z @ self.G[w], z @ self.H[w]
                out[w] = self.p[w] * gamma[None, :]
                out[bias] = self.p[bias] * gamma + beta
            elif self.conditioning == "inject":
                out[bias] = self.p[bias] + z @ self.H[w]
            else:
                out[w] = self.p[w] + (z @ self.B[w]).reshape(self.p[w].shape)
        out["th_t"] = self.p["th_t"] + z @ self.T
        return out

    def shared_params(self):
        return sum(p.numel() for p in self.parameters())


def qcode(z, bits):
    """Uniform quantization of a code over its own range, straight-through; rate = bits*K + 32."""
    if not bits or bits >= 16:
        return z.half().float() if bits else z
    lo, hi = z.min().detach(), z.max().detach()
    step = (hi - lo).clamp_min(1e-12) / (2 ** bits - 1)
    q = lo + ((z - lo) / step).round() * step
    return z + (q - z).detach()


def code_bits(K, bits):
    return K * (bits if bits < 16 else 16) + (32 if bits < 16 else 0)


@torch.no_grad()
def exact32(blk, teacher_blk, head, outputs, x):
    """Exact executions on larger (32-node) graphs: the reconstruction against its teacher."""
    ref, _ = Fr.run(teacher_blk, head, outputs, x)
    got, _ = Fr.run(blk, head, outputs, x)
    ok = torch.ones(len(x["m"]), dtype=torch.bool, device=x["m"].device)
    for n, _ in outputs:
        ok &= (got[n][:, -1] == ref[n][:, -1]).reshape(len(ok), -1).all(-1)
    return ok.float().mean().item()


def fit_code(ex, teacher, K, steps, evidence, rng, bits=None, lr=3e-2, curve=None, ctx=None):
    """Optimize one code against the frozen executor; curve: {step: fidelity} at the given steps."""
    z = torch.nn.Parameter(torch.randn(K, device=teacher.x["m"].device) * 0.1)
    opt = torch.optim.Adam([z], lr)
    pool = torch.arange(evidence, device=z.device)
    for step in range(steps):
        if curve is not None and step in curve:
            fd = evaluate(ex(qcode(z.detach(), bits)), ctx)
            curve[step] = {"exact": fd["exact"], "agree": fd["agree"], "heldout_families": fd["heldout_families"]}
        idx = pool[torch.randint(len(pool), (min(16, evidence),), device=z.device)]
        loss = causal_loss(teacher, ex(qcode(z, bits)), teacher.batch(idx), causal=True, rng=rng)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return z.detach()


def train_block(teacher, steps, evidence, rng, seed, batch=16, lr=1e-3, log=None):
    ex = Executor(0, seed=seed).to(teacher.x["m"].device)
    opt = torch.optim.Adam(ex.parameters(), lr)
    pool = torch.arange(evidence, device=teacher.x["m"].device)
    t0 = perf_counter()
    for step in range(steps):
        idx = pool[torch.randint(len(pool), (min(batch, evidence),), device=pool.device)]
        loss = causal_loss(teacher, ex(), teacher.batch(idx), causal=True, rng=rng)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ex.parameters(), 1.0)
        opt.step()
        if log is not None and (step % 500 == 0 or step == steps - 1):
            log.append({"net": teacher.name, "step": step, "loss": float(loss), "seconds": perf_counter() - t0})
            print(json.dumps(log[-1]), flush=True)
    return {k: v.detach() for k, v in ex().items()}


def load(a):
    from safetensors.numpy import load_file
    from atlas.codec.codec import split_networks
    from atlas.codec.rebasin import align
    index = json.loads((Fr.TRAJ / "index.json").read_text())
    flats = {e["name"]: {k: np.asarray(v, np.float32) for k, v in load_file(Fr.ZOO / e["name"] / "model.safetensors").items()}
             for e in index}
    train_all, held_algo = split_networks(index, "algo")
    ref = flats[f"census/{sorted({e['task'] for e in train_all})[0]}/seed0"]
    flats = {n: align(ref, f)[0] for n, f in flats.items()}
    train = [e for e in train_all if not e["name"].endswith("seed2")]
    held_net = [e for e in train_all if e["name"].endswith("seed2")]
    return index, flats, train, held_net, held_algo


def row(blk, tch, ctx, evals, e, dev):
    x32 = {k: torch.from_numpy(evals[f"{e['task']}/eval32/{k}"]).to(dev) for k in Fr.KEYS}
    fd = evaluate(blk, ctx)
    return {**fd, "exact32": exact32(blk, tch.blk, tch.head, tch.outputs, x32)}


def main_indep(a):
    from atlas.codec.linear import context_from
    dev, rng = a.device, random.Random(a.seed)
    torch.manual_seed(a.seed)
    graphs, evals = np.load(OUT / "codec-graphs.npz"), np.load(OUT / "frontier-graphs.npz")
    index, flats, *_ = load(a)
    entries = [e for e in index if e["name"] in a.nets]
    out = OUT / f"executor-indep-{a.tag}.json"
    res = {"args": vars(a), "log": [], "rows": []}
    for e in entries:
        tch = Teacher(e, flats[e["name"]], graphs, dev)
        t1 = perf_counter()
        blk = train_block(tch, a.steps, a.evidence, rng, a.seed, log=res["log"])
        ctx = context_from(e, flats[e["name"]], evals, dev)
        r = {"net": e["name"], "evidence": a.evidence, "steps": a.steps, "seconds": perf_counter() - t1,
             "graph_loops": a.steps * 16 * 22, **row(blk, tch, ctx, evals, e, dev)}
        res["rows"].append(r)
        print(f"{e['name']:40s} agree {r['agree']:.4f} exact {r['exact']:.3f} exact32 {r['exact32']:.3f} "
              f"trained-fam {r['trained_families']:.3f} heldout-fam {r['heldout_families']:.3f}", flush=True)
        out.write_text(json.dumps(res, indent=1))


def main_shared(a):
    from atlas.codec.linear import context_from
    dev, rng = a.device, random.Random(a.seed)
    torch.manual_seed(a.seed)
    graphs, evals = np.load(OUT / "codec-graphs.npz"), np.load(OUT / "frontier-graphs.npz")
    index, flats, train, held_net, held_algo = load(a)
    if a.families:  # accumulation: the first N training algorithms (fixed order), same steps and capacity
        order = sorted({e["task"] for e in train})
        random.Random(1).shuffle(order)
        keep = set(order[:a.families])
        train = [e for e in train if e["task"] in keep]
    if a.held_nets is not None:
        held_net = held_net[:a.held_nets]
    if a.held_seeds is not None:
        held_algo = [e for e in held_algo if int(e["name"].rsplit("seed", 1)[1]) in a.held_seeds]
    teachers = {e["name"]: Teacher(e, flats[e["name"]], graphs, dev) for e in train + held_net + held_algo}
    ex = Executor(a.K, seed=a.seed, conditioning=a.conditioning).to(dev)
    codes = {e["name"]: torch.nn.Parameter(torch.randn(a.K, device=dev) * 0.1) for e in train}
    opt = torch.optim.Adam([{"params": list(ex.parameters()), "lr": a.lr},
                            {"params": list(codes.values()), "lr": a.code_lr}])
    names = [e["name"] for e in train]
    tag = (f"{a.conditioning}-K{a.K}" + (f"-qat{a.qat}" if a.qat else "") + (f"-fam{a.families}" if a.families else "")
           + f"-s{a.seed}")
    out = OUT / f"executor-shared-{tag}.json"
    res = {"args": vars(a), "train": names, "log": [], "rows": [], "shared_params": ex.shared_params()}
    t0 = perf_counter()
    for step in range(a.steps):
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for n in rng.sample(names, a.nets):
            tch = teachers[n]
            idx = torch.randint(len(tch.x["m"]), (a.batch,), device=dev)
            l = causal_loss(tch, ex(qcode(codes[n], a.qat)), tch.batch(idx), causal=True, rng=rng) / a.nets
            l.backward()
            loss += float(l)
        torch.nn.utils.clip_grad_norm_(list(ex.parameters()) + list(codes.values()), 1.0)
        opt.step()
        if step % 250 == 0 or step == a.steps - 1:
            res["log"].append({"step": step, "loss": loss, "seconds": perf_counter() - t0})
            print(json.dumps(res["log"][-1]), flush=True)
    res["pretrain_seconds"] = perf_counter() - t0
    res["pretrain_graph_loops"] = a.steps * a.nets * a.batch * 22
    ex.requires_grad_(False)
    torch.save({"args": vars(a), "executor": ex.state_dict(), "codes": {n: c.detach().cpu() for n, c in codes.items()}},
               out.with_suffix(".pt"))

    # Stage 1: the training networks themselves, with their trained codes
    for e in train:
        if not a.train_eval:
            break
        ctx = context_from(e, flats[e["name"]], evals, dev)
        for bits in a.bits:
            r = row(ex(qcode(codes[e["name"]].detach(), bits)), teachers[e["name"]], ctx, evals, e, dev)
            res["rows"].append({"set": "train", "net": e["name"], "fit": "trained", "bits": bits, "rate_bits": code_bits(a.K, bits), **r})
        print(f"train {e['name']:40s} exact {r['exact']:.3f} heldout-fam {r['heldout_families']:.3f}", flush=True)
        out.write_text(json.dumps(res, indent=1))

    # Stages 3-4: codes for unseen networks; baselines on the same evidence
    fitted = {}
    untrained = Executor(a.K, seed=a.seed + 100, conditioning=a.conditioning).to(dev).requires_grad_(False)
    for group, entries in (("held_net", held_net), ("held_algo", held_algo)):
        for e in entries:
            tch = teachers[e["name"]]
            ctx = context_from(e, flats[e["name"]], evals, dev)
            for evidence in a.evidence:
                for fit, model in (("pretrained", ex), ("untrained", untrained)):
                    t1 = perf_counter()
                    curve = {k: None for k in a.curve} if fit == "pretrained" else None
                    z = fit_code(model, tch, a.K, a.code_steps, evidence, rng, bits=a.qat, curve=curve, ctx=ctx)
                    sec = perf_counter() - t1
                    fitted.setdefault(e["name"], {})[f"{fit}-{evidence}"] = z.cpu()
                    for bits in a.bits:
                        r = row(model(qcode(z, bits)), tch, ctx, evals, e, dev)
                        res["rows"].append({"set": group, "net": e["name"], "fit": fit, "evidence": evidence, "bits": bits,
                                            "curve": {str(k): v for k, v in curve.items()} if curve else None,
                                            "rate_bits": code_bits(a.K, bits), "fit_steps": a.code_steps,
                                            "fit_graph_loops": a.code_steps * min(16, evidence) * 22, "fit_seconds": sec, **r})
                    print(f"{group:9s} {e['name']:36s} ev {evidence:4d} {fit:10s} exact {r['exact']:.3f} exact32 {r['exact32']:.3f} "
                          f"agree {r['agree']:.4f} heldout-fam {r['heldout_families']:.3f}", flush=True)
                if a.scratch:
                    t1 = perf_counter()
                    blk = train_block(tch, a.code_steps, evidence, rng, a.seed)
                    r = row(blk, tch, ctx, evals, e, dev)
                    res["rows"].append({"set": group, "net": e["name"], "fit": "scratch", "evidence": evidence, "bits": 16,
                                        "rate_bits": 146424 * 16, "fit_steps": a.code_steps,
                                        "fit_graph_loops": a.code_steps * min(16, evidence) * 22,
                                        "fit_seconds": perf_counter() - t1, **r})
                    print(f"{group:9s} {e['name']:36s} ev {evidence:4d} scratch    exact {r['exact']:.3f} exact32 {r['exact32']:.3f} "
                          f"agree {r['agree']:.4f} heldout-fam {r['heldout_families']:.3f}", flush=True)
                out.write_text(json.dumps(res, indent=1))
    out.write_text(json.dumps(res, indent=1))
    torch.save({"args": vars(a), "executor": ex.state_dict(), "untrained": untrained.state_dict(),
                "codes": {n: c.detach().cpu() for n, c in codes.items()}, "fitted": fitted}, out.with_suffix(".pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    s = sub.add_parser("shared")
    s.add_argument("--K", type=int, default=128)
    s.add_argument("--qat", type=int, default=None, help="quantize codes to this many bits during training")
    s.add_argument("--steps", type=int, default=4000)
    s.add_argument("--nets", type=int, default=2)
    s.add_argument("--batch", type=int, default=16)
    s.add_argument("--lr", type=float, default=1e-3)
    s.add_argument("--code-lr", type=float, default=1e-2)
    s.add_argument("--code-steps", type=int, default=500)
    s.add_argument("--evidence", type=int, nargs="+", default=[16, 128])
    s.add_argument("--bits", type=int, nargs="+", default=[2, 4, 8, 16])
    s.add_argument("--conditioning", choices=["film", "inject", "additive"], default="film")
    s.add_argument("--families", type=int, default=None, help="train on only this many training algorithms")
    s.add_argument("--held-nets", type=int, default=None, help="at most this many unseen networks of training algorithms")
    s.add_argument("--curve", type=int, nargs="+", default=[0, 50, 100, 200], help="fit steps at which to score")
    s.add_argument("--held-seeds", type=int, nargs="+", default=None, help="seeds of held-out algorithms to fit")
    s.add_argument("--train-eval", action="store_true", help="also score the training networks (Stage 1)")
    s.add_argument("--scratch", action="store_true", help="also train an independent block per held-out network")
    i = sub.add_parser("indep")
    i.add_argument("--nets", nargs="+", required=True)
    i.add_argument("--steps", type=int, default=3000)
    i.add_argument("--evidence", type=int, default=512)
    i.add_argument("--tag", default="0")
    for q in (s, i):
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--device", default="cuda")
    a = p.parse_args()
    main_shared(a) if a.step == "shared" else main_indep(a)

"""Decoder-first computational compression: a shared recurrent executor conditioned on per-network codes.

No encoder, no operation labels, no primitives, no slots. The executor is a census block (the teachers'
own architecture and width, so states, trajectories and interventions are directly comparable) whose
shared weights are conditioned on a per-network code z in R^K at every recurrent iteration (the
conditioned block is the loop body). Conditioning maps start near identity (~1% modulation), so the
executor begins as an ordinary recurrent network. See Executor for the three conditionings.

Information. Every fit receives the teacher's input embedding and read-out heads (algorithm-specific,
exact, uncharged) and evidence graphs from its task's sampler (runs/codec/codec-graphs.npz, disjoint from
the evaluation graphs and their interventions in frontier-graphs.npz). Objectives:
  b    behavior: the teacher's decisions after every loop (black-box)
  bt   + trajectory: the teacher's internal states (rollout and teacher-forced)
  btc  + causal: continuations of edited states (shift, swap at loops 1, 2); shift@3, swap@3, delete,
       negate are never trained on and are reported as held-out intervention families
States are in Git Re-Basin aligned coordinates: each network is matched to a reference from the training
partition using its weights only (never trajectories or interventions). The permutations are side
information a reconstruction in original coordinates would need: ALIGN_BITS, reported with the rate.
Algorithm identities are used only to build splits; the model never receives them.

Splits (partition 0 of atlas/codec/linear.py): train = seeds 0, 1 of the 8 training algorithms (16
networks); held_net = their seed 2 (8); held_algo = all seeds of the 4 held-out algorithms (12).

Acquisition of a held-out network (fits), at matched evidence and steps, with curves:
  pretrained  code fitted on the frozen pretrained executor      (computational reuse)
  untrained   code fitted on a frozen random executor            (expressiveness of conditioning alone)
  scratch     independent census block from random init          (ordinary learning efficiency)
  finetune    every parameter of the pretrained executor + code  (conventional transfer learning)

    python -m atlas.codec.executor shared --K 128 --fits none           # pretrain, save the executor
    python -m atlas.codec.executor fit --pt runs/codec/executor-shared-film-K128-btc-s0.pt --shard 0 --of 4
    python -m atlas.codec.executor indep --nets census/dfs/seed0       # Stage 0 ceiling
"""
import argparse
import copy
import json
import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from atlas.codec import frontier as Fr
from atlas.codec.codec import Teacher, causal_loss, evaluate

OUT = Path("runs/codec")
LAYERS = {"a": "ba", "b": "bb", "g": "bg", "o": "bo", "f1": "bf1", "f2": "bf2"}
OBJECTIVES = {"b": (False, False), "bt": (True, False), "btc": (True, True)}  # (states seen, causal)
ALIGN_BITS = sum(math.lgamma(n + 1) for n in (128, 312, 32, 64)) / math.log(2)  # residual, mlp, count pairs, witness
BLOCK_BITS = 146424 * 16


def objective_loss(obj, teacher, blk, x, rng):
    states, causal = OBJECTIVES[obj]
    return causal_loss(teacher, blk, x, causal=causal, rng=rng, states_seen=states)


class Executor(torch.nn.Module):
    """Shared census block conditioned on a code z in R^K. Conditioning (the hypothesis it encodes):
      additive  W_l + reshape(z @ B_l): computations share a parameter-space basis (the codec's decoder
                on a trained block)
      inject    every linear's output shifted by z @ H_l at every recurrent step (== z as constant extra
                input channels): shared machinery, different persistent instructions
      film      outputs scaled and shifted, y * (1 + z @ G_l) + z @ H_l: shared mechanisms, selectively
                gated
    All three also shift the min-plus thresholds by z @ T."""

    def __init__(self, K, seed=0, conditioning="film", init=0.1):
        super().__init__()
        from atlas.census.simulator import Replica
        rep = Replica(seed=seed).p
        self.p = torch.nn.ParameterDict({k: torch.nn.Parameter(v.detach().clone()) for k, v in rep.items()})
        self.K, self.conditioning = K, conditioning
        if K:  # near-identity start: maps of scale init/sqrt(K), codes of scale 0.1 -> ~1% modulation
            g = torch.Generator().manual_seed(seed + 7)
            r = lambda *s: torch.nn.Parameter(torch.randn(*s, generator=g) * init / K ** 0.5)
            if conditioning == "film":
                self.G = torch.nn.ParameterDict({w: r(K, rep[w].shape[1]) for w in LAYERS})
            if conditioning in ("film", "inject"):
                self.H = torch.nn.ParameterDict({w: r(K, rep[w].shape[1]) for w in LAYERS})
            if conditioning == "additive":
                self.B = torch.nn.ParameterDict({w: torch.nn.Parameter(torch.randn(K, rep[w].numel(), generator=g)
                                                                       * float(rep[w].std()) * init / K ** 0.5) for w in LAYERS})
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


@torch.no_grad()
def trajectory_error(blk, ctx):
    """Autonomous rollout state error against the teacher, normalized per loop, averaged over loops."""
    _, ts = Fr.run(ctx["blk"], ctx["head"], ctx["outputs"], ctx["x"])
    _, ss = Fr.run(blk, ctx["head"], ctx["outputs"], ctx["x"])
    return float(np.mean([((s - t).pow(2).mean() / t.var().clamp_min(1e-6)).item() for s, t in zip(ss[1:], ts[1:])]))


def row(blk, tch, ctx, evals, e, dev):
    x32 = {k: torch.from_numpy(evals[f"{e['task']}/eval32/{k}"]).to(dev) for k in Fr.KEYS}
    fd = evaluate(blk, ctx)
    return {**fd, "exact32": exact32(blk, tch.blk, tch.head, tch.outputs, x32), "trajectory": trajectory_error(blk, ctx)}


def acquire(kind, ex, untrained, tch, ctx, a, evidence, rng, z0):
    """One acquisition run. Returns (block for a given number of code bits, code or None, curve)."""
    dev = tch.x["m"].device
    if kind == "scratch":
        model, z = Executor(0, seed=a.seed).to(dev), None
        groups = [{"params": list(model.parameters()), "lr": a.lr}]
    else:
        model = untrained if kind == "untrained" else (copy.deepcopy(ex) if kind == "finetune" else ex)
        model.requires_grad_(kind == "finetune")
        z = torch.nn.Parameter(z0.clone())
        groups = [{"params": [z], "lr": a.fit_lr}] + ([{"params": list(model.parameters()), "lr": a.lr}] if kind == "finetune" else [])
    block = (lambda bits=None: model()) if z is None else (lambda bits=None: model(qcode(z, bits)))
    opt = torch.optim.Adam(groups)
    params = [p for g in groups for p in g["params"]]
    pool = torch.arange(evidence, device=dev)
    curve, t0 = {}, perf_counter()
    for step in range(a.fit_steps + 1):
        if step in a.curve or step == a.fit_steps:
            with torch.no_grad():
                fd = evaluate({k: v.detach() for k, v in block(a.qat).items()}, ctx)
            curve[step] = {"exact": fd["exact"], "agree": fd["agree"], "trained_families": fd["trained_families"],
                           "heldout_families": fd["heldout_families"], "seconds": perf_counter() - t0}
        if step == a.fit_steps:
            break
        idx = pool[torch.randint(len(pool), (min(16, evidence),), device=dev)]
        loss = objective_loss(a.objective, tch, block(a.qat), tch.batch(idx), rng)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    model.requires_grad_(False)
    return (lambda bits: {k: v.detach() for k, v in block(bits).items()}), (None if z is None else z.detach()), curve


def train_block(teacher, steps, evidence, rng, seed, objective="btc", batch=16, lr=1e-3, log=None):
    ex = Executor(0, seed=seed).to(teacher.x["m"].device)
    opt = torch.optim.Adam(ex.parameters(), lr)
    pool = torch.arange(evidence, device=teacher.x["m"].device)
    t0 = perf_counter()
    for step in range(steps):
        idx = pool[torch.randint(len(pool), (min(batch, evidence),), device=pool.device)]
        loss = objective_loss(objective, teacher, ex(), teacher.batch(idx), rng)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ex.parameters(), 1.0)
        opt.step()
        if log is not None and (step % 500 == 0 or step == steps - 1):
            log.append({"net": teacher.name, "step": step, "loss": float(loss), "seconds": perf_counter() - t0})
            print(json.dumps(log[-1]), flush=True)
    return {k: v.detach() for k, v in ex().items()}


def load():
    from safetensors.numpy import load_file
    from atlas.codec.codec import split_networks
    from atlas.codec.rebasin import align
    index = json.loads((Fr.TRAJ / "index.json").read_text())
    flats = {e["name"]: {k: np.asarray(v, np.float32) for k, v in load_file(Fr.ZOO / e["name"] / "model.safetensors").items()}
             for e in index}
    train_all, held_algo = split_networks(index, "algo")
    ref = flats[f"census/{sorted({e['task'] for e in train_all})[0]}/seed0"]
    flats = {n: align(ref, f)[0] for n, f in flats.items()}  # weights only
    train = [e for e in train_all if not e["name"].endswith("seed2")]
    held_net = [e for e in train_all if e["name"].endswith("seed2")]
    return index, flats, train, held_net, held_algo


def select(a, train, held_net, held_algo):
    if a.families:  # accumulation: the first N training algorithms in a fixed shuffled order
        order = sorted({e["task"] for e in train})
        random.Random(a.order).shuffle(order)  # nested within an ordering; --order gives another ordering
        train = [e for e in train if e["task"] in set(order[:a.families])]
    held_net = held_net[:a.held_nets] if a.held_nets is not None else held_net
    if a.held_seeds is not None:
        held_algo = [e for e in held_algo if int(e["name"].rsplit("seed", 1)[1]) in a.held_seeds]
    return train, held_net, held_algo


def tag_of(a):
    return (f"{a.conditioning}-K{a.K}-{a.objective}" + (f"-qat{a.qat}" if a.qat else "")
            + (f"-fam{a.families}" + (f"o{a.order}" if a.order != 1 else "") if a.families else "") + f"-s{a.seed}")


def fit_networks(a, ex, untrained, codes, entries, teachers, flats, evals, out, res):
    from atlas.codec.linear import context_from
    dev = a.device
    z0 = torch.stack(list(codes.values())).mean(0).detach() if codes else torch.zeros(a.K, device=dev)
    fitted = {}
    for group, e in entries:
        tch = teachers[e["name"]]
        ctx = context_from(e, flats[e["name"]], evals, dev)
        rng = random.Random(a.seed)
        for evidence in a.evidence:
            for kind in a.fits:
                block, z, curve = acquire(kind, ex, untrained, tch, ctx, a, evidence, rng, z0)
                if z is not None:
                    fitted.setdefault(e["name"], {})[f"{kind}-{evidence}"] = z.cpu()
                for bits in (a.bits if kind in ("pretrained", "untrained") else [None]):
                    r = row(block(bits), tch, ctx, evals, e, dev)
                    rate = code_bits(a.K, bits) if bits else BLOCK_BITS
                    res["rows"].append({"set": group, "net": e["name"], "fit": kind, "evidence": evidence, "bits": bits,
                                        "rate_bits": rate, "align_bits": ALIGN_BITS, "fit_steps": a.fit_steps,
                                        "fit_graph_loops": a.fit_steps * min(16, evidence) * 22, "curve": curve, **r})
                torch.save(fitted, out.with_suffix(".codes.pt"))  # incremental: an interrupted run keeps its codes
                print(f"{group:9s} {e['name']:36s} ev {evidence:4d} {kind:10s} exact {r['exact']:.3f} exact32 {r['exact32']:.3f} "
                      f"agree {r['agree']:.4f} traj {r['trajectory']:.3f} heldout-fam {r['heldout_families']:.3f}", flush=True)
                out.write_text(json.dumps(res, indent=1))
    torch.save(fitted, out.with_suffix(".codes.pt"))


def common(a):
    torch.manual_seed(a.seed)
    graphs, evals = np.load(OUT / "codec-graphs.npz"), np.load(OUT / "frontier-graphs.npz")
    index, flats, train, held_net, held_algo = load()
    train, held_net, held_algo = select(a, train, held_net, held_algo)
    entries = [("held_net", e) for e in held_net] + [("held_algo", e) for e in held_algo]
    if a.of > 1:
        entries = entries[a.shard::a.of]
    return graphs, evals, flats, train, entries


def main_shared(a):
    from atlas.codec.linear import context_from
    dev, rng = a.device, random.Random(a.seed)
    graphs, evals, flats, train, entries = common(a)
    need = train + [e for _, e in entries]
    teachers = {e["name"]: Teacher(e, flats[e["name"]], graphs, dev) for e in need}
    ex = Executor(a.K, seed=a.seed, conditioning=a.conditioning, init=a.init).to(dev)
    codes = {e["name"]: torch.nn.Parameter(torch.randn(a.K, device=dev) * 0.1) for e in train}
    opt = torch.optim.Adam([{"params": list(ex.parameters()), "lr": a.lr},
                            {"params": list(codes.values()), "lr": a.code_lr}])
    names = [e["name"] for e in train]
    out = OUT / f"executor-shared-{tag_of(a)}.json"
    res = {"args": vars(a), "train": names, "log": [], "rows": [], "shared_params": ex.shared_params(),
           "align_bits": ALIGN_BITS}
    t0 = perf_counter()
    for step in range(a.steps):
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for n in rng.sample(names, min(a.nets, len(names))):
            tch = teachers[n]
            idx = torch.randint(len(tch.x["m"]), (a.batch,), device=dev)
            l = objective_loss(a.objective, tch, ex(qcode(codes[n], a.qat)), tch.batch(idx), rng) / a.nets
            l.backward()
            loss += float(l.detach())
        torch.nn.utils.clip_grad_norm_(list(ex.parameters()) + list(codes.values()), 1.0)
        opt.step()
        if step % 250 == 0 or step == a.steps - 1:
            res["log"].append({"step": step, "loss": loss, "seconds": perf_counter() - t0})
            print(json.dumps(res["log"][-1]), flush=True)
            out.write_text(json.dumps(res, indent=1))
        if step % 500 == 499:  # interrupted pretraining keeps a checkpoint (the final one gates the fits)
            torch.save({"args": vars(a), "step": step, "executor": ex.state_dict(),
                        "codes": {n: c.detach().cpu() for n, c in codes.items()}}, out.with_suffix(".partial.pt"))
    res["pretrain_seconds"] = perf_counter() - t0
    res["pretrain_graph_loops"] = a.steps * a.nets * a.batch * 22
    ex.requires_grad_(False)
    untrained = Executor(a.K, seed=a.seed + 100, conditioning=a.conditioning, init=a.init).to(dev).requires_grad_(False)
    torch.save({"args": vars(a), "executor": ex.state_dict(), "untrained": untrained.state_dict(),
                "codes": {n: c.detach().cpu() for n, c in codes.items()}}, out.with_suffix(".pt"))
    out.write_text(json.dumps(res, indent=1))

    if a.train_eval:  # Stage 1 (sharing): the training networks with their own trained codes
        for e in train:
            ctx = context_from(e, flats[e["name"]], evals, dev)
            for bits in a.bits:
                r = row(ex(qcode(codes[e["name"]].detach(), bits)), teachers[e["name"]], ctx, evals, e, dev)
                res["rows"].append({"set": "train", "net": e["name"], "fit": "trained", "bits": bits,
                                    "rate_bits": code_bits(a.K, bits), "align_bits": ALIGN_BITS, **r})
            print(f"train     {e['name']:36s} exact {r['exact']:.3f} exact32 {r['exact32']:.3f} agree {r['agree']:.4f} "
                  f"traj {r['trajectory']:.3f} heldout-fam {r['heldout_families']:.3f}", flush=True)
            out.write_text(json.dumps(res, indent=1))
    if a.fits:
        fit_networks(a, ex, untrained, {n: c.detach() for n, c in codes.items()}, entries, teachers, flats, evals, out, res)


def main_fit(a):
    """Acquisition for a shard of held-out networks with a saved pretrained executor."""
    saved = torch.load(a.pt, map_location=a.device)
    for k in ("K", "conditioning", "objective", "seed", "families", "qat", "init", "order"):
        setattr(a, k, saved["args"].get(k, getattr(a, k, None)))
    graphs, evals, flats, _, entries = common(a)
    teachers = {e["name"]: Teacher(e, flats[e["name"]], graphs, a.device) for _, e in entries}
    ex = Executor(a.K, seed=a.seed, conditioning=a.conditioning, init=a.init).to(a.device)
    ex.load_state_dict(saved["executor"])
    untrained = Executor(a.K, seed=a.seed + 100, conditioning=a.conditioning, init=a.init).to(a.device)
    untrained.load_state_dict(saved["untrained"])
    ex.requires_grad_(False), untrained.requires_grad_(False)
    out = OUT / f"executor-fit-{tag_of(a)}-{a.label}{a.shard}of{a.of}.json"
    res = {"args": vars(a), "rows": [], "align_bits": ALIGN_BITS}
    fit_networks(a, ex, untrained, {n: c.to(a.device) for n, c in saved["codes"].items()}, entries, teachers, flats, evals, out, res)


def main_indep(a):
    from atlas.codec.linear import context_from
    dev, rng = a.device, random.Random(a.seed)
    torch.manual_seed(a.seed)
    graphs, evals = np.load(OUT / "codec-graphs.npz"), np.load(OUT / "frontier-graphs.npz")
    index, flats, *_ = load()
    entries = [e for e in index if e["name"] in a.nets]
    out = OUT / f"executor-indep-{a.tag}.json"
    res = {"args": vars(a), "log": [], "rows": []}
    blocks = {}
    for e in entries:
        tch = Teacher(e, flats[e["name"]], graphs, dev)
        t1 = perf_counter()
        blk = train_block(tch, a.steps, a.evidence, rng, a.seed, objective=a.objective, log=res["log"])
        ctx = context_from(e, flats[e["name"]], evals, dev)
        r = {"net": e["name"], "evidence": a.evidence, "steps": a.steps, "seconds": perf_counter() - t1,
             "graph_loops": a.steps * 16 * 22, **row(blk, tch, ctx, evals, e, dev)}
        res["rows"].append(r)
        blocks[e["name"]] = {k: v.cpu() for k, v in blk.items()}
        torch.save({"args": vars(a), "blocks": blocks}, out.with_suffix(".pt"))  # for atlas/codec/failure.py
        print(f"{e['name']:40s} agree {r['agree']:.4f} exact {r['exact']:.3f} exact32 {r['exact32']:.3f} traj {r['trajectory']:.3f} "
              f"trained-fam {r['trained_families']:.3f} heldout-fam {r['heldout_families']:.3f}", flush=True)
        out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    s, f, i = sub.add_parser("shared"), sub.add_parser("fit"), sub.add_parser("indep")
    s.add_argument("--K", type=int, default=128)
    s.add_argument("--conditioning", choices=["film", "inject", "additive"], default="film")
    s.add_argument("--init", type=float, default=0.1, help="conditioning-map scale (near identity)")
    s.add_argument("--qat", type=int, default=None, help="quantize codes to this many bits during training")
    s.add_argument("--families", type=int, default=None, help="train on only this many training algorithms")
    s.add_argument("--order", type=int, default=1, help="seed of the family ordering (subsets nested within it)")
    s.add_argument("--steps", type=int, default=3000)
    s.add_argument("--nets", type=int, default=2)
    s.add_argument("--batch", type=int, default=16)
    s.add_argument("--code-lr", type=float, default=1e-2)
    s.add_argument("--train-eval", action="store_true", help="also score the training networks (Stage 1)")
    f.add_argument("--pt", required=True)
    f.add_argument("--label", default="")
    for q in (s, f):
        q.add_argument("--objective", choices=list(OBJECTIVES), default="btc")
        q.add_argument("--lr", type=float, default=1e-3)
        q.add_argument("--fits", nargs="*", default=["pretrained", "untrained"],
                       choices=["pretrained", "untrained", "scratch", "finetune"])
        q.add_argument("--fit-steps", type=int, default=300)
        q.add_argument("--fit-lr", type=float, default=3e-2)
        q.add_argument("--curve", type=int, nargs="+", default=[0, 25, 50, 100, 200])
        q.add_argument("--evidence", type=int, nargs="+", default=[16, 128])
        q.add_argument("--bits", type=int, nargs="+", default=[2, 4, 8, 16])
        q.add_argument("--held-nets", type=int, default=None, help="at most this many unseen networks of training algorithms")
        q.add_argument("--held-seeds", type=int, nargs="+", default=None, help="seeds of held-out algorithms to fit")
        q.add_argument("--shard", type=int, default=0)
        q.add_argument("--of", type=int, default=1)
    i.add_argument("--nets", nargs="+", required=True)
    i.add_argument("--steps", type=int, default=5000)
    i.add_argument("--evidence", type=int, default=512)
    i.add_argument("--objective", choices=list(OBJECTIVES), default="btc")
    i.add_argument("--tag", default="0")
    for q in (s, f, i):
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.step == "fit":
        a.families = a.qat = None
        a.order = 1
    {"shared": main_shared, "fit": main_fit, "indep": main_indep}[a.step](a)

"""Paired factorial pilot: self-state interventions, not teacher-state injection.

The census input/output heads and weight-based alignment are supplied to every arm.
This is a shared-coordinate intervention oracle, NOT unrestricted black-box access.
Run independently of the legacy executor experiments and preserve their results.
"""
import argparse
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

ARMS = {"b": (False, False), "bt": (True, False),
        "bc": (False, True), "btc": (True, True)}


def normalized_state_loss(z, target):
    return F.mse_loss(z, target) / target.var(unbiased=False).clamp_min(1e-6)


def factorial_loss(teacher, blk, x, arm, family, edit_seed, *, run, step, edit,
                   decision, loops, stats=None):
    """Pure loss; dependencies injected for smoke tests. The oracle holds all teacher states
    internally, but only ordinary decision targets enter b/bc. No teacher-forced step or
    teacher-state injection. The common input embedding is the sole teacher state supplied
    to all students. In causal arms the same edit descriptor is applied to OWN state.

    All arms get early-stop decisions, not just final endpoints. Trajectory supervision
    is applied to natural rollouts and, when causal supervision is present, edited rollouts.
    """
    see_states, causal = ARMS[arm]
    with torch.no_grad():
        decisions, teacher_states = run(teacher.blk, teacher.head, teacher.outputs, x, loops=loops)
    natural = [teacher_states[0].detach()]
    loss = natural[0].new_zeros(())
    decision_count = state_count = 0
    for t in range(loops):
        natural.append(step(blk, natural[-1], x["m"]))
        targets = {n: d[:, t] for n, d in decisions.items()}
        loss = loss + decision(teacher.head, teacher.outputs, natural[-1], targets) / loops
        decision_count += sum(v.numel() for v in targets.values())
        if see_states:
            loss = loss + normalized_state_loss(natural[-1], teacher_states[t+1]) / loops
            state_count += teacher_states[t+1].numel()
    graph_loops = 2 * loops * len(x["m"])
    if causal:
        kind, at = family.split("@")
        at = int(at)
        remaining = loops - at
        if not 0 < at < loops:
            raise ValueError("intervention must be strictly inside rollout")
        with torch.no_grad():
            t_start = edit(teacher_states[at], np.random.default_rng(edit_seed), kind)
            edited_dec, edited_states = run(teacher.blk, teacher.head, teacher.outputs, x,
                                           z=t_start, loops=remaining)
        # Critical: independent application of the same edit, no teacher activation copied.
        z = edit(natural[at], np.random.default_rng(edit_seed), kind)
        for t in range(remaining):
            z = step(blk, z, x["m"])
            targets = {n: d[:, t] for n, d in edited_dec.items()}
            loss = loss + decision(teacher.head, teacher.outputs, z, targets) / remaining
            decision_count += sum(v.numel() for v in targets.values())
            if see_states:
                loss = loss + normalized_state_loss(z, edited_states[t+1]) / remaining
                state_count += edited_states[t+1].numel()
        graph_loops += 2 * remaining * len(x["m"])
    if stats is not None:
        for k, v in {"graph_loops": graph_loops, "decision_elements": decision_count,
                     "state_elements": state_count, "graphs": len(x["m"]),
                     "edit_queries": len(x["m"]) if causal else 0}.items():
            stats[k] = stats.get(k, 0) + v
    return loss


@torch.no_grad()
def self_edit_evaluate(blk, ctx):
    """Autonomous edited rollout; report changed/recomputed targets and all decisions.
    Same oracle descriptors and masks as legacy context_from, but never use its starts
    for recipient execution. Report zero-count families as null, not zero fidelity."""
    from atlas.codec import frontier as Fr
    from atlas.codec.codec import TRAIN_FAMILIES, HELDOUT_FAMILIES
    _, natural = Fr.run(blk, ctx["head"], ctx["outputs"], ctx["xe"])
    families = {}
    for fam, (_, at, want, rec) in ctx["edits"].items():
        kind = fam.split("@")[0]
        start = Fr.edit(natural[at], np.random.default_rng(1000 + at + 17 * len(kind)), kind)
        got, _ = Fr.run(blk, ctx["head"], ctx["outputs"], ctx["xe"],
                        z=start, loops=Fr.LOOPS-at)
        right = count = all_right = all_count = 0
        whole = torch.ones(len(ctx["xe"]["m"]), dtype=torch.bool, device=start.device)
        for n, _ in ctx["outputs"]:
            eq = got[n][:, -1] == want[n]
            right += int((eq & rec[n]).sum())
            count += int(rec[n].sum())
            all_right += int(eq.sum())
            all_count += eq.numel()
            whole &= eq.reshape(len(whole), -1).all(-1)
        families[fam] = {"right": right, "count": count, "all_right": all_right,
                         "all_count": all_count, "whole": float(whole.float().mean())}
    def pooled(fs):
        a = sum(families[f]["right"] for f in fs)
        b = sum(families[f]["count"] for f in fs)
        return a / b if b else None
    return {"self_edit_families": families,
            "self_edit_trained": pooled(TRAIN_FAMILIES),
            "self_edit_heldout": pooled(HELDOUT_FAMILIES)}


def main():
    from atlas.codec import frontier as Fr
    from atlas.codec.codec import Teacher, TRAIN_FAMILIES, decision_loss, evaluate
    from atlas.codec.executor import Executor, load, OUT, trajectory_error, exact32
    from atlas.codec.linear import context_from
    from atlas.census.simulator import census_loop
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nets", nargs="+", required=True)
    p.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--evidence", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--tag", required=True)
    p.add_argument("--eval-every", type=int, default=250)
    a = p.parse_args()
    if min(a.steps, a.batch, a.evidence, a.eval_every) <= 0:
        p.error("positive steps, batch, evidence and eval-every required")
    if len(set(a.nets)) != len(a.nets) or len(set(a.arms)) != len(a.arms) or len(set(a.seeds)) != len(a.seeds):
        p.error("duplicate network, arm, or seed")
    graphs = np.load(OUT / "codec-graphs.npz")
    evals = np.load(OUT / "frontier-graphs.npz")
    index, flats, *_ = load()
    entries = {e["name"]: e for e in index}
    if not set(a.nets) <= entries.keys():
        p.error("unknown networks: " + str(set(a.nets) - entries.keys()))
    out = OUT / ("factorial-" + a.tag)
    out.mkdir(parents=True, exist_ok=False)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2))
    for net in a.nets:
        e = entries[net]
        teacher = Teacher(e, flats[net], graphs, a.device)
        if a.evidence > len(teacher.x["m"]):
            raise ValueError("evidence exceeds training pool")
        ctx = context_from(e, flats[net], evals, a.device)
        x32 = {k: torch.from_numpy(evals[f"{e['task']}/eval32/{k}"]).to(a.device)
               for k in Fr.KEYS}
        for seed in a.seeds:
            # Precompute paired batches and edit specs independent of arm, optimizer and device.
            g = torch.Generator().manual_seed(seed)
            batches = torch.randint(a.evidence, (a.steps, min(a.batch, a.evidence)), generator=g)
            rng = random.Random(seed)
            edits = [(rng.choice(TRAIN_FAMILIES), rng.randrange(1 << 30)) for _ in range(a.steps)]
            for arm in a.arms:
                stem = out / (net.replace("/", "-") + f"-s{seed}-{arm}")
                torch.manual_seed(seed)
                model = Executor(0, seed=seed).to(a.device)
                opt = torch.optim.Adam(model.parameters(), lr=a.lr)
                stats, curve = {}, []
                train_seconds = 0.0
                for i in range(a.steps+1):
                    if i % a.eval_every == 0 or i == a.steps:
                        blk = {k: v.detach() for k, v in model().items()}
                        row = {"step": i, "train_seconds": train_seconds, **stats,
                               **evaluate(blk, ctx), **self_edit_evaluate(blk, ctx),
                               "trajectory": trajectory_error(blk, ctx),
                               "exact32": exact32(blk, teacher.blk, teacher.head, teacher.outputs, x32)}
                        curve.append(row)
                        stem.with_suffix(".json").write_text(json.dumps(
                            {"net": net, "seed": seed, "arm": arm, "curve": curve}, indent=2))
                        torch.save({"net": net, "seed": seed, "arm": arm, "step": i,
                                    "block": {k: v.cpu() for k, v in blk.items()},
                                    "optimizer": opt.state_dict(), "stats": dict(stats)},
                                   stem.with_suffix(".pt"))
                        print(json.dumps({"net": net, "seed": seed, "arm": arm, **row}), flush=True)
                    if i == a.steps:
                        break
                    if a.device.startswith("cuda"):
                        torch.cuda.synchronize()
                    start = perf_counter()
                    family, edit_seed = edits[i]
                    loss = factorial_loss(teacher, model(), teacher.batch(batches[i].to(a.device)),
                                          arm, family, edit_seed, run=Fr.run, step=census_loop,
                                          edit=Fr.edit, decision=decision_loss, loops=Fr.LOOPS,
                                          stats=stats)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    if a.device.startswith("cuda"):
                        torch.cuda.synchronize()
                    train_seconds += perf_counter() - start


if __name__ == "__main__":
    main()

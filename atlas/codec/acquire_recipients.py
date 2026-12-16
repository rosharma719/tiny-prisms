"""Does causal reconstruction help acquire new computations?

Population: the factorial recipients (arms b / bc / bt / btc, plus compute-matched b / bt), each a
frozen snapshot used as an INITIALIZATION. Every init is fine-tuned on an algorithm it never saw,
with the same behavior-only objective (arm b: per-loop decisions, no states, no edits), the same
evidence pool, batches, steps and learning rate. Learning curves on the target's eval16 split.

Controls: scratch (random census block, same seeds) and the source teacher's own block
("native", the predecessor the recipients imitate). Source reconstruction quality is copied
from each recipient's factorial curve so acquisition can be analysed conditional on it.

Targets are the other held-out algorithms (teacher seed 0). The census heads of the target
are supplied, in the shared weight-aligned coordinates, exactly as in the factorial.
"""
import argparse
import glob
import json
import random
from pathlib import Path
from time import perf_counter

import torch

HELD = ["bellman_ford", "dfs", "mst_kruskal", "mst_prim"]


def jobs(root, dirs, target_seed):
    """(init_kind, init_path_or_None, source_net, recipient_seed, arm, steps, target_net)."""
    out = []
    for d in dirs:
        steps = json.loads((root / d / "args.json").read_text())["steps"]
        for f in sorted((root / d).glob("*.json")):
            if f.name == "args.json":
                continue
            j = json.loads(f.read_text())
            if j["curve"][-1]["step"] != steps:
                continue  # incomplete
            src = j["net"].split("/")[1]
            arm = j["arm"] + ("" if steps == 1000 else f"@{steps}")
            for tgt in HELD:
                if tgt != src:
                    out.append(("recipient", str(f.with_suffix(".pt")), j["net"], j["seed"], arm,
                                f"census/{tgt}/seed{target_seed}"))
    nets = sorted({o[2] for o in out})
    for net in nets:
        src = net.split("/")[1]
        for tgt in HELD:
            if tgt != src:
                out.append(("native", None, net, 0, "native", f"census/{tgt}/seed{target_seed}"))
    for tgt in sorted({o[5] for o in out}):
        for s in (0, 1, 2):
            out.append(("scratch", None, None, s, "scratch", tgt))
    return out


def main():
    from atlas.codec import frontier as Fr
    from atlas.census.simulator import census_loop
    from atlas.codec.codec import Teacher, decision_loss, evaluate
    from atlas.codec.executor import Executor, load, OUT, exact32
    from atlas.codec.factorial import factorial_loss, self_edit_evaluate
    from atlas.codec.linear import context_from
    import numpy as np

    p = argparse.ArgumentParser()
    p.add_argument("--dirs", nargs="+", required=True, help="factorial-* directories under OUT")
    p.add_argument("--target-seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--curve", nargs="+", type=int, default=[0, 25, 50, 100, 200, 300])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--evidence", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--of", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--tag", required=True)
    p.add_argument("--list", action="store_true", help="print the job count and exit")
    a = p.parse_args()

    all_jobs = jobs(OUT, a.dirs, a.target_seed)
    mine = all_jobs[a.shard::a.of]
    if a.list:
        print(len(all_jobs), "jobs;", len(mine), "in this shard")
        return
    out = OUT / ("acquire-" + a.tag)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"args-{a.shard}.json").write_text(json.dumps(vars(a), indent=2))
    graphs = np.load(OUT / "codec-graphs.npz")
    evals = np.load(OUT / "frontier-graphs.npz")
    index, flats, *_ = load()
    entries = {e["name"]: e for e in index}
    cache = {}

    def target(net):
        if net not in cache:
            e = entries[net]
            cache[net] = (Teacher(e, flats[net], graphs, a.device),
                          context_from(e, flats[net], evals, a.device),
                          {k: torch.from_numpy(evals[f"{e['task']}/eval32/{k}"]).to(a.device)
                           for k in Fr.KEYS})
        return cache[net]

    for kind, path, src, seed, arm, tgt in mine:
        name = f"{tgt.split('/')[1]}--{kind}-{arm}-{(src or 'none').replace('/', '-')}-s{seed}"
        dest = out / (name + ".json")
        if dest.exists():
            continue
        teacher, ctx, x32 = target(tgt)
        model = Executor(0, seed=seed).to(a.device)
        source = {}
        if kind == "recipient":
            blk = torch.load(path, map_location=a.device)["block"]
            source = json.loads(Path(path).with_suffix(".json").read_text())["curve"][-1]
            source = {k: source.get(k) for k in ("exact", "exact32", "trajectory",
                                                 "heldout_families", "self_edit_heldout")}
        elif kind == "native":
            blk = Teacher(entries[src], flats[src], graphs, a.device).blk
        if kind != "scratch":
            with torch.no_grad():
                for k in model.p:
                    model.p[k].copy_(blk[k])
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        g = torch.Generator().manual_seed(seed)
        batches = torch.randint(a.evidence, (a.steps, min(a.batch, a.evidence)), generator=g)
        curve, t0 = [], perf_counter()
        for i in range(a.steps + 1):
            if i in a.curve or i == a.steps:
                b = {k: v.detach() for k, v in model().items()}
                fd = evaluate(b, ctx)
                se = self_edit_evaluate(b, ctx)
                curve.append({"step": i, "seconds": perf_counter() - t0, "exact": fd["exact"],
                              "agree": fd["agree"], "heldout_families": fd["heldout_families"],
                              "self_edit_heldout": se["self_edit_heldout"],
                              "exact32": exact32(b, teacher.blk, teacher.head, teacher.outputs, x32)})
            if i == a.steps:
                break
            loss = factorial_loss(teacher, model(), teacher.batch(batches[i].to(a.device)), "b",
                                  None, None, run=Fr.run, step=census_loop, edit=Fr.edit,
                                  decision=decision_loss, loops=Fr.LOOPS)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        dest.write_text(json.dumps({"kind": kind, "arm": arm, "source": src, "seed": seed,
                                    "target": tgt, "source_metrics": source, "curve": curve}))
        print(json.dumps({"name": name, "final": curve[-1]}), flush=True)


if __name__ == "__main__":
    main()

"""Compare weight, state, transition and intervention similarities on compatible census outputs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.numpy import load_file

from atlas.census.dynamics import DATA, ZOO, Net, cka, decide, flat_states, match, readout
from atlas.census.simulator import census_loop, edit, embed


def decisions(net, state, name, kind):
    return decide(readout(net, state, kind, name), kind)


def perturb(state, at, method):
    rng = np.random.default_rng(6100 + at)
    if method in ("shift", "swap"):
        return edit(state, rng, method)
    selected = torch.as_tensor(rng.integers(state.shape[-1], size=len(state)), device=state.device)
    batches = torch.arange(len(state), device=state.device)
    edited = state.clone()
    if method == "zero-row":
        edited[batches, :, selected, :] = 0
    elif method == "negate-column":
        edited[batches, :, :, selected] *= -1
    else:
        raise ValueError(f"unknown perturbation {method}")
    return edited


def panels(net, block, probes, methods):
    """Intervene on float32 native executions after loops 1 and 2."""
    initial = embed(net.head, probes)
    baseline = [initial]
    for _ in range(8):
        baseline.append(census_loop(block, baseline[-1], probes["m"]))
    records = {}
    deltas = baseline[-1] - baseline[0]
    for name, kind in net.outputs:
        clean = decisions(net, baseline[-1], name, kind)
        changes = []
        for at in (1, 2):
            for method in methods:
                edited = perturb(baseline[at], at, method)
                for _ in range(8 - at):
                    edited = census_loop(block, edited, probes["m"])
                want = decisions(net, edited, name, kind)
                if kind in ("node", "one", "ptr"):
                    signed = torch.nn.functional.one_hot(want, initial.shape[-1]).float()
                    signed -= torch.nn.functional.one_hot(clean, initial.shape[-1]).float()
                else:
                    signed = (want - clean).float()
                changes.append(signed.flatten())
        records[(name, kind)] = (clean, torch.cat(changes))
    flat = flat_states(torch.stack(baseline, 1))
    return records, flat, deltas, baseline


def cosine(a, b):
    return float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def substitute(source, target, mask):
    """Align on natural support traces, then transplant a previously unseen query edit."""
    order = match(target["activations"], source["activations"]).to(mask.device)
    source_state, target_state = source["query_loop1"], target["query_loop1"]
    changed = perturb(source_state, 1, "zero-row") - source_state
    mapped = target_state + changed[:, order]
    desired = perturb(target_state, 1, "zero-row")
    for _ in range(7):
        mapped = census_loop(target["block"], mapped, mask)
        desired = census_loop(target["block"], desired, mask)
    want = decisions(target["net"], desired, "pi", "node").cpu()
    got = decisions(target["net"], mapped, "pi", "node").cpu()
    active = want != target["endpoint"]
    return {"decisions": want.numel(), "correct": int((want == got).sum()),
            "changed": int(active.sum()), "changed_correct": int(((want == got) & active).sum())}


@torch.no_grad()
def run(args):
    torch.set_num_threads(args.threads)
    started = perf_counter()
    raw = np.load(DATA / "probes.npz")
    probes = {}
    for split in ("support", "query"):
        batch = {name: torch.from_numpy(raw[f"{split}/{name}"]).float().to(args.device)
                 for name in ("A", "adj", "pos")}
        width = batch["A"].shape[-1]
        nodes = torch.from_numpy(raw[f"{split}/n"]).to(args.device)
        sources = torch.from_numpy(raw[f"{split}/s"]).long().to(args.device)
        batch["m"] = (torch.arange(width, device=args.device)[None] < nodes[:, None]).float()
        batch["s1"] = torch.nn.functional.one_hot(sources, width).float()
        probes[split] = batch
    entries = json.loads((DATA / "index.json").read_text())
    networks = {}
    for entry in entries:
        net = Net(entry)
        # Output names and semantics must match before comparing decision changes.
        if ("pi", "node") not in net.outputs:
            continue
        path = ZOO / "census" / net.task / f"seed{net.seed}" / "model.safetensors"
        flat = load_file(path)
        block = {k[4:]: torch.from_numpy(np.asarray(v, np.float32)).to(args.device)
                 for k, v in flat.items() if k.startswith("blk/")}
        net.head = {k: v.to(args.device) for k, v in net.head.items()}
        weight = torch.cat([torch.from_numpy(flat[k].copy()).float().flatten()
                            for k in sorted(flat) if k.startswith("blk/")])
        support, states, delta, _ = panels(net, block, probes["support"], ("shift", "swap"))
        query, _, _, trace = panels(net, block, probes["query"], ("zero-row", "negate-column"))
        output = ("pi", "node")
        parity = float((query[output][0].cpu() == net.decisions["pi"]).float().mean())
        networks[net.name] = {
            "task": net.task, "weight": weight, "activations": states.cpu(),
            "dynamics": delta.movedim(1, -1).flatten(0, 2).cpu(),
            "support": support[output][1].cpu(), "query": query[output][1].cpu(),
            "endpoint": query[output][0].cpu(), "parity": parity,
            "net": net, "block": block, "query_loop1": trace[1],
        }
    rows, controls = [], {}
    names = list(networks)
    if args.substitution:
        for name, record in networks.items():
            if record["parity"] >= 0.99:
                controls[name] = substitute(record, record, probes["query"]["m"])

    def save():
        report = {"teachers": {k: v["parity"] for k, v in networks.items()}, "pairs": rows,
                  "within_teacher_substitution": controls, "seconds": perf_counter() - started}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.out.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.out)

    for i, name in enumerate(names):
        for other in names[i + 1:]:
            a, b = networks[name], networks[other]
            if min(a["parity"], b["parity"]) < 0.99:
                continue
            active = (a["query"] != 0) | (b["query"] != 0)
            row = {
                "teachers": [name, other],
                "same_task": a["task"] == b["task"],
                "weight": cosine(a["weight"], b["weight"]),
                "activation": cka(a["activations"], b["activations"]),
                "dynamics": cka(a["dynamics"], b["dynamics"]),
                "causal": cosine(a["support"], b["support"]),
                "heldout_active": int(active.sum()),
                "heldout_causal": cosine(a["query"][active], b["query"][active]) if active.any() else None,
                "heldout_endpoint": float((a["endpoint"] == b["endpoint"]).float().mean()),
            }
            if args.substitution:
                mask = probes["query"]["m"]
                row["a_to_b"] = substitute(a, b, mask)
                row["b_to_a"] = substitute(b, a, mask)
            rows.append(row)
        if args.substitution:
            save()
    save()
    print(f"Audited {len(networks)} teachers and {len(rows)} parity-qualified pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--substitution", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

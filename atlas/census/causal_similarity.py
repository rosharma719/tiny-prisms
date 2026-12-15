"""Compare weight, state, transition and intervention similarities on compatible census outputs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.numpy import load_file

from atlas.census.dynamics import DATA, ZOO, Net, cka, decide, flat_states, readout
from atlas.census.simulator import census_loop, edit, embed


def decisions(net, state, name, kind):
    return decide(readout(net, state, kind, name), kind)


def panels(net, block, probes):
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
            for method in ("shift", "swap"):
                edited = edit(baseline[at], np.random.default_rng(6100 + at), method)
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
    return records, flat, deltas


def cosine(a, b):
    return float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))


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
        support, states, delta = panels(net, block, probes["support"])
        query, _, _ = panels(net, block, probes["query"])
        output = ("pi", "node")
        parity = float((query[output][0].cpu() == net.decisions["pi"]).float().mean())
        networks[net.name] = {
            "task": net.task, "weight": weight, "activations": states.cpu(),
            "dynamics": delta.movedim(1, -1).flatten(0, 2).cpu(),
            "support": support[output][1].cpu(), "query": query[output][1].cpu(),
            "endpoint": query[output][0].cpu(), "parity": parity,
        }
    rows = []
    names = list(networks)
    for i, name in enumerate(names):
        for other in names[i + 1:]:
            a, b = networks[name], networks[other]
            if min(a["parity"], b["parity"]) < 0.99:
                continue
            active = (a["query"] != 0) | (b["query"] != 0)
            rows.append({
                "teachers": [name, other],
                "same_task": a["task"] == b["task"],
                "weight": cosine(a["weight"], b["weight"]),
                "activation": cka(a["activations"], b["activations"]),
                "dynamics": cka(a["dynamics"], b["dynamics"]),
                "causal": cosine(a["support"], b["support"]),
                "heldout_active": int(active.sum()),
                "heldout_causal": cosine(a["query"][active], b["query"][active]) if active.any() else None,
                "heldout_endpoint": float((a["endpoint"] == b["endpoint"]).float().mean()),
            })
    report = {"teachers": {k: v["parity"] for k, v in networks.items()}, "pairs": rows,
              "seconds": perf_counter() - started}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Audited {len(networks)} teachers and {len(rows)} parity-qualified pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

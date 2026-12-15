"""A gated, matched warm-start acquisition pilot on a withheld pointer algorithm."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.numpy import load_file
from torch.nn import functional as F

from atlas.census.dynamics import flat_states, match
from atlas.census.simulator import (
    DATA, KEYS, ZOO, Graphs, build, embed, intervention_loss, load_teacher, objective, pointer_logits,
    run, teacher_run, variances,
)


class Evidence(Graphs):
    def __init__(self, path, device):
        self.device = torch.device(device)
        with np.load(path) as raw:
            self.x = {s: {k: torch.from_numpy(raw[f"{s}/{k}"]) for k in KEYS}
                      for s in ("support", "query", "size64")}
            self.gold = {s: torch.from_numpy(raw[f"{s}/gold"]).long() for s in self.x}
        path = ZOO / "census/bellman_ford/seed0/model.safetensors"
        native = {k: torch.from_numpy(np.asarray(v, np.float32)).to(device) for k, v in load_file(path).items()}
        self.head = {k: v for k, v in native.items() if not k.startswith("blk/")}
        self.blk = {k[4:]: v for k, v in native.items() if k.startswith("blk/")}


class PermutedRecipient(torch.nn.Module):
    """Run the warmed dynamics in the source channel order."""

    def __init__(self, model, permutation):
        super().__init__()
        self.model = model
        self.register_buffer("permutation", permutation)
        self.register_buffer("inverse", torch.argsort(permutation))

    def start(self, state, mask):
        return self.model.start(state[:, self.permutation], mask)

    def step(self, state, mask, memory):
        output, memory = self.model.step(state[:, self.permutation], mask, memory)
        return output[:, self.inverse], memory


@torch.no_grad()
def support_alignment(source, target, count):
    x = target.batch("support", torch.arange(count))
    original, _ = teacher_run(source.head, source.blk, x)
    goal, _ = teacher_run(target.head, target.blk, x)
    return match(flat_states(original.cpu()), flat_states(goal.cpu())).to(target.device)


def pointer_loss(head, state, mask, targets):
    logits = pointer_logits(head, state, mask)
    return F.cross_entropy(logits[mask > 0], targets[mask > 0])


@torch.no_grad()
def evaluate(model, data, split, limit=None):
    node_right = teacher_right = exact = nodes = 0
    batch = 4 if split == "query" else 1
    count = min(limit, len(data.gold[split])) if limit else len(data.gold[split])
    for start in range(0, count, batch):
        true = data.gold[split][start:min(start + batch, count)].to(data.device)
        idx = torch.arange(start, start + len(true))
        x = data.batch(split, idx)
        live = x["m"] > 0
        states, reference = teacher_run(data.head, data.blk, x)
        prediction, _ = run(model, states[:, 0], x["m"])
        answer = pointer_logits(data.head, prediction[:, -1], x["m"]).argmax(-1)
        node_right += int(((answer == true) & live).sum())
        teacher_right += int(((answer == reference[:, -1]) & live).sum())
        exact += int(((answer == true) | ~live).all(1).sum())
        nodes += int(live.sum())
    return {"gold_nodes": node_right, "teacher_nodes": teacher_right, "nodes": nodes,
            "exact_graphs": exact, "graphs": count}


def acquire(args):
    torch.set_num_threads(args.threads)
    data = Evidence(args.data, args.device)
    source = Graphs(*load_teacher(), args.device)
    report = {"candidate": args.candidate, "checkpoint": str(args.checkpoint), "steps": args.steps,
              "target": "bellman_ford/seed0", "runs": {}}
    for seed in args.seeds:
        for budget in args.budgets:
            alignment_started = perf_counter()
            alignment_count = min(16, budget)
            permutation = support_alignment(source, data, alignment_count)
            alignment_seconds = perf_counter() - alignment_started
            inverse = torch.argsort(permutation)
            for arm in ("gold", "endpoint", "trace", "warm-trace", "warm-causal", "warm-aligned"):
                model = build(args.candidate, seed).to(args.device)
                if arm.startswith("warm"):
                    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
                    before = evaluate(model, source, "test", limit=32)
                if arm == "warm-aligned":
                    model = PermutedRecipient(model, permutation)
                rng = np.random.default_rng(seed)
                edit_rng = np.random.default_rng(seed + 701300)
                opt = torch.optim.AdamW(model.parameters(), lr=0.001)
                used = batches = 0
                started = perf_counter()
                for step in range(args.steps):
                    idx = torch.from_numpy(rng.choice(budget, min(budget, 8), replace=False))
                    x = data.batch("support", idx)
                    if arm == "gold":
                        rollout, _ = run(model, embed(data.head, x), x["m"])
                        loss = pointer_loss(data.head, rollout[:, -1], x["m"], data.gold["support"][idx].to(args.device))
                    else:
                        states, decisions = teacher_run(data.head, data.blk, x)
                        if arm == "endpoint":
                            rollout, _ = run(model, states[:, 0], x["m"])
                            loss = pointer_loss(data.head, rollout[:, -1], x["m"], decisions[:, -1])
                        else:
                            loss = objective(model, data.head, states, decisions, x["m"], variances(states))
                    if arm == "warm-causal":
                        loss += 0.5 * intervention_loss(model, data, x, states, 1 + step % 2, edit_rng)
                        used += len(idx)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    batches += len(idx)
                outcome = {"training_seconds": perf_counter() - started, "example_draws": batches,
                           "natural_teacher_calls": 0 if arm == "gold" else batches, "edited_teacher_calls": used,
                           "query": evaluate(model, data, "query"), "size64": evaluate(model, data, "size64")}
                if arm.startswith("warm"):
                    outcome["source_retention_before"] = before
                    # The frozen adapter is in target coordinates. Restore the original source interface.
                    outcome["source_retention_after"] = evaluate(
                        model.model if arm == "warm-aligned" else model, source, "test", limit=32
                    )
                if arm == "warm-aligned":
                    outcome["alignment_seconds"] = alignment_seconds
                    outcome["alignment_source_and_target_graph_calls"] = 2 * alignment_count
                    outcome["target_to_source_channels"] = inverse.tolist()
                report["runs"][f"{seed}/{budget}/{arm}"] = outcome
                args.out.parent.mkdir(parents=True, exist_ok=True)
                temp = args.out.with_suffix(".tmp")
                temp.write_text(json.dumps(report, indent=2) + "\n")
                temp.replace(args.out)
                print(seed, budget, arm, outcome["query"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA / "bellman-ford-transfer.npz")
    parser.add_argument("--out", type=Path, default=DATA / "transfer-acquisition.json")
    parser.add_argument("--candidate", default="triangle")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--budgets", type=int, nargs="+", default=[8, 32, 128, 512])
    args = parser.parse_args()
    acquire(args)


if __name__ == "__main__":
    main()

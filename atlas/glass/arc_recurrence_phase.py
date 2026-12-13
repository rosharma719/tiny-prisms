"""Measure native complete-grid accuracy under phase-specific recurrence budgets."""

import argparse
import json
from collections import defaultdict
from time import perf_counter

import torch
from torch import nn

from atlas.iteration3.donors import (
    load_mdlarc,
    load_mdlarc_checkpoint,
    mdlarc_dataset,
    sync,
)

from .arc_graft_data import gold, laptop_panel, load, save_ledger
from .arc_native_head import NativeCursor
from .benchmark import OUT

ARMS = {
    "1/1": (1, 1, None),
    "2/2": (2, 2, None),
    "4/4": (4, 4, None),
    "6/6": (6, 6, None),
    "6/1": (6, 1, 0),
    "1/6": (1, 6, 0),
    "6/6-then-1": (6, 1, 6),
}


def attempts_for(model, cases):
    from evaluate import _build_inference_attempts

    dataset = mdlarc_dataset(model, {c.id: c.task for c in cases})
    dataset.augmentation_sampling_mode = "context_palette"
    return _build_inference_attempts(dataset, "test", None, None, 1, False)


def cache_route(source, target):
    """Align logical invocations by physical weights and occurrence number."""
    indices = defaultdict(list)
    for i, physical in enumerate(source):
        indices[physical].append(i)
    seen = defaultdict(int)
    route = []
    for physical in target:
        copies = indices[physical]
        route.append(copies[min(seen[physical], len(copies) - 1)])
        seen[physical] += 1
    return route


def change_depth(cursor, model):
    route = cache_route(cursor.model.layer_schedule, model.layer_schedule)
    old = cursor.prefill.past_key_values
    seen = set()
    new = []
    for i in route:
        new.append(tuple(x.clone() for x in old[i]) if i in seen else old[i])
        seen.add(i)
    cursor.prefill.past_key_values = new
    cursor.model = model


class NativeCost:
    """Analytical matrix FLOPs, excluding embeddings, norms and elementwise work."""

    def __init__(self, model):
        self.layers = len(model.layer_schedule)
        linear = [
            sum(m.weight.numel() for m in block.modules() if isinstance(m, nn.Linear))
            for block in model.blocks
        ]
        self.dense = 2 * sum(linear[layer] for layer in model.layer_schedule)
        self.attention = 4 * self.layers * model.config.d_model
        self.head = 2 * model.lm_head.weight.numel()

    def prefill(self, length):
        return length * self.dense + length * length * self.attention + self.head

    def step(self, length):
        return self.dense + length * self.attention + self.head


@torch.inference_mode()
def replay(models, cases, device, cap, depths):
    from common import tokens_to_grid

    pre, post, switch_after = depths
    attempts = attempts_for(models[pre], cases)
    ids = {c.id: c for c in cases}
    ctx = [len(a.prompt) for a in attempts]
    costs = {depth: NativeCost(model) for depth, model in models.items()}
    per_row = [costs[pre].prefill(n) for n in ctx]
    colors = [0] * len(attempts)
    rows = [[] for _ in attempts]
    depth = pre
    started = perf_counter()
    cursor = NativeCursor(models[pre], attempts, device, cap, capture=False)
    for t in range(cursor.remaining):
        tokens = torch.where(cursor.finished, cursor.stop, cursor.logits.argmax(-1))
        for j, token in enumerate(tokens.tolist()):
            if not rows[j] or rows[j][-1] != cursor.stop:
                rows[j].append(token)
                colors[j] += int(0 <= token < 10)
        active = [row[-1] != cursor.stop for row in rows]
        if not any(active) or t + 1 == cursor.remaining:
            break
        if (
            switch_after is not None
            and depth != post
            and all(
                count >= switch_after or not on
                for count, on in zip(colors, active, strict=True)
            )
        ):
            change_depth(cursor, models[post])
            depth = post
        for j, on in enumerate(active):
            if on:
                per_row[j] += costs[depth].step(ctx[j] + t + 1)
        cursor.advance(tokens)
    sync(device)
    return {
        "seconds": perf_counter() - started,
        "rows": [
            {
                "id": c.id,
                "panel": c.panel,
                "grid": tokens_to_grid(row[:-1]) if row[-1] == cursor.stop else None,
                "complete": row[-1] == cursor.stop,
                "tokens": len(row),
                "estimated_flops": cost,
                "exact": row[-1] == cursor.stop and tokens_to_grid(row[:-1]) == gold(c),
            }
            for a, row, cost in zip(attempts, rows, per_row, strict=True)
            for c in [ids[a.task_id.split("/")[-1]]]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--cap", type=int, default=160)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=tuple(ARMS))
    args = parser.parse_args()
    if args.cap < 1:
        parser.error("Use a positive token cap")
    device = torch.device(args.device)
    torch.set_num_threads(3)
    fit, test = load()
    _, cases = laptop_panel(fit, test)
    checkpoint = load_mdlarc_checkpoint()
    path = OUT / "arc-recurrence-phase.json"
    report = {
        "cap": args.cap,
        "arms": {},
        "case_ids": [c.id for c in cases],
        "first_color_threshold": 6,
    }
    if path.exists():
        old = json.loads(path.read_text())
        if old["cap"] != args.cap or old["case_ids"] != report["case_ids"]:
            raise ValueError("Existing recurrence ledger uses different cases or cap")
        report = old
    for name in args.arms:
        if name in report["arms"]:
            continue
        pre, post, _ = ARMS[name]
        models = {
            d: load_mdlarc(checkpoint, d, device).requires_grad_(False)
            for d in {pre, post}
        }
        report["arms"][name] = replay(models, cases, device, args.cap, ARMS[name])
        save_ledger(path, report)
        print(name, sum(r["exact"] for r in report["arms"][name]["rows"]), flush=True)


if __name__ == "__main__":
    main()

"""A small neural RE-ARC teacher and held-out contextual induction pilot."""

import argparse
from dataclasses import dataclass, fields
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .clrs_recipient import measured

COLORS = 10
WIDTH = 32


def coordinates(height, width):
    row = torch.linspace(-1, 1, height) if height > 1 else torch.zeros(1)
    column = torch.linspace(-1, 1, width) if width > 1 else torch.zeros(1)
    y, x = torch.meshgrid(row, column, indexing="ij")
    return torch.stack((y, x, y.square(), x.square()), dim=-1).flatten(0, 1)


@dataclass(frozen=True)
class Grids:
    xy: torch.Tensor
    colors: torch.Tensor
    mask: torch.Tensor
    target_xy: torch.Tensor
    target: torch.Tensor
    target_mask: torch.Tensor

    def select(self, selection):
        return Grids(*(getattr(self, field.name)[selection] for field in fields(self)))


def set_batch(records, size, target_size):
    tally = len(records)
    xy, target_xy = torch.zeros(tally, size, 4), torch.zeros(tally, target_size, 4)
    colors, target = torch.zeros(tally, size, dtype=torch.long), torch.zeros(tally, target_size, dtype=torch.long)
    mask = torch.zeros_like(colors, dtype=torch.bool)
    target_mask = torch.zeros_like(target, dtype=torch.bool)
    for i, (source, output) in enumerate(records):
        a, b = torch.tensor(source), torch.tensor(output)
        xy[i, :a.numel()] = coordinates(*a.shape)
        colors[i, :a.numel()] = a.flatten()
        mask[i, :a.numel()] = True
        target_xy[i, :b.numel()] = coordinates(*b.shape)
        target[i, :b.numel()] = b.flatten()
        target_mask[i, :b.numel()] = True
    return Grids(xy, colors, mask, target_xy, target, target_mask)


def data(path, train_count):
    records, groups = {}, {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        records.setdefault(row["method"], []).append((row["inputs"]["grid"], row["outputs"]["grid"]))
        groups[row["method"]] = row["split"]
    size = max(len(a) * len(a[0]) for values in records.values() for a, _ in values)
    target = max(len(b) * len(b[0]) for values in records.values() for _, b in values)
    if min(map(len, records.values())) <= train_count:
        raise ValueError("each task needs both a training panel and held-out queries")
    return {task: (groups[task], set_batch(cases[:train_count], size, target),
                   set_batch(cases[train_count:], size, target))
            for task, cases in records.items()}


class GridTeacher(nn.Module):
    """Learn a grid-to-grid attention map. The caller supplies the target shape."""

    def __init__(self):
        super().__init__()
        self.support_cell = nn.Sequential(nn.Linear(4 + COLORS, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.support_code = nn.Linear(2 * WIDTH, WIDTH)
        self.keys = nn.Sequential(nn.Linear(4 + COLORS, WIDTH), nn.GELU(), nn.Linear(WIDTH, 2 * WIDTH))
        self.query = nn.Sequential(nn.Linear(4 + WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 2 * WIDTH))
        self.output = nn.Sequential(nn.Linear(2 * COLORS + 4 + WIDTH, WIDTH), nn.GELU(),
                                    nn.Linear(WIDTH, COLORS))

    def context(self, support):
        pooled = []
        for positions, values, mask in (
            (support.xy, support.colors, support.mask),
            (support.target_xy, support.target, support.target_mask)
        ):
            tokens = self.support_cell(torch.cat((positions, F.one_hot(values, COLORS).float()), dim=-1))
            pooled.append((tokens * mask[..., None]).sum(1) / mask.sum(1, keepdim=True))
        return self.support_code(torch.cat(pooled, dim=-1)).mean(0)

    def forward(self, batch, support=None):
        colors = F.one_hot(batch.colors, COLORS).float()
        ctx = batch.xy.new_zeros(WIDTH) if support is None else self.context(support)
        augmented = torch.cat((batch.target_xy, ctx.expand(*batch.target_xy.shape[:2], -1)), dim=-1)
        query = self.query(augmented).unflatten(-1, (2, WIDTH)).transpose(1, 2)
        keys = self.keys(torch.cat((batch.xy, colors), dim=-1)).unflatten(-1, (2, WIDTH)).transpose(1, 2)
        logits = (query @ keys.transpose(-1, -2) / WIDTH ** 0.5).masked_fill(
            ~batch.mask[:, None, None, :], -torch.inf
        )
        gathered = (logits.softmax(-1) @ colors[:, None]).transpose(1, 2).flatten(-2)
        return self.output(torch.cat((gathered, augmented), dim=-1)) + 2 * gathered[..., :COLORS]


def fit(tasks, args, seed, contextual):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = GridTeacher()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for step in range(args.steps):
        training = tasks[step % len(tasks)]
        selected = torch.randperm(len(training.xy), generator=rng)[:args.batch + args.shots * contextual]
        support = training.select(selected[args.batch:]) if contextual else None
        samples = training.select(selected[:args.batch])
        prediction = model(samples, support)
        optimizer.zero_grad()
        F.cross_entropy(prediction[samples.target_mask], samples.target[samples.target_mask]).backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def scores(model, queries, support=None):
    exact, cells = 0, 0
    for selection in torch.arange(len(queries.xy)).split(8):
        batch = queries.select(selection)
        prediction = model(batch, support).argmax(-1)
        matches = prediction == batch.target
        exact += int((matches | ~batch.target_mask).all(-1).sum())
        cells += int(matches[batch.target_mask].sum())
    return {"exact": {"correct": exact, "total": len(queries.xy)},
            "cell": {"correct": cells, "total": int(queries.target_mask.sum())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("runs/process/corpus/re-arc-neural.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("runs/process/rearc-neural.json"))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--train-count", type=int, default=64)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--shots", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[44, 45, 46])
    args = parser.parse_args()
    if min(args.train_count, args.steps, args.batch, args.shots) < 1 or args.batch + args.shots > args.train_count:
        parser.error("invalid budgets; keep episodic support and query cases disjoint")
    torch.set_num_threads(1)
    groups = data(args.corpus, args.train_count)
    familiar = [train for split, train, _ in groups.values() if split == "train"]
    results = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        print(f"RE-ARC seed {seed}: independently fit teachers and a contextual learner", flush=True)
        model, context_cost = measured(fit, familiar, args, seed, True)
        tasks = {}
        for name, (split, training, queries) in groups.items():
            teacher, cost = measured(fit, [training], args, seed, False)
            tasks[name] = {"group": split, "teacher_cost": cost,
                           "independent": scores(teacher, queries),
                           "context": scores(model, queries, training.select(slice(0, args.shots)))}
        results.append({"seed": seed, "shared_cost": context_cost, "tasks": tasks})
        args.out.write_text(json.dumps({"steps": args.steps, "train_count": args.train_count,
                                        "shots": args.shots, "runs": results}, indent=2) + "\n")
    print(args.out, flush=True)


if __name__ == "__main__":
    main()

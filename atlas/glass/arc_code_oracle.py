"""Oracle operation codes: can frozen mdlARC execute a task from directly optimized vectors?

The encoder in arc_operation_code.py never fitted its own training tasks, so the interface itself was not
qualified. Here there is no encoder. For each held-out item, a code of K vectors is optimized directly on
that item's demonstration pairs: the recipient is frozen mdlARC given a stub demonstration whose input cells
carry the code, followed by each demonstration input, and is trained to produce that demonstration's output.
The code is then tested on the item's held-out query, which it never saw.

Three injection points: the token embedding (as in the encoder assay), the prelude output (once, before the
loop), and the loop output at every iteration (the code is re-asserted each loop, a simple persistent memory).
Each code starts from the stub's own activations at those positions, so step 0 equals the no-code stub.
Capacity K sweeps the stub's shape (1 x 8, 4 x 8, 8 x 16 cells).

Reported per configuration: fit (teacher-forced exact on the demonstrations the code was optimized on),
held-out teacher-forced exact and loss, held-out free-generation exact (greedy decoding), and a wrong-task
control (another item's code on this item's query).

    ARC_PYTHON=runs/emergence/theta-env/bin/python
    PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4 \\
      $ARC_PYTHON -m atlas.glass.arc_code_oracle --points embed prelude loop --shapes 1x8 4x8 8x16
"""

import argparse
import json
import random
from time import perf_counter

import torch
from torch.nn import functional as F

from atlas.iteration3.donors import load_mdlarc, load_mdlarc_checkpoint, sync

from .arc_operation_code import OUT, batch, items, output_scores, release, split

SEED = 611
END_PAIR = 13


def stub(shape):
    rows, cols = shape
    return {"input": [[0] * cols for _ in range(rows)], "output": [[0]]}


def cells(shape):
    """Token positions of the stub's input cells: after <start>, rows of `cols` cells each end with <next_line>."""
    rows, cols = shape
    return [1 + r * (cols + 1) + c for r in range(rows) for c in range(cols)]


class Writer:
    """Overwrite the stub's cell positions with a code at one point of the forward pass."""

    def __init__(self, model, point, positions):
        self.model, self.point, self.positions = model, point, torch.tensor(positions)
        self.code = None
        self.captured = None
        module = {
            "embed": model.token_embedding,
            "prelude": model.blocks[model.config.loop_start_layer - 1],
            "loop": model.blocks[model.config.loop_end_layer - 1],
        }[point]
        self.handle = module.register_forward_hook(self.hook)

    def hook(self, _module, _args, value):
        if self.code is None:
            if self.captured is None:
                self.captured = value[:, self.positions].detach().clone()
            return value
        value = value.clone()
        value[:, self.positions] = self.code.to(value.dtype).expand(value.size(0), -1, -1)
        return value

    def close(self):
        self.handle.remove()


def scores(model, writer, code, shape, pairs, device):
    args, seps, lengths = batch([([stub(shape)], p) for p in pairs], device)
    writer.code = code
    out = model(**args)
    writer.code = None
    return output_scores(out["logits"], args["input_ids"], seps, lengths)


@torch.no_grad()
def greedy(model, writer, code, shape, pair, device, cap, demos=None):
    """Free generation of the query's output; exact if it reproduces the gold grid and stops."""
    args, seps, lengths = batch([([stub(shape)] if demos is None else demos, pair)], device)
    sep, n = seps[0], int(lengths[0])
    gold = args["input_ids"][0, sep + 1 : n].tolist()
    from common import compute_positions_3d

    ids = args["input_ids"][:, : sep + 1]
    made = []
    writer.code = code
    for _ in range(min(cap, len(gold) + 8)):
        mask = torch.ones_like(ids, dtype=torch.bool)
        step = dict(args, input_ids=ids, attention_mask=mask, positions_3d=compute_positions_3d(ids, mask).to(device))
        token = int(model(**step)["logits"][0, -1].argmax())
        made.append(token)
        if token == END_PAIR:
            break
        ids = torch.cat([ids, torch.tensor([[token]], device=device)], 1)
    writer.code = None
    return made == gold


def fit(model, writer, shape, demos, device, steps, lr):
    with torch.no_grad():
        writer.code = None
        writer.captured = None
        scores(model, writer, None, shape, demos[:1], device)
    code = writer.captured[:1].float().clone().requires_grad_(True)
    opt = torch.optim.Adam([code], lr=lr * code.detach().norm(dim=-1).mean().item())
    for step in range(steps):
        # One demonstration per backward pass, gradients accumulated: memory does not grow with the
        # number or size of the demonstrations. The step is on the mean loss per output token.
        opt.zero_grad()
        total, tokens, exact = 0.0, 0, True
        for pair in demos:
            (loss, count, ok), = scores(model, writer, code, shape, [pair], device)
            loss.backward()
            total, tokens, exact = total + loss.item(), tokens + count, exact and ok
        if exact and total / tokens < 0.01:
            break  # every demonstration exact with confident outputs
        code.grad /= tokens
        opt.step()
    return code.detach(), step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--points", nargs="+", default=["embed", "prelude", "loop"])
    parser.add_argument("--shapes", nargs="+", default=["1x8", "4x8", "8x16"])
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--lr", type=float, default=0.05, help="Adam step as a fraction of the code's norm")
    parser.add_argument("--per-task", type=int, default=1, help="held-out items per task")
    parser.add_argument("--tasks", type=int, default=0, help="use only the first N held-out tasks")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    model = load_mdlarc(load_mdlarc_checkpoint(), 6, device).requires_grad_(False)
    _, held = split(items())
    seen, rows = {}, []
    for r in held:
        if seen.get(r[0], 0) < args.per_task:
            rows.append(r)
            seen[r[0]] = seen.get(r[0], 0) + 1
    if args.tasks:
        keep = sorted({r[0] for r in rows})[: args.tasks]
        rows = [r for r in rows if r[0] in keep]
    if args.limit:
        rows = rows[: args.limit]
    stem = "arc-code-oracle-smoke" if args.limit else f"arc-code-oracle-{len(rows)}"
    path = OUT / f"{stem}.json"
    report = json.loads(path.read_text()) if path.exists() else {"configs": {}}
    report.update(items=len(rows), tasks=len({r[0] for r in rows}), steps=args.steps, lr=args.lr)
    order = random.Random(SEED).sample(range(len(rows)), len(rows))
    wrong = {order[i]: order[(i + 1) % len(rows)] for i in range(len(rows))}
    for point in args.points:
        for text in args.shapes:
            name = f"{point}-{text}"
            if name in report["configs"]:
                continue
            shape = tuple(int(v) for v in text.split("x"))
            writer = Writer(model, point, cells(shape))
            started = perf_counter()
            codes, tally = [], {"fit_exact": 0, "fit_pairs": 0, "held_exact": 0, "held_loss": 0.0, "held_tokens": 0,
                                "free_exact": 0, "wrong_exact": 0, "wrong_loss": 0.0, "wrong_tokens": 0, "steps": 0}
            for task, demos, query in rows:
                code, used = fit(model, writer, shape, demos, device, args.steps, args.lr)
                tally["steps"] += used
                codes.append(code)
                with torch.no_grad():
                    for pair in demos:
                        (_, _, exact), = scores(model, writer, code, shape, [pair], device)
                        tally["fit_exact"] += exact
                        tally["fit_pairs"] += 1
                    (loss, count, exact), = scores(model, writer, code, shape, [query], device)
                    tally["held_exact"] += exact
                    tally["held_loss"] += float(loss)
                    tally["held_tokens"] += count
                tally["free_exact"] += greedy(model, writer, code, shape, query, device, 400)
                release(device)
            with torch.no_grad():
                for i, (_, _, query) in enumerate(rows):
                    (loss, count, exact), = scores(model, writer, codes[wrong[i]], shape, [query], device)
                    tally["wrong_exact"] += exact
                    tally["wrong_loss"] += float(loss)
                    tally["wrong_tokens"] += count
            writer.close()
            sync(device)
            result = {
                "fit_exact": tally["fit_exact"], "fit_pairs": tally["fit_pairs"],
                "held_exact": tally["held_exact"], "held_nll": tally["held_loss"] / tally["held_tokens"],
                "free_exact": tally["free_exact"],
                "wrong_exact": tally["wrong_exact"], "wrong_nll": tally["wrong_loss"] / tally["wrong_tokens"],
                "mean_steps": tally["steps"] / len(rows), "seconds": perf_counter() - started,
            }
            report["configs"][name] = result
            path.write_text(json.dumps(report, indent=1))
            print(name, json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

"""Does mdlARC hold a transformation that survives a change of query input?

The donor reads a task's demonstrations with one pair held out, so it never sees the
recipient's query. A learned encoder compresses the donor's states at one recurrent exit
into K vectors: the operation code. The recipient is the same frozen mdlARC given no
demonstrations, only the held-out query, with the code written into a one-pair stub
context. The encoder trains on one set of ARC-AGI-2 training tasks and is tested on
tasks it never saw.

Controls on the held-out tasks: the full demonstrations (the native reference), the
stub with no code, and a code computed from a different task's demonstrations.
Teacher-forced exact means every output token of the held-out pair is the argmax given
the gold prefix.
"""

import argparse
import json
import random
import zlib
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from atlas.iteration3.donors import load_mdlarc, load_mdlarc_checkpoint, sync

from .benchmark import OUT

SEED = 520113
K = 8
EXITS = (0, 1, 2, 4, 6)  # exit 0 is the prelude output: the demos in context, before recurrence
TASKS = Path("runs/iteration3/upstream/arc-agi-2/data/training")
MAX_AREA = 100
STUB = {"input": [[0] * K], "output": [[0]]}


def area(grid):
    return len(grid) * len(grid[0])


def items():
    """(task id, demonstrations, held-out pair) for small multi-pair training tasks."""
    out = []
    for path in sorted(TASKS.glob("*.json")):
        task = json.loads(path.read_text())
        pairs = task["train"] + [p for p in task["test"] if "output" in p]
        if len(pairs) < 3 or any(
            area(p["input"]) > MAX_AREA or area(p["output"]) > MAX_AREA for p in pairs
        ):
            continue
        for k in range(min(3, len(pairs))):
            out.append((path.stem, pairs[:k] + pairs[k + 1 :], pairs[k]))
    return out


def screened_items():
    """The screened ARC-TGI families from phase 05, generated outside mdlARC's training archive."""
    from .arc_graft_data import load

    _, test = load()
    out = []
    for case in test:
        if case.panel != "arc-tgi-screened":
            continue
        pairs = case.task["train"] + [p for p in case.task["test"] if "output" in p]
        if len(pairs) < 3 or any(
            area(p["input"]) > MAX_AREA or area(p["output"]) > MAX_AREA for p in pairs
        ):
            continue
        for k in range(min(3, len(pairs))):
            out.append((case.family, pairs[:k] + pairs[k + 1 :], pairs[k]))
    return out


def split(rows):
    held = lambda t: zlib.crc32(t.encode()) % 5 == 0  # noqa: E731
    return [r for r in rows if not held(r[0])], [r for r in rows if held(r[0])]


def batch(contexts, device):
    """Pack (demonstrations, query) contexts for the padded native forward."""
    from common import compute_positions_3d, encode_context

    seqs, seps = [], []
    for demos, query in contexts:
        tokens, sep = encode_context(demos, query)
        seqs.append(tokens)
        seps.append(sep)
    ids = pad_sequence(seqs, batch_first=True)
    if device.type == "mps":
        # Reuse compiled Metal shapes across variable-length prompts.
        ids = F.pad(ids, (0, -ids.size(1) % 64))
    lengths = torch.tensor([len(s) for s in seqs])
    mask = torch.arange(ids.size(1))[None] < lengths[:, None]
    return dict(
        input_ids=ids.to(device),
        example_ids=torch.zeros(len(seqs), device=device, dtype=torch.int32),
        attention_mask=mask.to(device),
        sep_indices=torch.tensor(seps, dtype=torch.int32, device=device),
        positions_3d=compute_positions_3d(ids, mask).to(device),
        compute_mtp_loss=False,
        compute_next_latent_loss=False,
    ), seps, lengths


class Exits:
    """Record the prelude output (exit 0) and the state after the last looped block at each exit."""

    def __init__(self, model):
        self.model = model
        assert model.config.loop_start_layer > 0, "exit 0 needs a prelude"
        self.block = model.blocks[model.config.loop_end_layer - 1]
        self.loops = model.config.loop_iterations
        self.states = []

    def __enter__(self):
        self.states = []
        self.handles = [
            self.model.blocks[self.model.config.loop_start_layer - 1].register_forward_hook(self.keep),
            self.block.register_forward_hook(self.keep),
        ]
        return self

    def keep(self, _module, _args, value):
        if len(self.states) < self.loops + 1:
            self.states.append(value.detach())

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()


class Inject:
    """Overwrite the stub's K input-cell embeddings (positions 1..K) with a code."""

    def __init__(self, model):
        self.model = model
        self.code = None

    def __enter__(self):
        def hook(_module, _args, value):
            if self.code is None:
                return value
            value = value.clone()
            value[:, 1 : 1 + K] = self.code.to(value.dtype)
            return value

        self.handle = self.model.token_embedding.register_forward_hook(hook)
        return self

    def __exit__(self, *_):
        self.handle.remove()


class Encoder(nn.Module):
    """K learned queries attend over the donor's states at one exit."""

    def __init__(self, width, scale):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.queries = nn.Parameter(torch.randn(K, width) * width**-0.5)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width)
        self.scale = nn.Parameter(torch.tensor(float(scale)))

    def forward(self, states, mask):
        h = self.norm(states.float())
        scores = torch.einsum("kd,bsd->bks", self.queries, self.key(h)) * h.size(-1) ** -0.5
        scores = scores.masked_fill(~mask[:, None], float("-inf"))
        pooled = torch.einsum("bks,bsd->bkd", scores.softmax(-1), self.value(h))
        code = self.out(pooled)
        return F.normalize(code, dim=-1) * self.scale


def output_scores(logits, ids, seps, lengths):
    """Per-row teacher-forced loss sum, token count and exactness on the query output."""
    rows = []
    for j, (sep, n) in enumerate(zip(seps, lengths.tolist(), strict=True)):
        pred = logits[j, sep : n - 1].float()
        gold = ids[j, sep + 1 : n]
        rows.append((F.cross_entropy(pred, gold, reduction="sum"), len(gold), bool((pred.argmax(-1) == gold).all())))
    return rows


def donor_states(model, rows, device):
    contexts = [(demos[:-1], demos[-1]) for _, demos, _ in rows]
    args, _, lengths = batch(contexts, device)
    with torch.no_grad(), Exits(model) as ex:
        model(**args)
    mask = args["attention_mask"]
    return {e: ex.states[e] for e in EXITS}, mask


def recipient(model, inject, code, rows, device):
    args, seps, lengths = batch([([STUB], q) for _, _, q in rows], device)
    inject.code = code
    out = model(**args)
    inject.code = None
    return output_scores(out["logits"], args["input_ids"], seps, lengths)


@torch.no_grad()
def native(model, rows, device):
    args, seps, lengths = batch([(d, q) for _, d, q in rows], device)
    return output_scores(model(**args)["logits"], args["input_ids"], seps, lengths)


def chunks(rows, n):
    for i in range(0, len(rows), n):
        yield rows[i : i + n]


def release(device):
    sync(device)
    if device.type == "mps":
        torch.mps.empty_cache()


@torch.no_grad()
def evaluate(model, inject, encoders, rows, device, size, baselines=False):
    order = random.Random(SEED + 1).sample(range(len(rows)), len(rows))
    # Wrong-rule codes come from a different task's demonstrations.
    other = [rows[order[(order.index(i) + 1) % len(rows)]] for i in range(len(rows))]
    for i, o in enumerate(other):
        j = 1
        while o[0] == rows[i][0]:
            o = rows[order[(order.index(i) + 1 + j) % len(rows)]]
            j += 1
        other[i] = o
    result = {"items": len(rows), "tasks": len({r[0] for r in rows})}
    tallies = {}

    def add(name, scored):
        t = tallies.setdefault(name, [0, 0.0, 0])
        for loss, count, exact in scored:
            t[0] += exact
            t[1] += float(loss)
            t[2] += count

    for idx in chunks(list(range(len(rows))), size):
        group = [rows[i] for i in idx]
        if baselines:
            add("native", native(model, group, device))
            add("stub", recipient(model, inject, None, group, device))
            release(device)
        if not encoders:
            continue
        states, mask = donor_states(model, group, device)
        wrong, wmask = donor_states(model, [other[i] for i in idx], device)
        for e, enc in encoders.items():
            add(f"exit{e}-matched", recipient(model, inject, enc(states[e], mask), group, device))
            add(f"exit{e}-wrong", recipient(model, inject, enc(wrong[e], wmask), group, device))
        del states, wrong
        release(device)
    for name, (exact, loss, count) in tallies.items():
        result[name] = {"exact": exact, "nll_per_token": loss / count}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--exits", nargs="+", type=int, default=EXITS)
    parser.add_argument("--limit", type=int, default=0, help="smoke test: evaluate this many items")
    args = parser.parse_args()
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    model = load_mdlarc(load_mdlarc_checkpoint(), 6, device).requires_grad_(False)
    train, held = split(items())
    screened = screened_items()
    if args.limit:
        held = held[: args.limit]
        screened = screened[: args.limit]
    print("items", len(train), len(held), len(screened), flush=True)
    scale = model.token_embedding.weight.float().norm(dim=-1).mean().item()
    stem = "arc-operation-code-smoke" if args.limit else "arc-operation-code"
    path = OUT / f"{stem}.json"
    report = json.loads(path.read_text()) if path.exists() else {"exits": {}}
    report.update(
        k=K, steps=args.steps, batch=args.batch, max_area=MAX_AREA,
        train_items=len(train), held_items=len(held),
        train_tasks=len({r[0] for r in train}), held_tasks=len({r[0] for r in held}),
        screened_items=len(screened), screened_tasks=len({r[0] for r in screened}),
    )
    inject = Inject(model)
    rng = random.Random(SEED)
    fit_probe = rng.sample(train, min(len(held), len(train)))
    sets = {"fit": fit_probe, "held": held, "screened": screened}
    with inject:
        base = report.setdefault("baselines", {})
        for name, rows in sets.items():
            if name not in base:
                base[name] = evaluate(model, inject, {}, rows, device, args.batch, baselines=True)
                path.write_text(json.dumps(report, indent=1))
                print("baseline", name, json.dumps(base[name]), flush=True)
        for e in args.exits:
            if str(e) in report["exits"]:
                continue
            torch.manual_seed(SEED + e)
            enc = Encoder(model.config.d_model, scale).to(device)
            opt = torch.optim.AdamW(enc.parameters(), lr=3e-4, weight_decay=0.01)
            started = perf_counter()
            curve = []
            weights = OUT / f"{stem}-exit{e}.pt"
            trained = OUT / f"{stem}-exit{e}-train.json"
            if weights.exists() and trained.exists():
                # Resume: training finished and was saved before evaluation.
                enc.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
                saved = json.loads(trained.read_text())
                curve, seconds = saved["curve"], saved["seconds"]
            for step in range(0 if not curve else args.steps, args.steps):
                group = rng.sample(train, args.batch)
                states, mask = donor_states(model, group, device)
                scored = recipient(model, inject, enc(states[e], mask), group, device)
                loss = sum(s[0] for s in scored) / sum(s[1] for s in scored)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
                opt.step()
                if step % 50 == 0 or step == args.steps - 1:
                    sync(device)
                    curve.append((step, loss.item()))
                    print(e, step, round(loss.item(), 4), round(perf_counter() - started), flush=True)
            if not trained.exists():
                seconds = perf_counter() - started
                torch.save(enc.state_dict(), weights)
                trained.write_text(json.dumps({"curve": curve, "seconds": seconds}))
            enc.eval()
            del opt
            release(device)
            report["exits"][str(e)] = {
                "curve": curve,
                "seconds": seconds,
                **{
                    name: evaluate(model, inject, {e: enc}, rows, device, args.batch)
                    for name, rows in sets.items()
                },
            }
            path.write_text(json.dumps(report, indent=1))
            print(e, json.dumps({k: v for k, v in report["exits"][str(e)]["held"].items()}), flush=True)


if __name__ == "__main__":
    main()

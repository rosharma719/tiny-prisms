"""Audit recoverable ARC grid information before and after the graft interface."""

import argparse
import json
import random
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from atlas.iteration3.assets import ROOT
from atlas.iteration3.donor_transfer import pack, random_donor
from atlas.iteration3.donors import load_mdlarc, load_mdlarc_checkpoint, sync

from .arc_graft import SLOTS, Projector, decoder_for, generate
from .arc_graft_data import gold, grid_text, laptop_panel, load, question, save_ledger
from .benchmark import OUT

SEED = 411736
CACHE = OUT / "arc-representation-states.pt"
DONOR_LEDGER = OUT / "arc-graft-donor.json"
QWEN_ARMS = ("pooled", "repeated-pooled", "spatial", "random-spatial", "resampler")


def batches(rows, count):
    for start in range(0, len(rows), count):
        yield rows[start : start + count]


def native_task(case, output=None):
    query = {"input": case.task["test"][0]["input"]}
    if output is not None:
        query["output"] = output
    return {"train": case.task["train"], "test": [query]}


def pooled(query):
    return (query[:, -1].float() + query.float().mean(dim=1)) * 0.5


@torch.no_grad()
def recurrent_states(model, tasks, device):
    from common import encode_context

    args, boundaries, lengths = pack(tasks, device)
    offsets = [encode_context([], t["test"][0])[1] for t in tasks]
    records = [{} for _ in tasks]
    visit = 0

    def capture(_module, _args, value):
        nonlocal visit
        visit += 1
        if visit not in SLOTS:
            return
        data = value.detach().cpu()
        for record, row, boundary, length, offset in zip(
            records, data, boundaries, lengths, offsets, strict=True
        ):
            record[visit] = row[:length].clone()

    block = model.blocks[model.config.loop_end_layer - 1]
    with block.register_forward_hook(capture):
        model(**args)
    return [
        (torch.stack([row[i] for i in SLOTS]), edge, edge - offset)
        for row, edge, offset in zip(records, boundaries, offsets, strict=True)
    ]


def native_answers():
    report = json.loads(DONOR_LEDGER.read_text())["panels"]
    return {
        key: row["top"][0]
        for panel in ("teacher-fit", "six-identity")
        for key, row in report[panel]["rows"].items()
        if row["top"]
    }


def extract(fit, test, device):
    started = perf_counter()
    checkpoint = load_mdlarc_checkpoint()
    donor = load_mdlarc(checkpoint, 6, device).requires_grad_(False)
    answers = native_answers()
    result = {}
    for source in ("trained", "random"):
        if source == "random":
            baseline = random_donor(checkpoint, device)
            left, right = donor.config.loop_start_layer, donor.config.loop_end_layer
            donor.blocks[left:right].load_state_dict(
                baseline.blocks[left:right].state_dict()
            )
            del baseline
        result[source] = {}
        for group in batches(fit + test, 4):
            prompts = [native_task(c) for c in group]
            for case, (states, edge, start) in zip(
                group, recurrent_states(donor, prompts, device), strict=True
            ):
                if edge + 1 != states.size(1):
                    raise ValueError("Prompt-only capture contains an answer suffix")
                result[source][case.id] = (states, start)
        print("captured", source, len(result[source]), flush=True)
    # Replay only the donor's own independently generated grids. The prompt
    # assay above never sees any suffix, including those from donor predictions.
    donor = load_mdlarc(checkpoint, 6, device).requires_grad_(False)
    result["generated"] = {}
    for group in batches([c for c in fit + test if c.id in answers], 4):
        tasks = [native_task(c, answers[c.id]) for c in group]
        for case, (states, edge, _) in zip(
            group, recurrent_states(donor, tasks, device), strict=True
        ):
            # Include states after emitted answer tokens, excluding the stop token.
            result["generated"][case.id] = states[:, edge + 1 : -1].contiguous()
    sync(device)
    result["seconds"] = perf_counter() - started
    with NamedTemporaryFile(dir=CACHE.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(result, temporary)
        temporary.replace(CACHE)
    finally:
        temporary.unlink(missing_ok=True)
    print("generated suffixes", len(result["generated"]), flush=True)
    return result


def oracle_prompt(case, explicit):
    if not explicit:
        return question(case, gold(case))
    return (
        "Copy the grid exactly. Return only its digits and | row separators. "
        f"End with a semicolon.\nGrid: {grid_text(gold(case))};\nOutput:"
    )


@torch.no_grad()
def qwen_scores(decoder, cases, prompts, support, cap):
    targets = [grid_text(gold(c)) + ";" for c in cases]
    ce = decoder.ce(prompts, support, targets, use_prefix_cache=False)
    decoded = generate(decoder, prompts, support, cap)
    return [
        dict(row, id=c.id, panel=c.panel, exact=row["grid"] == gold(c), nll=nll.item())
        for c, row, nll in zip(cases, decoded, ce["nll_per_example"], strict=True)
    ]


def oracle(test, device, cap, float32):
    decoder = decoder_for(device, float32)
    report = {"cap": cap, "dtype": str(decoder.embed_weight().dtype), "arms": {}}
    for name in ("supplied-grid", "explicit-copy"):
        rows = []
        for group in batches(test, 5):
            prompts = [oracle_prompt(c, name == "explicit-copy") for c in group]
            rows.extend(qwen_scores(decoder, group, prompts, None, cap))
        report["arms"][name] = rows
        print("oracle", name, sum(r["exact"] for r in rows), len(rows), flush=True)
    suffix = "-float32" if decoder.embed_weight().dtype == torch.float32 else ""
    save_ledger(OUT / f"arc-representation-oracle{suffix}.json", report)


class GridReadout(nn.Module):
    """Predict dimensions and coordinate-conditioned colors from frozen memory."""

    def __init__(self, input_width, width=64):
        super().__init__()
        self.memory = nn.Sequential(
            nn.LayerNorm(input_width), nn.Linear(input_width, width)
        )
        self.depth = nn.Embedding(len(SLOTS), width)
        self.row = nn.Embedding(30, width)
        self.col = nn.Embedding(30, width)
        self.shape_query = nn.Parameter(torch.randn(1, width) * 0.1)
        self.shape = nn.Linear(width, 60)
        self.color = nn.Sequential(
            nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 10)
        )

    def encode(self, rows):
        memories = []
        for state, depth_ids in rows:
            state = self.memory(state.float())
            state = (
                state
                + self.depth(torch.tensor(depth_ids, device=state.device))[:, None]
            )
            memories.append(state.flatten(0, 1))
        memory = pad_sequence(memories, batch_first=True)
        keep = (
            torch.arange(memory.size(1), device=memory.device)[None]
            < torch.tensor([len(row) for row in memories], device=memory.device)[
                :, None
            ]
        )
        return memory, keep

    def dimensions(self, memory, keep):
        query = self.shape_query.expand(memory.size(0), 1, -1)
        state = F.scaled_dot_product_attention(
            query, memory, memory, attn_mask=keep[:, None]
        )
        return self.shape(state.squeeze(1)).reshape(-1, 2, 30)

    def colors(self, memory, keep, rows, cols):
        r = self.row.weight[:rows, None]
        c = self.col.weight[None, :cols]
        xy = (r + c).flatten(0, 1).expand(memory.size(0), -1, -1)
        state = F.scaled_dot_product_attention(
            xy, memory, memory, attn_mask=keep[:, None]
        )
        return self.color(torch.cat((xy, state), dim=-1)).reshape(-1, rows, cols, 10)


def probe_features(cache, mode, case):
    if mode in ("generated", "generated-early"):
        state = cache["generated"][case.id]
        if mode == "generated-early":
            state = state[:, : max(1, state.size(1) // 4)]
        return state, tuple(range(len(SLOTS)))
    source = "random" if mode.startswith("random") else "trained"
    states, start = cache[source][case.id]
    depth = (
        (0,)
        if mode.endswith("-first")
        else (3,)
        if mode.endswith("-last")
        else tuple(range(len(SLOTS)))
    )
    selected = states[list(depth)]
    if mode.startswith("pooled"):
        selected = pooled(selected[:, start:])[:, None]
    elif mode == "query":
        selected = selected[:, start:]
    return selected, depth


def label_cells(grids, shape):
    expected = torch.full((len(grids), *shape), -100, dtype=torch.long)
    for i, grid in enumerate(grids):
        expected[i, : grid.size(0), : grid.size(1)] = grid
    return expected


def train_readout(fit, features, steps):
    return next(readout_checkpoints(fit, features, (steps,)))[1]


def readout_checkpoints(fit, features, checkpoints, width=64):
    torch.manual_seed(SEED)
    model = GridReadout(features[fit[0].id][0].size(-1), width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    labels = {c.id: torch.tensor(gold(c)) for c in fit}
    rng = random.Random(SEED)
    for step in range(1, max(checkpoints) + 1):
        group = rng.sample(fit, min(len(fit), 4))
        grids = [labels[c.id] for c in group]
        dims = torch.tensor([list(g.shape) for g in grids])
        height, grid_width = dims.max(dim=0).values.tolist()
        memory, mask = model.encode([features[c.id] for c in group])
        dim_logits = model.dimensions(memory, mask)
        cell_logits = model.colors(memory, mask, height, grid_width)
        loss = F.cross_entropy(dim_logits.flatten(0, 1), dims.flatten() - 1)
        loss += F.cross_entropy(
            cell_logits.flatten(0, 2),
            label_cells(grids, (height, grid_width)).flatten(),
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in checkpoints:
            yield step, model.eval()
            model.train()


@torch.no_grad()
def score_readout(model, test, features):
    rows = []
    for case in test:
        memory, mask = model.encode([features[case.id]])
        height, width = (model.dimensions(memory, mask)[0].argmax(-1) + 1).tolist()
        truth = torch.tensor(gold(case))
        th, tw = truth.shape
        colors = model.colors(memory, mask, height, width)[0].argmax(-1)
        shape_exact = (height, width) == (th, tw)
        grid = colors.tolist()
        oracle_colors = (
            colors if shape_exact else model.colors(memory, mask, th, tw)[0].argmax(-1)
        )
        rows.append(
            {
                "id": case.id,
                "panel": case.panel,
                "predicted_shape": [height, width],
                "shape_exact": shape_exact,
                "exact": grid == gold(case),
                "cell_correct_given_shape": int((oracle_colors == truth).sum()),
                "cells": truth.numel(),
                "grid": grid,
            }
        )
    return rows


def shuffled_cases(cases):
    result = {}
    for panel in dict.fromkeys(c.panel for c in cases):
        rows = [c for c in cases if c.panel == panel]
        for offset in range(1, len(rows)):
            rotated = rows[offset:] + rows[:offset]
            if all(a.family != b.family for a, b in zip(rows, rotated, strict=True)):
                result.update({a.id: b.id for a, b in zip(rows, rotated, strict=True)})
                break
        else:
            raise ValueError(f"No same-panel, different-family shuffle for {panel}")
    return result


def readout(cache, fit, test, steps):
    report = {
        "steps": steps,
        "extract_seconds": cache["seconds"],
        "arms": {},
        "fit_summary": {},
        "fit_ids": [c.id for c in fit],
    }
    paired = [c for c in test if c.id in cache["generated"]]
    paired_fit = [c for c in fit if c.id in cache["generated"]]
    shuffled = shuffled_cases(test)
    report["generated_fit_ids"] = [c.id for c in paired_fit]
    report["shuffled"] = shuffled
    for mode in (
        "pooled",
        "query",
        "full",
        "full-first",
        "full-last",
        "random",
        "full-completion-panel",
        "generated-early",
        "generated",
    ):
        fit_cohort, eval_cohort = (
            (paired_fit, paired)
            if mode in ("generated", "generated-early", "full-completion-panel")
            else (fit, test)
        )
        feature = "full" if mode == "full-completion-panel" else mode
        features = {
            c.id: probe_features(cache, feature, c) for c in fit_cohort + eval_cohort
        }
        model = train_readout(fit_cohort, features, steps)
        seen = score_readout(model, fit_cohort, features)
        report["fit_summary"][mode] = {
            "count": len(seen),
            "exact": sum(r["exact"] for r in seen),
            "shape_exact": sum(r["shape_exact"] for r in seen),
        }
        report["arms"][mode] = score_readout(model, eval_cohort, features)
        if mode in ("pooled", "full"):
            report["arms"][mode + "-shuffled"] = score_readout(
                model, test, {c.id: features[shuffled[c.id]] for c in test}
            )
        print("probe", mode, sum(r["exact"] for r in report["arms"][mode]), flush=True)
        save_ledger(OUT / "arc-representation-readout.json", report)


def position_probes(cache, fit, test, steps):
    """Expose the native position IDs explicitly to the query and full readers."""
    sys.path.insert(0, str(ROOT / "upstream/mdlarc/src"))
    device = torch.device("cpu")
    positions = {}
    frequencies = torch.logspace(0, -2, 8)
    for group in batches(fit + test, 6):
        args, _, lengths = pack([native_task(c) for c in group], device)
        for c, coords, length in zip(group, args["positions_3d"], lengths, strict=True):
            angles = coords[:length, :, None].float() * frequencies
            positions[c.id] = torch.cat((angles.sin(), angles.cos()), dim=-1).flatten(1)

    report = {"steps": steps, "arms": {}, "fit_summary": {}}
    for mode in ("query", "full"):
        features = {}
        for case in fit + test:
            states, depth = probe_features(cache, mode, case)
            tags = positions[case.id][-states.size(1) :].expand(states.size(0), -1, -1)
            features[case.id] = torch.cat((states.float(), tags), dim=-1), depth
        model = train_readout(fit, features, steps)
        seen = score_readout(model, fit, features)
        report["fit_summary"][mode] = sum(r["exact"] for r in seen)
        report["arms"][mode] = score_readout(model, test, features)
        print(
            "with native positions",
            mode,
            sum(r["exact"] for r in report["arms"][mode]),
            flush=True,
        )
    save_ledger(OUT / "arc-representation-position-probes.json", report)


def capacity_curves(cache, fit, test):
    """Assess fitting capacity separately from transfer across puzzle families."""
    arms = [
        ("pooled", 64),
        ("pooled", 128),
        ("full", 64),
        ("full", 128),
        ("generated", 128),
    ]
    checkpoints = (128, 384)
    report = {"arms": {}, "checkpoints": checkpoints, "seed": SEED}
    for mode, width in arms:
        fit_cases, test_cases = (
            (
                [c for c in fit if c.id in cache[mode]],
                [c for c in test if c.id in cache[mode]],
            )
            if mode == "generated"
            else (fit, test)
        )
        features = {
            c.id: probe_features(cache, mode, c) for c in fit_cases + test_cases
        }
        name = f"{mode}-{width}"
        report["arms"][name] = []
        for steps, model in readout_checkpoints(
            fit_cases, features, checkpoints, width
        ):
            row = {
                "steps": steps,
                "fit": score_readout(model, fit_cases, features),
                "test": score_readout(model, test_cases, features),
                "trainable": sum(p.numel() for p in model.parameters()),
            }
            print(
                "capacity",
                name,
                steps,
                sum(x["exact"] for x in row["fit"]),
                sum(x["exact"] for x in row["test"]),
                flush=True,
            )
            report["arms"][name].append(row)
            save_ledger(OUT / "arc-native-capacity.json", report)


def emitted_cell_states(cache, answers, case, loop, before):
    grid = torch.tensor(answers[case.id])
    height, width = grid.shape
    positions = (
        torch.arange(height)[:, None] * (width + 1) + torch.arange(width)
    ).flatten()
    decoded = cache["generated"][case.id][loop]
    if len(decoded) != height * (width + 1) - 1:
        raise ValueError(
            f"Native output positions disagree with the grid for {case.id}"
        )
    if before:
        boundary = cache["trained"][case.id][0][loop, -1:]
        decoded = torch.cat((boundary, decoded[:-1]))
    return F.normalize(decoded[positions].float(), dim=-1), grid


def aligned_cells(cache, fit, test):
    """Positive control with donor-decoded coordinates supplied to a cell readout."""
    answers = native_answers()
    fit = [case for case in fit if case.id in cache["generated"]]
    test = [case for case in test if case.id in cache["generated"]]
    report = {"fit_ids": [case.id for case in fit], "arms": {}}
    for loop in (0, len(SLOTS) - 1):
        for before in (True, False):
            x, grids = zip(
                *(emitted_cell_states(cache, answers, c, loop, before) for c in fit),
                strict=True,
            )
            x = F.pad(torch.cat(x), (0, 1), value=1)
            y = F.one_hot(torch.cat([g.flatten() for g in grids]), 10).float()
            w = torch.linalg.solve(x.T @ x + 0.5 * torch.eye(x.size(-1)), x.T @ y)
            rows = []
            for case in test:
                states, emitted = emitted_cell_states(
                    cache, answers, case, loop, before
                )
                inferred = (
                    (F.pad(states, (0, 1), value=1) @ w).argmax(-1).reshape_as(emitted)
                )
                rows.append(
                    {
                        "id": case.id,
                        "panel": case.panel,
                        "cells": emitted.numel(),
                        "emitted_cell_correct": int((inferred == emitted).sum()),
                        "emitted_grid_exact": bool(inferred.eq(emitted).all()),
                        "gold_grid_exact": inferred.tolist() == gold(case),
                        "grid": inferred.tolist(),
                    }
                )
            mode = f"loop-{SLOTS[loop]}-{'before' if before else 'after'}"
            report["arms"][mode] = rows
            print(
                "aligned", mode, sum(r["emitted_grid_exact"] for r in rows), flush=True
            )
    save_ledger(OUT / "arc-representation-aligned-cells.json", report)


class Resampler(nn.Module):
    def __init__(self, width, decoder):
        super().__init__()
        self.memory = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 192))
        self.queries = nn.Parameter(torch.randn(32, 192) * 0.1)
        self.reader = nn.MultiheadAttention(192, 4, batch_first=True)
        self.out = nn.Linear(192, decoder.hidden)
        self.shell = decoder.shell

    def forward(self, states):
        keys = [self.memory(x.float()).flatten(0, 1) for x in states]
        padded = pad_sequence(keys, batch_first=True)
        mask = (
            torch.arange(padded.size(1), device=padded.device)[None]
            >= torch.tensor([len(x) for x in keys], device=padded.device)[:, None]
        )
        queries = self.queries.expand(len(states), -1, -1)
        x, _ = self.reader(
            queries, padded, padded, key_padding_mask=mask, need_weights=False
        )
        return self.shell * F.normalize(self.out(x), dim=-1)


def latent_support(module, mode, cache, ids, device):
    if mode == "constant":
        return (
            module(cache["constant"].to(device)).unsqueeze(0).expand(len(ids), -1, -1)
        )
    rows = []
    source = "random" if mode == "random-spatial" else "trained"
    for key in ids:
        states, start = cache[source][key]
        query = states[:, start:].to(device)
        if mode == "resampler":
            rows.append(states.to(device))
        elif mode in ("spatial", "random-spatial"):
            indices = (
                torch.linspace(0, query.size(1) - 1, 8, device=device).round().long()
            )
            rows.append(query[:, indices].flatten(0, 1).float())
        else:
            slots = pooled(query)
            rows.append(
                slots.repeat_interleave(8, dim=0)
                if mode == "repeated-pooled"
                else slots
            )
    return module(rows if mode == "resampler" else torch.stack(rows))


def qwen_grafts(cache, fit, test, device, args):
    decoder = decoder_for(device, args.float32)
    train = random.Random(411723).sample(fit, len(fit))[:8]
    report = {
        "cap": args.cap,
        "steps": args.qwen_steps,
        "dtype": str(decoder.embed_weight().dtype),
        "fit_ids": [c.id for c in train],
        "test_ids": [c.id for c in test],
        "arms": {},
    }
    suffix = "-bfloat16" if decoder.embed_weight().dtype == torch.bfloat16 else ""
    path = OUT / (
        f"arc-procedure-constant-prefix{suffix}.json"
        if args.mode == "constant-prefix"
        else f"arc-representation-qwen{suffix}.json"
    )
    if args.mode == "constant-prefix":
        # Identical trainable projector to the spatial arm, with a fixed input
        # that supplies slot identities and carries no puzzle or donor information.
        width = next(iter(cache["trained"].values()))[0].size(-1)
        cache["constant"] = torch.randn(
            32, width, generator=torch.Generator().manual_seed(SEED)
        )
    if args.resume and path.exists():
        old = json.loads(path.read_text())
        if any(old.get(key) != value for key, value in report.items() if key != "arms"):
            raise ValueError("Resume requires the saved precision, budgets and panels")
        report["arms"] = old["arms"]
    shuffled = shuffled_cases(test)
    for mode in args.qwen_arms:
        arms = (
            ((mode, False), (mode + "-shuffled", True))
            if mode in ("pooled", "spatial", "resampler")
            else ((mode, False),)
        )
        if all(label in report["arms"] for label, _ in arms):
            continue
        started = perf_counter()
        torch.manual_seed(SEED)
        width = next(iter(cache["trained"].values()))[0].size(-1)
        module = (
            Resampler(width, decoder)
            if mode == "resampler"
            else Projector(width, decoder.hidden, decoder.shell)
        ).to(device)
        optimizer = torch.optim.AdamW(module.parameters(), lr=0.001)
        losses = []
        for i in range(args.qwen_steps):
            c = train[i % len(train)]
            support = latent_support(module, mode, cache, [c.id], device)
            loss = decoder.ce(
                [question(c)],
                support,
                [grid_text(gold(c)) + ";"],
                use_prefix_cache=True,
            )["loss"]
            optimizer.zero_grad()
            loss.backward()
            try:
                nn.utils.clip_grad_norm_(
                    module.parameters(), 1, error_if_nonfinite=True
                )
            except RuntimeError as exc:
                raise RuntimeError(
                    f"{mode} clipping failed at update {i + 1} on {c.id} "
                    f"with loss {loss.item():.6f}"
                ) from exc
            optimizer.step()
            losses.append(loss.item())
        sync(device)
        train_seconds = perf_counter() - started
        module.eval()
        for label, mismatch in arms:
            rows = []
            for group in batches(test, 10):
                ids = [shuffled[c.id] if mismatch else c.id for c in group]
                with torch.no_grad():
                    support = latent_support(module, mode, cache, ids, device)
                    rows.extend(
                        qwen_scores(
                            decoder,
                            group,
                            [question(c) for c in group],
                            support,
                            args.cap,
                        )
                    )
                for row, donor_id in zip(rows[-len(group) :], ids, strict=True):
                    row["donor_id"] = donor_id
            report["arms"][label] = {
                "trainable": sum(p.numel() for p in module.parameters()),
                "train_seconds": train_seconds,
                "losses": losses,
                "rows": rows,
            }
            save_ledger(path, report)
            print("qwen", label, sum(r["exact"] for r in rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=(
            "extract",
            "probe",
            "probe-positions",
            "capacity",
            "constant-prefix",
            "aligned-cells",
            "oracle",
            "qwen",
        ),
    )
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument(
        "--float32", dest="float32", action="store_true", default=None
    )
    precision.add_argument("--bfloat16", dest="float32", action="store_false")
    parser.add_argument("--cap", type=int, default=160)
    parser.add_argument("--probe-steps", type=int, default=128)
    parser.add_argument("--qwen-steps", type=int, default=16)
    parser.add_argument("--qwen-arms", nargs="+", choices=QWEN_ARMS, default=QWEN_ARMS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.float32 is None:
        args.float32 = args.mode in ("qwen", "constant-prefix")
    if min(args.cap, args.probe_steps, args.qwen_steps) < 1:
        parser.error("Use positive update and token budgets")
    torch.set_num_threads(3)
    device = torch.device(args.device)
    fit, test = load()
    if args.mode == "extract":
        extract(fit, test, device)
    elif args.mode == "oracle":
        _, pilot_test = laptop_panel(fit, test)
        oracle(pilot_test, device, args.cap, args.float32)
    else:
        states = torch.load(CACHE, map_location="cpu", weights_only=True, mmap=True)
        if args.mode == "probe":
            readout(states, fit, test, args.probe_steps)
        elif args.mode == "probe-positions":
            position_probes(states, fit, test, args.probe_steps)
        elif args.mode == "capacity":
            capacity_curves(states, fit, test)
        elif args.mode == "aligned-cells":
            aligned_cells(states, fit, test)
        else:
            pilot_fit, pilot_test = laptop_panel(fit, test)
            if args.mode == "constant-prefix":
                args.qwen_arms = ("constant",)
            qwen_grafts(states, pilot_fit, pilot_test, device, args)


if __name__ == "__main__":
    main()

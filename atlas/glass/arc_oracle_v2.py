"""Audit frozen Qwen's ability to copy supplied grids under controlled decoding."""

import argparse
import json
import math
import random
from collections import defaultdict

import torch

from .arc_graft import decoder_for
from .arc_graft_data import gold, grid_text, laptop_panel, load, parse_grid, save_ledger
from .arc_representation import batches
from .benchmark import OUT

SEED = 411741
ARMS = (
    "lrt-pipe-semicolon",
    "lrt-pipe-eos",
    "chat-pipe",
    "chat-json",
    "shape-constrained",
    "coordinate-cells",
    "row-boundary",
)


def diagnostic_cases():
    _, pilot = laptop_panel(*load())
    rng = random.Random(SEED)
    random_grids = [
        (
            f"random-{i:02d}",
            "random",
            [[rng.randrange(10) for _ in range(w)] for _ in range(h)],
        )
        for i, (h, w) in enumerate(
            [(h, w) for h in range(2, 6) for w in range(2, 7)] + [(8, 8), (5, 13)]
        )
    ]
    return [(c.id, c.panel, gold(c)) for c in pilot] + random_grids


def copy_prompt(grid, json_format=False):
    if json_format:
        target = json.dumps(grid, separators=(",", ":"))
        return (
            "Copy the following grid exactly as a JSON array of arrays of integers. "
            f"Return only the complete array.\nGrid: {target}"
        )
    return (
        "Copy the grid exactly. Return only its digits and | row separators. "
        f"End with a semicolon.\nGrid: {grid_text(grid)};\nOutput:"
    )


def encode(decoder, prompt, standard):
    if standard:
        return decoder.tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
    return decoder.pre_ids(prompt) + decoder.post_ids


def left_pad(rows, decoder):
    width = max(map(len, rows))
    ids = torch.full(
        (len(rows), width), decoder.pad_id, dtype=torch.long, device=decoder.device
    )
    keep = torch.zeros_like(ids)
    for i, tokens in enumerate(rows):
        ids[i, -len(tokens) :] = torch.tensor(tokens, device=ids.device)
        keep[i, -len(tokens) :] = 1
    return ids, keep


def single_id(decoder, text):
    ids = decoder.tok.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"Expected a single Qwen token for {text!r}")
    return ids[0]


def grid_schedule(height, width, separator, terminator, stop):
    """Use -1 for a free digit position and real IDs for fixed punctuation."""
    return (
        ([-1] * width + [separator]) * (height - 1) + [-1] * width + [terminator, stop]
    )


class ShapeConstraint:
    def __init__(self, shapes, source_width, decoder):
        self.device = decoder.device
        self.stop = decoder.eos_id
        pipe, semicolon = [single_id(decoder, token) for token in "|;"]
        schedules = [grid_schedule(h, w, pipe, semicolon, self.stop) for h, w in shapes]
        end = max(map(len, schedules))
        self.schedule = torch.tensor(
            [row + [self.stop] * (end - len(row)) for row in schedules],
            device=self.device,
        )
        self.digits = torch.tensor(
            [single_id(decoder, str(i)) for i in range(10)], device=self.device
        )
        self.source_width = source_width

    def __call__(self, input_ids, scores):
        slot = self.schedule[:, input_ids.size(1) - self.source_width]
        restricted = torch.full_like(scores, -math.inf)
        restricted[:, self.digits] = scores[:, self.digits].masked_fill(
            slot[:, None] >= 0, -math.inf
        )
        index = slot.clamp_min(0)[:, None]
        values = torch.where(
            slot[:, None] >= 0, scores.gather(1, index), restricted.gather(1, index)
        )
        restricted.scatter_(1, index, values)
        return restricted


def read_grid(text, json_format):
    if not json_format:
        return parse_grid(text)
    try:
        grid = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return None
    if (
        isinstance(grid, list)
        and 1 <= len(grid) <= 30
        and isinstance(grid[0], list)
        and 1 <= len(grid[0]) <= 30
        and all(
            isinstance(row, list)
            and len(row) == len(grid[0])
            and all(type(x) is int and 0 <= x <= 9 for x in row)
            for row in grid
        )
    ):
        return grid
    return None


@torch.no_grad()
def greedy_arm(decoder, cases, mode):
    from transformers import LogitsProcessorList

    as_json = mode == "chat-json"
    standard = mode.startswith("chat") or mode == "shape-constrained"
    eos = [decoder.eos_id, decoder.tok.convert_tokens_to_ids("<|endoftext|>")]
    stops = eos + [single_id(decoder, ";")] if mode == "lrt-pipe-semicolon" else eos
    groups = defaultdict(list)
    for case in cases:
        grid = case[2]
        text = (
            json.dumps(grid, separators=(",", ":"))
            if as_json
            else grid_text(grid) + ";"
        )
        reference_length = len(decoder.tok.encode(text, add_special_tokens=False))
        budget = ((reference_length + 24 + 15) // 16) * 16
        groups[budget].append(case)
    results = []
    for budget, bucket in sorted(groups.items()):
        for group in batches(bucket, 12):
            sources = [
                encode(decoder, copy_prompt(c[2], as_json), standard) for c in group
            ]
            ids, keep = left_pad(sources, decoder)
            processors = None
            if mode == "shape-constrained":
                processor = ShapeConstraint(
                    [(len(c[2]), len(c[2][0])) for c in group], ids.size(1), decoder
                )
                processors = LogitsProcessorList([processor])
                budget = processor.schedule.size(1)
            generated = decoder.model.generate(
                input_ids=ids,
                attention_mask=keep,
                max_new_tokens=budget,
                do_sample=False,
                eos_token_id=stops,
                pad_token_id=decoder.pad_id,
                temperature=None,
                top_p=None,
                top_k=None,
                logits_processor=processors,
            )[:, ids.size(1) :]
            for (key, panel, target), tokens in zip(
                group, generated.tolist(), strict=True
            ):
                index = next(
                    (i for i, t in enumerate(tokens) if t in stops), len(tokens)
                )
                stop = tokens[index] if index < len(tokens) else None
                text = decoder.tok.decode(
                    tokens[:index], skip_special_tokens=True
                ).strip()
                grid = read_grid(text, as_json)
                results.append(
                    {
                        "id": key,
                        "panel": panel,
                        "exact": grid == target,
                        "grid": grid,
                        "first_row_only": grid == target[:1],
                        "text": text,
                        "budget": budget,
                        "stop": None if stop is None else decoder.tok.decode([stop]),
                    }
                )
    return results


@torch.no_grad()
def last_hidden(decoder, rows):
    ids, keep = left_pad(rows, decoder)
    position = (keep.cumsum(dim=1) - 1).clamp_min(0)
    return decoder.model.model(
        input_ids=ids, attention_mask=keep, position_ids=position, use_cache=False
    ).last_hidden_state[:, -1]


@torch.no_grad()
def coordinate_cells(decoder, cases):
    tokens = torch.tensor(
        [single_id(decoder, str(i)) for i in range(10)], device=decoder.device
    )
    head = decoder.model.lm_head.weight[tokens]
    examples = []
    for key, panel, grid in cases:
        for i, row in enumerate(grid):
            for j in range(len(row)):
                prompt = (
                    "Copy one cell from this JSON grid. Coordinates start at 1. "
                    f"Grid: {json.dumps(grid, separators=(',', ':'))}\n"
                    f"Row {i + 1}, column {j + 1}. Return a single digit."
                )
                examples.append((key, i, j, encode(decoder, prompt, True)))
    predictions = {key: [[-1] * len(row) for row in grid] for key, _, grid in cases}
    # Fixed-length ordering reduces padding across the independent contexts.
    for group in batches(sorted(examples, key=lambda x: len(x[3])), 40):
        hidden = last_hidden(decoder, [row[3] for row in group])
        colors = torch.nn.functional.linear(hidden, head).argmax(-1).tolist()
        for (key, i, j, _), color in zip(group, colors, strict=True):
            predictions[key][i][j] = color
    return [
        {
            "id": key,
            "panel": panel,
            "grid": predictions[key],
            "exact": predictions[key] == grid,
            "cell_correct": sum(
                x == y
                for a, b in zip(predictions[key], grid, strict=True)
                for x, y in zip(a, b, strict=True)
            ),
            "cells": len(grid) * len(grid[0]),
        }
        for key, panel, grid in cases
    ]


@torch.no_grad()
def row_boundary(decoder, cases):
    marks = ["|", ";", decoder.tok.eos_token, "<|endoftext|>"]
    ids = [single_id(decoder, x) for x in marks]
    result = []
    for standard in (False, True):
        for group in batches(cases, 12):
            prompts = [
                encode(decoder, copy_prompt(grid), standard)
                + decoder.tok.encode(grid_text(grid[:1]), add_special_tokens=False)
                for _, _, grid in group
            ]
            logits = decoder.model.lm_head(last_hidden(decoder, prompts)).float()
            logp = logits.log_softmax(-1)
            for (key, panel, _), p, best in zip(
                group, logp[:, ids].tolist(), logits.argmax(-1).tolist(), strict=True
            ):
                result.append(
                    {
                        "id": key,
                        "panel": panel,
                        "format": "standard" if standard else "lrt",
                        "continuation_logp": p[0],
                        "semicolon_logp": p[1],
                        "eos_logp": p[2],
                        "endoftext_logp": p[3],
                        "top_token": decoder.tok.decode([best]),
                        "stop_wins": max(p[1:]) > p[0],
                    }
                )
    return result


def run_precision(device, precision, arms):
    decoder = decoder_for(device, float32=precision == "float32")
    cases = diagnostic_cases()
    output = OUT / f"arc-oracle-v2-{precision}.json"
    report = (
        json.loads(output.read_text())
        if output.exists()
        else {"arms": {}, "seed": SEED}
    )
    dtype = str(decoder.embed_weight().dtype)
    ids = {c[0] for c in cases}
    if (
        report["seed"] != SEED
        or report.get("dtype", dtype) != dtype
        or any({row["id"] for row in rows} != ids for rows in report["arms"].values())
    ):
        raise ValueError(
            "The saved oracle ledger uses a different precision or grid panel"
        )
    report["dtype"] = dtype
    for mode in arms:
        if mode in report["arms"]:
            continue
        if mode == "row-boundary":
            rows = row_boundary(decoder, cases)
        elif mode == "coordinate-cells":
            rows = coordinate_cells(decoder, cases)
        else:
            rows = greedy_arm(decoder, cases, mode)
        report["arms"][mode] = rows
        print(
            precision,
            mode,
            sum(row.get("exact", False) for row in rows),
            len(rows),
            flush=True,
        )
        save_ledger(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument(
        "--precision",
        choices=("bfloat16", "float32"),
        nargs="+",
        default=("bfloat16", "float32"),
    )
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    args = parser.parse_args()
    if args.device == "cpu" and "bfloat16" in args.precision:
        parser.error("The pinned CPU decoder uses float32")
    torch.set_num_threads(3)
    for precision in args.precision:
        run_precision(torch.device(args.device), precision, args.arms)


if __name__ == "__main__":
    main()

"""Paired constrained scoring on fresh public math items."""

import argparse
import json
import re
from collections import Counter
from math import comb
from random import Random
from time import perf_counter

import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

from atlas.iteration3.assets import ROOT
from atlas.iteration4.paired import (
    BASE,
    DONOR,
    Problem,
    load,
    problems,
    rank,
)
from atlas.iteration4.paired import OUT as PRIOR
from atlas.iteration5 import OUT as ITERATION_5

from . import save


def build():
    prior_math = {
        row["key"]
        for rows in json.loads((PRIOR / "paired-math500.json").read_text())[
            "rows"
        ].values()
        for row in rows
    }
    prior_math.update(
        int(row["key"])
        for row in json.loads(
            (ITERATION_5 / "qualification-qwen-math-base.json").read_text()
        )["rows"]
        if row["panel"].startswith("math500")
    )
    prior_gsm = {row.key for row in problems()}
    math = [
        json.loads(line)
        for line in (ROOT / "assets/math500/test.jsonl").read_text().splitlines()
    ]
    rng = Random(615120)
    panels = {}
    for level in range(1, 6):
        eligible = [
            (i, row["problem"], row["answer"], [])
            for i, row in enumerate(math)
            if i not in prior_math
            and row["level"] == level
            and re.fullmatch(r"-?\d+", row["answer"])
            and len(row["problem"]) <= 650
        ]
        panels[f"math500-{level}"] = rng.sample(eligible, min(24, len(eligible)))
    gsm = pq.read_table(
        ROOT / "assets/gsm8k/main/test-00000-of-00001.parquet"
    ).to_pylist()
    eligible = []
    for i, row in enumerate(gsm):
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        if (
            i not in prior_gsm
            and re.fullmatch(r"\d+", gold)
            and len(row["question"]) <= 650
        ):
            steps = [int(term) for term in re.findall(r"=(-?\d+)>>", row["answer"])]
            eligible.append((i, row["question"], gold, steps))
    panels["gsm8k"] = rng.sample(eligible, 96)
    result = {}
    for panel, items in panels.items():
        result[panel] = []
        for key, prompt, gold, steps in items:
            number = int(gold)
            scale = max(2, abs(number) // 10)
            options = list(
                dict.fromkeys(
                    [v for v in steps[::-1] if v != number]
                    + [number + scale, number - scale, number + 1, number - 1]
                )
            )[:3]
            options = [gold, *map(str, options)]
            rng.shuffle(options)
            result[panel].append(
                Problem(key, prompt, gold, options, options.index(gold))
            )
    return result


def paired(rows):
    counts = Counter((a["exact"], b["exact"]) for a, b in rows)
    wins, losses = counts[False, True], counts[True, False]
    n = wins + losses
    return {
        "n": len(rows),
        "base": counts[True, True] + losses,
        "distill": counts[True, True] + wins,
        "distill_only": wins,
        "base_only": losses,
        "exact_p": min(
            1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    args = parser.parse_args()
    started = perf_counter()
    torch.set_num_threads(3)
    device = torch.device(args.device)
    panels = build()
    ledger = {
        "panels": {p: [vars(row) for row in rows] for p, rows in panels.items()},
        "scores": {},
        "device": str(device),
    }
    for name, path in (("base", BASE), ("distill", DONOR)):
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = load(path, device)
        ledger["scores"][name] = {}
        for panel, rows in panels.items():
            rotated = [
                Problem(
                    r.key,
                    r.question,
                    r.answer,
                    r.choices[1:] + r.choices[:1],
                    (r.correct - 1) % 4,
                )
                for r in rows
            ]
            ledger["scores"][name][panel] = [
                rank(model, tokenizer, rows, device),
                rank(model, tokenizer, rotated, device),
            ]
            save("qwen", ledger)
            print(name, panel, len(rows), flush=True)
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
    groups = {
        panel: list(
            zip(
                *[ledger["scores"][name][panel][0] for name in ("base", "distill")],
                strict=True,
            )
        )
        for panel in panels
    }
    stable = {}
    for panel in panels:
        both = []
        for name in ("base", "distill"):
            first, second = ledger["scores"][name][panel]
            both.append(
                [
                    {"exact": a["exact"] and b["exact"]}
                    for a, b in zip(first, second, strict=True)
                ]
            )
        stable[panel] = list(zip(*both, strict=True))
    ledger["primary"] = {panel: paired(rows) for panel, rows in groups.items()}
    ledger["stable"] = {panel: paired(rows) for panel, rows in stable.items()}
    for key, group in (("primary", groups), ("stable", stable)):
        ledger[key]["math500"] = paired(
            [r for p, rows in group.items() if p.startswith("math") for r in rows]
        )
        ledger[key]["pooled"] = paired([r for rows in group.values() for r in rows])
    ledger["seconds"] = perf_counter() - started
    save("qwen", ledger)


if __name__ == "__main__":
    main()

"""Restore access to evidence by token, attention layer, and head group."""

import argparse
import json
import math
from time import perf_counter

import torch

from .arithmetic import load, render
from .benchmark import OUT
from .qwen_evidence_logits import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    torch.set_num_threads(3)
    start = perf_counter()
    old = json.loads((OUT / "arithmetic-transfer-math-unary.json").read_text())
    target = old["target"]
    device = torch.device(args.device)
    model, tokenizer = load("math", device)
    n = len(model.model.layers)
    h = model.config.num_attention_heads
    everything = tuple(range(n))
    assignments = {
        "clean": None,
        "blocked": None,
        "permit-all": (everything, None, "all"),
        "first-example": (everything, None, "first"),
        "second-example": (everything, None, "second"),
        "even-heads": (everything, tuple(range(0, h, 2)), "all"),
        "odd-heads": (everything, tuple(range(1, h, 2)), "all"),
        **{
            f"layers-{i + 1}": (tuple(range(i * n // 4, (i + 1) * n // 4)), None, "all")
            for i in range(4)
        },
    }
    prompts = [render(row, 2) for row in target]
    candidates = [
        (r["query"][2][r["rule"]], r["query"][2][1 - r["rule"]]) for r in target
    ]
    shifts = torch.zeros(len(target), model.config.hidden_size)
    report = {"rows": {}, "layers": n, "heads": h}
    for key, pathway in assignments.items():
        estimates = score(
            model,
            tokenizer,
            prompts,
            candidates,
            shifts,
            None,
            device,
            block_evidence=key != "clean",
            pathway=pathway,
        )
        rows = [
            {
                "id": row["id"],
                "gold_logp": gold,
                "alternate_logp": alt,
                "margin": gold - alt,
            }
            for row, (gold, alt, _) in zip(target, estimates, strict=True)
        ]
        if any(not math.isfinite(row["margin"]) for row in rows):
            raise RuntimeError(f"Non-finite scores for {key} on {device}")
        report["rows"][key] = rows
        report["seconds"] = perf_counter() - start
        (OUT / "qwen-pathways.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(
            key,
            sum(r["margin"] > 0 for r in rows),
            round(sum(r["margin"] for r in rows) / len(rows), 3),
            flush=True,
        )


if __name__ == "__main__":
    main()

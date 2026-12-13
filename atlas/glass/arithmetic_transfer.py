"""Transfer an evidence-use direction between disjoint language-native rule families."""

import argparse
import json
from math import log2
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from .arithmetic import COUNTS, episodes, load, prediction, render, unary_episodes
from .benchmark import OUT

DONOR = ("weighted-sum", "signed-sum")
RECIPIENT = ("extrema", "step-size")
VARIANTS = ("clean", "matched", "single", "random", "sign-shuffled", "opposite-donor")
LAYER = 14


def acceptance(report, model, families=RECIPIENT):
    panels = report["models"][model]["panels"]
    explicit = [row["exact"] for row in panels["explicit"] if row["family"] in families]
    start = sum(row["exact"] for row in panels["0"] if row["family"] in families)
    end = sum(row["exact"] for row in panels["16"] if row["family"] in families)
    return sum(explicit) / len(explicit) >= 0.75 and end - start >= len(explicit) / 8


def prepare(tokenizer, prompts, device, prefix_only=False):
    encoded_prefix = [
        tokenizer.encode(prefix, add_special_tokens=False) for prefix, _, _ in prompts
    ]
    sequences = (
        encoded_prefix
        if prefix_only
        else [
            tokenizer.encode(prefix + suffix, add_special_tokens=False)
            for prefix, suffix, _ in prompts
        ]
    )
    if any(
        sequence[: len(prefix)] != prefix
        for sequence, prefix in zip(sequences, encoded_prefix, strict=True)
    ):
        raise RuntimeError("Evidence anchor was retokenized by the query")
    encoded = tokenizer.pad(
        {"input_ids": sequences}, padding=True, return_tensors="pt"
    ).to(device)
    prefix_length = torch.tensor([len(x) for x in encoded_prefix], device=device)
    offset = encoded.input_ids.shape[1] - encoded.attention_mask.sum(-1)
    return encoded, offset + prefix_length - 1


@torch.inference_mode()
def states(model, tokenizer, rendered, block, device):
    features = []
    for batch in range(0, len(rendered), 8):
        encoded, positions = prepare(
            tokenizer, rendered[batch : batch + 8], device, prefix_only=True
        )

        def capture(_block, _args, output, positions=positions):
            features.append(
                output[torch.arange(len(positions), device=device), positions]
                .float()
                .cpu()
            )

        with block.register_forward_hook(capture):
            model.model(**encoded, use_cache=False)
    return torch.cat(features)


@torch.inference_mode()
def generate(model, tokenizer, prompts, block, device, shift):
    results = []
    for offset in range(0, len(prompts), 8):
        rendered = prompts[offset : offset + 8]
        encoded, positions = prepare(tokenizer, rendered, device)
        batch = torch.arange(len(positions), device=device)
        delta = shift[offset : offset + 8].to(device)
        prefill = encoded.input_ids.size(1)

        def inject(
            _block,
            _args,
            output,
            batch=batch,
            positions=positions,
            delta=delta,
            prefill=prefill,
        ):
            if output.size(1) != prefill:
                return None
            values = output.clone()
            values[batch, positions] = (output[batch, positions].float() + delta).to(
                output
            )
            return values

        with block.register_forward_hook(inject):
            generated = model.generate(
                **encoded,
                max_new_tokens=5,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        results.extend(
            tokenizer.batch_decode(generated[:, prefill:], skip_special_tokens=True)
        )
    return results


def norm_match(a, b):
    return a * (
        b.norm(dim=-1, keepdim=True) / a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    )


def normalize(matrix):
    return F.normalize(matrix, dim=-1)


def gain(bank):
    return normalize(normalize(bank).mean(dim=0))


def summarize(panels):
    log_cost = [log2(1 + k) for k in COUNTS]
    table = {}
    for name in VARIANTS:
        curve = [
            sum(row["exact"] for row in panels[str(k)][name])
            / len(panels[str(k)][name])
            for k in COUNTS
        ]
        area = (
            sum(
                (b - a) * (left + right) / 2
                for a, b, left, right in zip(
                    log_cost[:-1], log_cost[1:], curve[:-1], curve[1:], strict=True
                )
            )
            / log_cost[-1]
        )
        table[name] = {
            "area": area,
            "curve": curve,
            "irrelevant": sum(row["exact"] for row in panels["irrelevant"][name]),
            "donor_copy": sum(
                row["donor_copy"] for panel in panels.values() for row in panel[name]
            ),
        }
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("math", "large"), default="math")
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--unary", action="store_true")
    args = parser.parse_args()
    donor_families = ("positive-offset", "negative-offset") if args.unary else DONOR
    recipient_families = ("scaling", "quotient") if args.unary else RECIPIENT
    if not acceptance(
        json.loads(args.qualification.read_text()), args.model, recipient_families
    ):
        print("Recipient did not qualify on held-out rule families.", flush=True)
        return
    torch.set_num_threads(3)
    device = torch.device(args.device)
    started = perf_counter()
    model, tokenizer = load(args.model, device)
    block = model.model.layers[LAYER]
    suite = unary_episodes if args.unary else episodes
    donor = [row for family in donor_families for row in suite(family, 8, 128014, 0)]
    target = [
        row
        for family in recipient_families
        for row in suite(family, 8, 128015, 1 if args.unary else 2)
    ]

    def trace(rows, count, **kwargs):
        return states(
            model,
            tokenizer,
            [render(row, count, **kwargs) for row in rows],
            block,
            device,
        )

    canonical = trace(donor, 1) - trace(donor, 0, irrelevant=True)
    reordered = trace(donor, 1, style="reordered") - trace(
        donor, 0, irrelevant=True, style="reordered"
    )
    paired = (normalize(canonical) + normalize(reordered)) / 2
    rng = torch.Generator().manual_seed(128016)
    signs = (
        torch.arange(len(donor))[torch.randperm(len(donor), generator=rng)] % 2
    ) * 2 - 1
    axes = {
        "matched": gain(paired),
        "single": gain(canonical),
        "random": normalize(torch.randn(canonical.size(-1), generator=rng)),
        "sign-shuffled": gain(paired * signs[:, None]),
    }
    opposite = [
        next(
            i
            for i, d in enumerate(donor)
            if d["rule"] != t["rule"] and d["query"][2][d["rule"]] not in t["query"][2]
        )
        for t in target
    ]
    empty = trace(target, 0)
    ledger = {
        "model": args.model,
        "layer": LAYER,
        "donors": donor,
        "target": target,
        "opposite_donors": [donor[i]["id"] for i in opposite],
        "panels": {},
    }
    for panel in (*COUNTS, "irrelevant"):
        count = 0 if panel == "irrelevant" else panel
        irrelevant = panel == "irrelevant"
        prompts = [render(row, count, irrelevant=irrelevant) for row in target]
        own = trace(target, count, irrelevant=irrelevant) - empty

        def project(x, axis):
            return (x @ axis)[:, None] * axis

        matched = project(own, axes["matched"])
        shifts = {"clean": torch.zeros_like(own), "matched": matched}
        for name in ("single", "random", "sign-shuffled"):
            shifts[name] = norm_match(project(own, axes[name]), matched)
        # An unrelated donor contributes a projected update at the recipient's evidence boundary.
        shifts["opposite-donor"] = norm_match(
            project(paired[opposite], axes["matched"]), matched
        )
        results = {}
        for name in VARIANTS:
            texts = generate(model, tokenizer, prompts, block, device, shifts[name])
            results[name] = []
            for i, (row, text, (_, _, gold)) in enumerate(
                zip(target, texts, prompts, strict=True)
            ):
                guess = prediction(text)
                d = donor[opposite[i]]
                results[name].append(
                    {
                        "id": row["id"],
                        "family": row["family"],
                        "gold": gold,
                        "generated": text,
                        "prediction": guess,
                        "exact": guess == gold,
                        "donor_copy": guess == str(d["query"][2][d["rule"]]),
                        "shift_norm": shifts[name][i].norm().item(),
                    }
                )
        ledger["panels"][str(panel)] = results
        if panel == "irrelevant":
            ledger["metrics"] = summarize(ledger["panels"])
        print(
            panel,
            {name: sum(r["exact"] for r in rows) for name, rows in results.items()},
            flush=True,
        )
        ledger["seconds"] = perf_counter() - started
        (
            OUT
            / f"arithmetic-transfer-{args.model}{'-unary' if args.unary else ''}.json"
        ).write_text(json.dumps(ledger, indent=2) + "\n")


if __name__ == "__main__":
    main()

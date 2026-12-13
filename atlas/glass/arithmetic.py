"""Qualify language-model recipients on executable arithmetic evidence curves."""

import argparse
import json
import re
from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F

from atlas.iteration3.assets import ROOT

from .benchmark import OUT

COUNTS = (0, 1, 2, 4, 8, 16)
# Different formula families share integer answers and a common natural-language interface.
FAMILIES = {
    "weighted-sum": (
        ("a + b", lambda a, b: a + b),
        ("a + 2 * b", lambda a, b: a + 2 * b),
    ),
    "signed-sum": (
        ("a - b", lambda a, b: a - b),
        ("b - a", lambda a, b: b - a),
    ),
    "extrema": (("min(a, b)", min), ("max(a, b)", max)),
    "step-size": (
        ("a + min(a, b)", lambda a, b: a + min(a, b)),
        ("a + max(a, b)", lambda a, b: a + max(a, b)),
    ),
}
UNARY = {
    "positive-offset": (("x + 2", lambda x: x + 2), ("x + 5", lambda x: x + 5)),
    "negative-offset": (("x - 2", lambda x: x - 2), ("x - 5", lambda x: x - 5)),
    "scaling": (("2 * x", lambda x: 2 * x), ("3 * x", lambda x: 3 * x)),
    "quotient": (("x / 2", lambda x: x // 2), ("x / 3", lambda x: x // 3)),
}

MODELS = {
    "small": ROOT / "assets/qwen-calibration",
    "math": ROOT / "assets/qwen-math-base",
    "large": OUT / "upstream/qwen2.5-1.5b",
}


def episodes(family, count, seed, fold=None):
    rng = Random(f"{seed}:{family}")
    functions = [f for _, f in FAMILIES[family]]
    same, different = [], []
    for a in range(21):
        for b in range(21):
            values = tuple(f(a, b) for f in functions)
            (same if values[0] == values[1] else different).append((a, b, values))
    (rng if fold is None else Random(f"arithmetic-partition:{family}")).shuffle(
        different
    )
    first = 0 if fold is None else fold * count
    for i in range(count):
        index = first + i
        block = different[17 * index : 17 * (index + 1)]
        if len(block) < 17:
            raise ValueError("Too many unique cases for this formula family")
        query, *informative = block
        rule = (i + seed) % 2
        yield {
            "id": f"{family}-{seed}-{i}",
            "family": family,
            "rule": rule,
            "query": query,
            "unknowns": rng.sample(same, 17),
            "informative": informative,
        }


def fixtures(count, seed, fold=None):
    return [row for family in FAMILIES for row in episodes(family, count, seed, fold)]


def unary_episodes(family, count, seed, fold):
    # The two folds use disjoint input grids, even for their masked demonstrations.
    rng = Random(f"unary:{family}:{seed}")
    pool = list(range(6, 222, 6)) if family == "quotient" else list(range(6, 60))
    rules = UNARY[family]
    fitted = pool[fold::2]
    queries = rng.sample(fitted, count)
    for i, value in enumerate(queries):
        allowed = [x for x in fitted if x != value]
        rng.shuffle(allowed)
        stream = allowed[:17]
        choice = (i + seed) % 2
        yield {
            "id": f"{family}-{seed}-{i}",
            "family": family,
            "rule": choice,
            "query": (value, 0, tuple(f(value) for _, f in rules)),
            "unary": True,
            "unknowns": [(x, 0, (None, None)) for x in stream],
            "informative": [(x, 0, tuple(f(x) for _, f in rules)) for x in stream[:16]],
        }


def render_unary(row, count, explicit, irrelevant, style):
    choices = [f[0] for f in UNARY[row["family"]]]
    x, _, values = row["query"]
    truth = str(values[row["rule"]])
    if explicit:
        return f"Evaluate {choices[row['rule']]} when x = {x}.\nAnswer:", "", truth
    ordered = choices if int(row["id"].split("-")[-1]) % 4 < 2 else choices[::-1]
    prefix = f"The function f(x) is either {ordered[0]} or {ordered[1]}.\n"
    if irrelevant:
        masked = [*row["unknowns"][:15], row["unknowns"][16]]
        demos = masked
    else:
        demos = [*row["unknowns"][count:16], *row["informative"][:count]]
    for value, _, answers in demos:
        answer = answers[row["rule"]]
        if answer is not None:
            prefix += (
                f"{answer} is f({value}).\n"
                if style == "reordered"
                else f"f({value}) = {answer}\n"
            )
    # Masked outputs provide no training labels. Mention the unseen input in the irrelevant control.
    if irrelevant:
        prefix += f"The value of f({masked[-1][0]}) has not been shown.\n"
    return prefix + "Now", f" f({x}) = ", truth


def render(row, count=0, *, explicit=False, irrelevant=False, style="default"):
    if row.get("unary"):
        return render_unary(row, count, explicit, irrelevant, style)
    formulas = [p[0] for p in FAMILIES[row["family"]]]
    choice = row["rule"]
    a, b, values = row["query"]
    a_query, b_query = a, b
    if explicit:
        intro = f"Calculate {formulas[choice]} for a = {a}, b = {b}.\nAnswer:"
        return intro, "", str(values[choice])
    ordered = formulas if int(row["id"].split("-")[-1]) % 4 < 2 else formulas[::-1]
    prefix = (
        f"A machine always uses exactly one recipe: {ordered[0]} or {ordered[1]}.\n"
        "Infer its recipe from these examples. Return only the integer.\n"
    )
    informative = row["informative"][:count]
    ambiguous = row["unknowns"][: 16 - count]
    evidence = [*ambiguous, *informative]
    if irrelevant:
        evidence = [*row["unknowns"][:15], row["unknowns"][16]]
    if style == "reordered":
        prefix += "".join(
            f"Output {y[choice]} for a={x}, b={z}.\n" for x, z, y in evidence
        )
    else:
        prefix += "".join(f"a={x}, b={z} -> {y[choice]}\n" for x, z, y in evidence)
    return prefix + "Now", f" a={a_query}, b={b_query}.\nAnswer:", str(values[choice])


def load(name, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = MODELS[name]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            dtype=torch.float16 if device.type == "mps" else torch.float32,
        )
        .to(device)
        .eval()
    )
    return model, tokenizer


def prediction(text):
    result = re.match(r"^\s*([+-]?\d+)(?=$|\s|[.!](?!\d))", text)
    return str(int(result[1])) if result else None


@torch.inference_mode()
def score(
    model,
    tokenizer,
    rows,
    device,
    *,
    count=0,
    explicit=False,
    irrelevant=False,
    batch=8,
):
    results = []
    for offset in range(0, len(rows), batch):
        subset = rows[offset : offset + batch]
        prompts = [
            render(r, count, explicit=explicit, irrelevant=irrelevant) for r in subset
        ]
        encoded = tokenizer(
            [prefix + suffix for prefix, suffix, _ in prompts],
            return_tensors="pt",
            padding=True,
        ).to(device)
        ids = model.generate(
            **encoded,
            max_new_tokens=5,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        text = tokenizer.batch_decode(
            ids[:, encoded.input_ids.shape[1] :], skip_special_tokens=True
        )
        for row, generated, (prefix, suffix, gold) in zip(
            subset, text, prompts, strict=True
        ):
            produced = prediction(generated)
            results.append(
                {
                    "id": row["id"],
                    "family": row["family"],
                    "rule": row["rule"],
                    "output": generated,
                    "prediction": produced,
                    "gold": gold,
                    "exact": produced == gold,
                    "valid": produced is not None,
                    "prompt": prefix + suffix,
                }
            )
    return results


def adapt(model, tokenizer, rows, device, updates=32):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(120841)
    adapter = get_peft_model(
        model, LoraConfig(r=8, lora_alpha=16, target_modules=("q_proj", "v_proj"))
    )
    adapter.train()
    params = [p for p in adapter.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00015)
    rng = Random(120842)
    schedule = [(row, True) for row in rows] + [(row, False) for row in rows]
    rng.shuffle(schedule)
    ledger = []
    for row, explicit in schedule[:updates]:
        prefix, suffix, gold = render(
            row, rng.choice((1, 2, 4, 8, 16)), explicit=explicit
        )
        prompt = tokenizer.encode(prefix + suffix, add_special_tokens=False)
        target = tokenizer.encode(" " + gold + "\n", add_special_tokens=False)
        ids = torch.tensor([prompt + target], device=device)
        logits = adapter(input_ids=ids, use_cache=False).logits
        loss = F.cross_entropy(
            logits[0, len(prompt) - 1 : -1].float(), ids[0, len(prompt) :]
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        opt.step()
        ledger.append(
            {
                "id": row["id"],
                "explicit": explicit,
                "loss": loss.item(),
                "tokens": ids.numel(),
            }
        )
    return adapter.eval(), ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", choices=MODELS, default=["small", "math"]
    )
    parser.add_argument("--cases", type=int, default=8)
    parser.add_argument("--seed", type=int, default=120516)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--adapt", action="store_true")
    parser.add_argument("--unary", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    device = torch.device(args.device)

    def suite(seed, train=False):
        if args.unary:
            return [
                r
                for family in UNARY
                for r in unary_episodes(family, args.cases, seed, int(train))
            ]
        return fixtures(args.cases, seed, 1 if train else 2 if args.adapt else None)

    chosen = suite(args.seed)
    report = {"seed": args.seed, "cases_per_family": args.cases, "models": {}}
    suffix = ("-unary" if args.unary else "") + ("-adapt" if args.adapt else "")
    out = OUT / f"arithmetic-qualification-{args.seed}{suffix}.json"
    for name in args.models:
        started = perf_counter()
        model, tokenizer = load(name, device)
        panels = {"explicit": score(model, tokenizer, chosen, device, explicit=True)}
        for count in COUNTS:
            panels[str(count)] = score(model, tokenizer, chosen, device, count=count)
            print(
                name,
                count,
                sum(r["exact"] for r in panels[str(count)]),
                len(chosen),
                flush=True,
            )
        panels["irrelevant"] = score(model, tokenizer, chosen, device, irrelevant=True)
        report["models"][name] = {"panels": panels, "seconds": perf_counter() - started}
        out.write_text(json.dumps(report, indent=2) + "\n")
        print(
            name,
            "explicit",
            sum(r["exact"] for r in panels["explicit"]),
            len(chosen),
            flush=True,
        )
        if args.adapt:
            tuned, fit = adapt(
                model, tokenizer, suite(args.seed + 1, train=True), device
            )
            after = {"explicit": score(tuned, tokenizer, chosen, device, explicit=True)}
            for count in COUNTS:
                after[str(count)] = score(tuned, tokenizer, chosen, device, count=count)
                print(
                    name,
                    "adapted",
                    count,
                    sum(r["exact"] for r in after[str(count)]),
                    len(chosen),
                    flush=True,
                )
            report["models"][name].update(adapted=after, fit=fit)
            tuned.save_pretrained(OUT / f"arithmetic-{name}-{args.seed}-adapter")
            out.write_text(json.dumps(report, indent=2) + "\n")
            del tuned
        del model
        if device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()

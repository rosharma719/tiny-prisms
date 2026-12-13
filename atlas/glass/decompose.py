"""One-token execution, recognition, induction and composition diagnostics for Qwen."""

import argparse
import json
import re
from math import comb
from random import Random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from atlas.stage3 import tasks

from .benchmark import LABELS, OUT, fixed, parse, render, serialize
from .qualify import encode, logits, qwen_checkpoint

DESCRIPTIONS = (
    "follow the link from the current cell",
    "find the cell whose right tag equals the current cell's left tag",
    "take choice1 if rank1 exceeds rank2 and otherwise take choice2",
    "find the cell whose assignment x equals the required x and whose assignment sum modulo 3 equals the required total",
    "transform the current cell using mode 0 clockwise, mode 1 left-right reflection, or mode 2 a half turn",
)
PANELS = (
    "execution",
    "recognition",
    "induction",
    "composition",
    "oracle_rule",
    "oracle_steps",
    "format_control",
)
RULES = tuple((i,) for i in range(tasks.NOVEL))
COMPOSITIONS = tuple(r for r in tasks.patterns("train") if len(r) == 2)


class Prompt:
    def encode(self, text, add_special_tokens=False):
        return text


def coherent(rng, rule, alternatives, name):
    for _ in range(256):
        parts, exact = fixed(rng, rule)
        by_rule = tasks.solutions(
            exact[None], np.asarray(parts[1])[None], alternatives
        )[0]
        matching = (by_rule[:-1] == np.asarray(parts[2][:-1])[:, None]).all(0)
        if matching.sum() == 1:
            return (
                serialize(parts, rule, "diagnostic", name),
                exact,
                parts[1][-1],
                parts[-1],
            )
    raise RuntimeError("Could not isolate the generating rule")


def instruction(rule):
    return " then ".join(DESCRIPTIONS[i] for i in rule)


def examples(count, training):
    rng = np.random.default_rng(283511 if training else 283512)
    rng_order = Random(27721)
    panels = {name: [] for name in PANELS}
    for index in range(count):
        atomic = RULES[index % len(RULES)]
        comp_rules = COMPOSITIONS if training else tasks.HELD_OUT
        composition = comp_rules[index % len(comp_rules)]
        primitive, _, _, _ = coherent(rng, atomic, RULES, f"atomic-{index}")
        composed, table, start, aliases = coherent(
            rng, composition, COMPOSITIONS + tasks.HELD_OUT, f"composition-{index}"
        )
        for name in PANELS:
            row = (
                composed
                if name in ("composition", "oracle_rule", "oracle_steps")
                else primitive
            )
            view = dict(row["views"]["english"])
            if name in ("execution", "oracle_rule", "oracle_steps", "format_control"):
                view["demonstrations"] = []
            if name == "oracle_steps":
                intermediate = int(table[-1, composition[0], start])
                board, _, _ = parse(view["query"], "english")
                view["query"] = render(board, intermediate, aliases, "english")
            content = encode(Prompt(), {"views": {"english": view}}, "english")
            if not view["demonstrations"]:
                content = content.replace("Infer the rule from the examples. ", "", 1)
            target = row["answer"]
            if name == "recognition":
                options = list(range(len(RULES)))
                rng_order.shuffle(options)
                candidate_text = "\n".join(
                    f"{LABELS[i]}. {DESCRIPTIONS[option]}."
                    for i, option in enumerate(options)
                )
                content = content.replace("A through I", "A through E", 1).split(
                    "\n\n"
                )[:-1]
                content = (
                    "\n\n".join(content)
                    + "\n\nWhich rule produced the example answers?\n"
                    + candidate_text
                    + "\nAnswer:"
                )
                target = LABELS[options.index(atomic[0])]
            elif name == "execution":
                content = (
                    "The rule is to "
                    + instruction(atomic)
                    + ". Execute the given rule.\n"
                    + content
                )
            elif name in ("oracle_rule", "oracle_steps"):
                rule = composition if name == "oracle_rule" else composition[-1:]
                content = (
                    "The rule is to "
                    + instruction(rule)
                    + ". Execute the given rule.\n"
                    + content
                )
            elif name == "format_control":
                content = (
                    f"The verified answer is cell {target}. Return that cell's letter.\n"
                    + content
                )
            else:
                glossary = "\n".join(DESCRIPTIONS) + "\n"
                content = (
                    "The available operations have the following meanings.\n"
                    + glossary
                    + content
                )
            panels[name].append(
                {
                    "prompt": content,
                    "answer": target,
                    "id": row["id"],
                    "scenes": row["scene_hashes"],
                }
            )
    return panels


def relabel(row, panel, target):
    old = row["answer"]
    if old == target:
        return row
    swap = {old: target, target: old}
    prompt = row["prompt"]
    if panel == "recognition":
        cue = "\nWhich rule produced the example answers?\n"
        prefix, choices = prompt.rsplit(cue, 1)
        options = [
            swap.get(line[0], line[0]) + line[1:]
            for line in choices.splitlines()[:-1]
        ]
        prompt = prefix + cue + "\n".join(sorted(options)) + "\nAnswer:"
    else:
        prompt = "\n".join(
            re.sub(r"\b[A-I]\b", lambda m: swap.get(m[0], m[0]), line)
            if line.startswith(("Mode ", "Answer: "))
            or re.match(r"^[A-I] [A-I] \d", line)
            else line
            for line in prompt.splitlines()
        )
    return dict(row, prompt=prompt, answer=target)


@torch.inference_mode()
def evaluate(model, tokenizer, indices, panels, device):
    model.eval()
    result = {}
    for panel, rows in panels.items():
        options = LABELS[:5] if panel == "recognition" else LABELS
        answers = []
        for row in rows:
            tokens = tokenizer.encode(row["prompt"], add_special_tokens=False)
            scores = logits(model, [tokens], device, tokenizer.pad_token_id)[0]
            greedy = tokenizer.decode(scores.argmax().item()).strip()
            ranked = options[scores[[indices[x] for x in options]].argmax().item()]
            answers.append(
                {
                    "id": row["id"],
                    "gold": row["answer"],
                    "greedy": greedy,
                    "valid": greedy in tuple(options),
                    "forced": ranked,
                }
            )
        result[panel] = answers
        print("evaluated", panel, len(rows), flush=True)
    return result


def paired(frozen, adapted):
    n = len(frozen)
    a = [r["greedy"] == r["gold"] for r in frozen]
    b = [r["greedy"] == r["gold"] for r in adapted]
    wins = sum(not i and j for i, j in zip(a, b, strict=True))
    losses = sum(i and not j for i, j in zip(a, b, strict=True))
    d = wins + losses
    return {
        "n": n,
        "frozen": sum(a),
        "adapted": sum(b),
        "adapted_only": wins,
        "frozen_only": losses,
        "p": min(1.0, 2 * sum(comb(d, i) for i in range(min(wins, losses) + 1)) / 2**d),
    }


def check_near_format(device, suffix):
    from peft import PeftModel

    prompts = OUT / f"decomposition-prompts{suffix}.json"
    data = json.loads(prompts.read_text())["test"]["format_control"]
    rows = [
        dict(
            row,
            prompt=f"The selected cell is {row['answer']}. Return its letter.\nAnswer:",
        )
        for row in data
    ]
    model, tokenizer, indices = qwen_checkpoint(device)
    panels = {"proximal_format": rows}
    frozen = evaluate(model, tokenizer, indices, panels, device)["proximal_format"]
    adapted_model = PeftModel.from_pretrained(
        model, OUT / f"qwen-decomposition{suffix}-adapter"
    )
    adapted = evaluate(
        adapted_model.get_base_model(), tokenizer, indices, panels, device
    )["proximal_format"]
    result = {"frozen": frozen, "adapted": adapted, "paired": paired(frozen, adapted)}
    (OUT / f"decomposition-format{suffix}.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result["paired"])


def main():
    from peft import LoraConfig, get_peft_model

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=int, default=12)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    p.add_argument("--format-only", action="store_true")
    p.add_argument("--balanced", action="store_true")
    args = p.parse_args()
    if min(args.cases, args.steps) < 1:
        p.error("Use positive case and update counts")
    torch.set_num_threads(3)
    device = torch.device(args.device)
    suffix = "-balanced" if args.balanced else ""
    if args.format_only:
        check_near_format(device, suffix)
        return
    torch.manual_seed(439071)
    started = perf_counter()
    test = examples(args.cases, False)
    fit = examples((args.steps + 3) // 4, True)
    if args.balanced:
        for j, name in enumerate(PANELS[:4]):
            options = LABELS[:5] if name == "recognition" else LABELS
            fit[name] = [
                relabel(row, name, options[(i + 3 * j) % len(options)])
                for i, row in enumerate(fit[name])
            ]
    assert not {
        s for rows in fit.values() for r in rows for s in r["scenes"]
    }.intersection(s for rows in test.values() for r in rows for s in r["scenes"])
    OUT.mkdir(exist_ok=True, parents=True)
    out = OUT / f"decomposition{suffix}.json"
    prompts = {"train": fit, "test": test}
    (OUT / f"decomposition-prompts{suffix}.json").write_text(
        json.dumps(prompts, indent=2) + "\n"
    )
    model, tokenizer, indices = qwen_checkpoint(device)
    report = {"frozen": evaluate(model, tokenizer, indices, test, device)}
    out.write_text(json.dumps(report, indent=2) + "\n")
    adapter = get_peft_model(
        model, LoraConfig(r=8, lora_alpha=16, target_modules=("q_proj", "v_proj"))
    )
    model = adapter.get_base_model()
    parameters = [x for x in model.parameters() if x.requires_grad]
    opt = torch.optim.AdamW(parameters, lr=0.0003)
    order = [
        (name, fit[name][index])
        for index in range(len(fit["execution"]))
        for name in PANELS[:4]
    ]
    Random(67389).shuffle(order)
    history = report["fit"] = []
    model.train()
    for name, row in order[: args.steps]:
        tokens = tokenizer.encode(row["prompt"], add_special_tokens=False)
        scores = logits(model, [tokens], device, tokenizer.pad_token_id)
        loss = F.cross_entropy(
            scores, torch.tensor([indices[row["answer"]]], device=device)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1, error_if_nonfinite=True)
        opt.step()
        history.append(
            {"panel": name, "id": row["id"], "nll": loss.item(), "tokens": len(tokens)}
        )
        if len(history) % 4 == 0:
            out.write_text(json.dumps(report, indent=2) + "\n")
            print("update", len(history), history[-1], flush=True)
    report["adapted"] = evaluate(model, tokenizer, indices, test, device)
    adapter.save_pretrained(OUT / f"qwen-decomposition{suffix}-adapter")
    report["paired_exact"] = {
        k: paired(report["frozen"][k], report["adapted"][k]) for k in test
    }
    report["seconds"] = perf_counter() - started
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(report["paired_exact"])


if __name__ == "__main__":
    main()

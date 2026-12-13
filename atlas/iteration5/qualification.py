"""Evaluate four released language models with shared frozen prompts."""

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from random import Random
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from atlas.iteration3.assets import MANIFEST, ROOT, verify
from atlas.iteration3.text import encode, extract_number

from . import save

MODELS = (
    "qwen-calibration",
    "qwen-math-base",
    "qwen-r1-distill",
    "recurrent-tinyllama",
)
LETTERS = "ABCD"


@dataclass
class Item:
    key: str
    panel: str
    prompt: str
    answer: str
    options: list[str]

    def choice_prompt(self):
        return (
            self.prompt
            + "\n"
            + "\n".join(
                f"{letter}. {answer}"
                for letter, answer in zip(LETTERS, self.options, strict=True)
            )
            + "\nAnswer:"
        )


def numeric(key, panel, task, answer, rng):
    gold = int(answer)
    offsets = [-10, -2, -1, 1, 2, 10]
    options = [answer, *(str(gold + delta) for delta in rng.sample(offsets, 3))]
    rng.shuffle(options)
    return Item(str(key), panel, task, answer, options)


def benchmark():
    from reasoning_gym.arithmetic.chain_sum import ChainSumConfig, ChainSumDataset

    rng = Random(928513)
    items = []
    mlc = (ROOT / "upstream/mlc/data_human/few_shot/val_gold/mini_scan.txt").read_text()
    support, query = mlc.split("*QUERY*")
    examples = "\n".join(
        line for line in support.splitlines() if line.startswith("IN:")
    )
    pairs = [
        line.removeprefix("IN: ").split(" OUT: ")
        for line in query.splitlines()
        if line.startswith("IN:")
    ]
    for i, (command, answer) in enumerate(dict.fromkeys(map(tuple, pairs))):
        symbols = answer.split()
        candidates = {" ".join(symbols[::-1]), " ".join(symbols[1:] + symbols[:1])} - {
            answer
        }
        while len(candidates) < 3:
            wrong = symbols.copy()
            wrong[rng.randrange(len(wrong))] = rng.choice(("1", "2", "3", "DAX"))
            if " ".join(wrong) != answer:
                candidates.add(" ".join(wrong))
        options = [answer, *sorted(candidates)[:3]]
        rng.shuffle(options)
        items.append(
            Item(
                str(i),
                "mlc-mini-scan",
                f"Infer the rules from the examples.\n{examples}\nIN: {command}\nChoose the output.",
                answer,
                options,
            )
        )

    for i, (terms, digits) in enumerate(((2, 1), (4, 2), (6, 3))):
        data = ChainSumDataset(
            ChainSumConfig(
                seed=75961 + i,
                size=8,
                min_terms=terms,
                max_terms=terms,
                min_digits=digits,
                max_digits=digits,
            )
        )
        items.extend(
            numeric(
                j, f"gym-chain-{terms}x{digits}", row["question"], row["answer"], rng
            )
            for j, row in enumerate(data)
        )

    math = [
        json.loads(line)
        for line in (ROOT / "assets/math500/test.jsonl").read_text().splitlines()
    ]
    for level in range(1, 6):
        indices = [
            i
            for i, row in enumerate(math)
            if row["level"] == level
            and re.fullmatch(r"-?\d+", row["answer"])
            and len(row["problem"]) <= 520
        ]
        for i in rng.sample(indices, min(8, len(indices))):
            items.append(
                numeric(
                    i,
                    f"math500-level-{level}",
                    math[i]["problem"],
                    math[i]["answer"],
                    rng,
                )
            )
    return items


def load_model(name, device):
    path = ROOT / "assets" / name
    recurrent = name == "recurrent-tinyllama"
    if recurrent:
        record = MANIFEST["assets"][
            "smcleish/Recurrent-TinyLlama-3T-train-recurrence-8"
        ]
        for file in record["files"]:
            verify(ROOT / "assets" / file["local"], file)
        model = (
            AutoModelForCausalLM.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=True,
                use_safetensors=True,
                torch_dtype=torch.float16 if device.type == "mps" else torch.float32,
            )
            .eval()
            .requires_grad_(False)
            .to(device)
        )
    else:
        from atlas.iteration4.paired import load

        model = load(path, device)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


@torch.inference_mode()
def forced(model, tokenizer, item, device, recurrent):
    prompt = item.choice_prompt()
    options = [encode(tokenizer, f"{prompt} {label}") for label in LETTERS]
    prefix = options[0][:-1]
    if any(tokens[:-1] != prefix for tokens in options):
        raise ValueError("The option labels must differ only in the final token")
    if recurrent:
        prefix = [tokenizer.bos_token_id, *prefix]
    ids = torch.tensor([prefix], device=device)
    kwargs = {"num_steps": 8} if recurrent else {}
    logits = model(input_ids=ids, use_cache=False, **kwargs).logits[0, -1]
    scores = logits.float()[[tokens[-1] for tokens in options]].cpu()
    likelihoods = scores.log_softmax(0)
    answer = item.options[scores.argmax().item()]
    return {
        "answer": answer,
        "exact": answer == item.answer,
        "log_probs": likelihoods.tolist(),
    }


@torch.inference_mode()
def generate(model, tokenizer, item, device, recurrent):
    if item.panel == "mlc-mini-scan":
        prompt = item.prompt.rsplit("\n", 1)[0] + "\nOUT:"
        budget = 24
    else:
        prompt = (
            item.prompt
            + "\nSolve this problem. End with Final answer: and the number.\nSolution:\n"
        )
        budget = 48 if item.panel.startswith("gym") else 384
    prefix = encode(tokenizer, prompt)
    if recurrent:
        prefix = [tokenizer.bos_token_id, *prefix]
    ids = torch.tensor([prefix], device=device)
    kwargs = {"num_steps": 8} if recurrent else {}
    outputs = model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        do_sample=False,
        max_new_tokens=budget,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        **kwargs,
    )
    continuation = outputs[0, ids.shape[1] :]
    text = tokenizer.decode(continuation, skip_special_tokens=True)
    if item.panel == "mlc-mini-scan":
        lines = text.strip().splitlines()
        first = " ".join(lines[0].split()) if lines else ""
        clean = first.rstrip(".")
        value = (
            clean
            if re.fullmatch(r"(?:DAX|[123])(?:\s+(?:DAX|[123]))*", clean)
            else None
        )
    else:
        number = extract_number(text)
        value = str(number) if number is not None else None
    exact = (
        value == item.answer
        if item.panel == "mlc-mini-scan"
        else value is not None and Decimal(value) == Decimal(item.answer)
    )
    return {
        "answer": value,
        "exact": exact,
        "completion": text,
        "cap_reached": len(continuation) == budget,
        "budget": budget,
    }


def run(name, device, generations):
    started = perf_counter()
    model, tokenizer = load_model(name, device)
    ledger = {"model": name, "device": str(device), "rows": []}
    groups = defaultdict(int)
    for item in benchmark():
        seed = 79159 + len(ledger["rows"])
        torch.manual_seed(seed)
        recurrent = name == "recurrent-tinyllama"
        record = dict(
            vars(item), forced=forced(model, tokenizer, item, device, recurrent)
        )
        groups[item.panel] += 1
        ledger["rows"].append(record)
        save(f"qualification-{name}", ledger)
        if groups[item.panel] <= generations:
            torch.manual_seed(seed)
            record["greedy"] = generate(model, tokenizer, item, device, recurrent)
            save(f"qualification-{name}", ledger)
        print(
            name,
            item.panel,
            item.key,
            record["forced"]["exact"],
            record.get("greedy", {}).get("exact"),
            flush=True,
        )
    ledger["seconds"] = perf_counter() - started
    save(f"qualification-{name}", ledger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument(
        "--generations", type=int, default=2, help="Greedy cases per panel"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.model, torch.device(args.device), args.generations)


if __name__ == "__main__":
    main()

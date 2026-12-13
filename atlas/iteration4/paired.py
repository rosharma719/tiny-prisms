"""Calibrate a released math checkpoint pair and ablate its shared-layer update."""

import argparse
import json
import re
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from decimal import Decimal
from random import Random
from time import perf_counter

import pyarrow.parquet as pq
import torch
from safetensors import safe_open
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

from atlas.iteration3.assets import ROOT
from atlas.iteration3.text import encode, extract_number

from .induction import OUT

BASE = ROOT / "assets/qwen-math-base"
DONOR = ROOT / "assets/qwen-r1-distill"
GROUPS = {"early": range(9), "middle": range(9, 19), "late": range(19, 28)}
SEED = 840081
LABELS = "ABCD"


def save(name, ledger):
    OUT.mkdir(exist_ok=True)
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ledger, indent=2) + "\n")
    tmp.replace(path)


def layer(name):
    contents = re.match(r"model\.layers\.(\d+)\.", name)
    return int(contents.group(1)) if contents else None


def weights():
    ledger = {}
    with (
        safe_open(BASE / "model.safetensors", framework="pt") as base,
        safe_open(DONOR / "model.safetensors", framework="pt") as donor,
    ):
        b = set(base.keys())
        d = set(donor.keys())
        ledger["base_only"] = sorted(b - d)
        ledger["donor_only"] = sorted(d - b)
        rows = []
        for key in sorted(b & d):
            if layer(key) is None:
                continue
            left = base.get_tensor(key).float()
            right = donor.get_tensor(key).float()
            if left.shape != right.shape:
                raise ValueError(f"Incompatible tensor {key}")
            dx = right - left
            rows.append(
                {
                    "name": key,
                    "layer": layer(key),
                    "shape": list(left.shape),
                    "base_sq": left.square().sum().item(),
                    "update_sq": dx.square().sum().item(),
                    "count": left.numel(),
                }
            )
        ledger["tensors"] = rows
        groups = defaultdict(lambda: [0, 0, 0])
        for row in rows:
            for k in (
                row["layer"],
                next(k for k, v in GROUPS.items() if row["layer"] in v),
            ):
                val = groups[k]
                for i, name in enumerate(("base_sq", "update_sq", "count")):
                    val[i] += row[name]
        ledger["norms"] = {
            str(k): {"relative_frobenius": (v[1] / v[0]) ** 0.5, "numel": v[2]}
            for k, v in groups.items()
        }
    save("paired-weights.json", ledger)
    return ledger


@dataclass
class Problem:
    key: int
    question: str
    answer: str
    choices: list[str]
    correct: int


def problems(n=24):
    path = ROOT / "assets/gsm8k/main/test-00000-of-00001.parquet"
    dataset = pq.read_table(path).to_pylist()
    rows = []
    for key in Random(SEED).sample(range(len(dataset)), len(dataset)):
        data = dataset[key]
        question = data["question"]
        answer = data["answer"].split("####")[-1].strip().replace(",", "")
        if (
            not re.fullmatch(r"-?\d+", answer)
            or not 2 <= int(answer) <= 50000
            or len(question) > 480
        ):
            continue
        gold = int(answer)
        rng = Random(SEED + key)
        false = []
        operands = re.findall(r"=(-?\d+)>>", data["answer"])
        for v in [
            *map(int, operands),
            gold + 1,
            gold - 1,
            gold + max(2, gold // 10),
            max(0, gold - gold // 10 - 2),
        ]:
            if v != gold and v >= 0 and v not in false:
                false.append(v)
        choices = [str(gold), *[str(x) for x in false[:3]]]
        rng.shuffle(choices)
        rows.append(Problem(key, question, answer, choices, choices.index(str(gold))))
        if len(rows) == n:
            break
    return rows


def load(path, device):
    return (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.float16 if device.type == "mps" else torch.float32,
        )
        .eval()
        .requires_grad_(False)
        .to(device)
    )


def option_prompt(r):
    return (
        f"Choose the correct answer.\nQuestion: {r.question}\n"
        + "".join(
            f"{letter}. {choice}\n"
            for letter, choice in zip(LABELS, r.choices, strict=True)
        )
        + "Answer:"
    )


@torch.inference_mode()
def rank(model, tokenizer, rows, device):
    enc = [encode(tokenizer, option_prompt(x)) for x in rows]
    ids = [encode(tokenizer, " " + letter) for letter in LABELS]
    if any(len(x) != 1 for x in ids):
        raise ValueError(f"Unexpected forced-choice label tokenization: {ids}")
    options = [x[0] for x in ids]
    out = []
    for start in range(0, len(rows), 8):
        block = enc[start : start + 8]
        padded = pad_sequence(
            [torch.tensor(seq) for seq in block],
            batch_first=True,
            padding_value=tokenizer.pad_token_id,
        ).to(device)
        widths = torch.tensor([len(seq) for seq in block], device=device)
        mask = torch.arange(padded.shape[1], device=device)[None] < widths[:, None]
        hidden = model.model(
            input_ids=padded, attention_mask=mask, use_cache=False
        ).last_hidden_state
        logits = model.lm_head(
            hidden[torch.arange(len(block), device=device), widths - 1]
        ).float()
        scores = logits[:, options].log_softmax(dim=-1).cpu()
        for r, score in zip(rows[start : start + 8], scores, strict=True):
            pick = score.argmax().item()
            out.append(
                {
                    "key": r.key,
                    "exact": pick == r.correct,
                    "pick": pick,
                    "nll": -score[r.correct].item(),
                    "margin": (
                        score[r.correct]
                        - torch.cat([score[: r.correct], score[r.correct + 1 :]]).max()
                    ).item(),
                }
            )
    return out


@torch.inference_mode()
def greedy(model, tokenizer, rows, device, max_new=224):
    enc = [
        torch.tensor(
            encode(
                tokenizer,
                "Solve the problem. End with Final answer: followed by the number.\n"
                f"Problem: {r.question}\nSolution:\n",
            )
        )
        for r in rows
    ]
    padded = pad_sequence(
        enc, batch_first=True, padding_side="left", padding_value=tokenizer.pad_token_id
    ).to(device)
    width = torch.tensor([len(x) for x in enc], device=device)
    mask = (
        torch.arange(padded.shape[1], device=device)[None]
        >= padded.size(1) - width[:, None]
    )
    generated = model.generate(
        input_ids=padded,
        attention_mask=mask,
        max_new_tokens=max_new,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    texts = tokenizer.batch_decode(
        generated[:, padded.shape[1] :], skip_special_tokens=True
    )
    rows_out = []
    for r, text in zip(rows, texts, strict=True):
        number = extract_number(text)
        rows_out.append(
            {
                "key": r.key,
                "exact": number == Decimal(r.answer),
                "parsed": number is not None,
                "completion": text,
            }
        )
    return rows_out


def math_check(device, count):
    """Independent integer-answer panel using a larger generation budget."""
    source = [
        json.loads(line)
        for line in (ROOT / "assets/math500/test.jsonl").read_text().splitlines()
    ]
    picked = []
    for i in Random(SEED + 17).sample(range(len(source)), len(source)):
        row = source[i]
        answer = row["answer"].strip()
        if (
            re.fullmatch(r"-?\d+", answer)
            and len(row["problem"]) <= 520
            and row["level"] in (3, 4, 5)
        ):
            picked.append(Problem(i, row["problem"], answer, [], 0))
        if len(picked) == count:
            break
    if len(picked) != count:
        raise ValueError(f"Expected {count} integer-answer tasks")
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    records = {}
    start = perf_counter()
    for name, path in (("base", BASE), ("reasoning", DONOR)):
        model = load(path, device)
        rows = []
        for i in range(0, len(picked), 4):
            rows += greedy(model, tokenizer, picked[i : i + 4], device, max_new=576)
            print(name, len(rows), sum(x["exact"] for x in rows), flush=True)
        records[name] = rows
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
    save(
        "paired-math500.json",
        {
            "rows": records,
            "seconds": perf_counter() - start,
            "max_new_tokens": 576,
            "summary": donor_summary(records),
        },
    )


def donor_summary(records):
    return {
        key: {
            "total": len(val),
            "exact": sum(x["exact"] for x in val),
            "parseable": sum(x["parsed"] for x in val),
        }
        for key, val in records.items()
    }


@contextmanager
def restore_weights(model, keys, intervention="revert", scale=0.0):
    with (
        torch.no_grad(),
        safe_open(BASE / "model.safetensors", framework="pt") as mybase,
        safe_open(DONOR / "model.safetensors", framework="pt") as trained,
    ):
        try:
            for name in keys:
                weight = model.get_parameter(name)
                left = mybase.get_tensor(name)
                if intervention == "interpolate":
                    left = torch.lerp(
                        left.float(), trained.get_tensor(name).float(), scale
                    )
                weight.copy_(left)
            yield
        finally:
            for name in keys:
                model.get_parameter(name).copy_(trained.get_tensor(name))


def behavior(device, run_ablations, generate_count):
    rows = problems()
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    donor_tokenizer = AutoTokenizer.from_pretrained(DONOR, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if any(
        encode(tokenizer, option_prompt(x)) != encode(donor_tokenizer, option_prompt(x))
        for x in rows
    ):
        raise ValueError("The two tokenizers disagree on the paired prompts")
    started = perf_counter()
    scores = {}
    for condition, path in (("base", BASE), ("reasoning", DONOR)):
        model = load(path, device)
        scores[condition] = {
            "ranking": rank(model, tokenizer, rows, device),
            "greedy": greedy(model, tokenizer, rows[:generate_count], device)
            if generate_count
            else [],
        }
        print(
            condition,
            sum(x["exact"] for x in scores[condition]["ranking"]),
            sum(x["exact"] for x in scores[condition]["greedy"]),
            flush=True,
        )
        if condition == "base":
            del model
            if device.type == "mps":
                torch.mps.empty_cache()
    keys = [k for k, _ in model.named_parameters() if layer(k) is not None]
    for region, span in GROUPS.items():
        if not run_ablations:
            break
        with restore_weights(model, [k for k in keys if layer(k) in span]):
            scores[f"revert_{region}"] = {
                "ranking": rank(model, tokenizer, rows, device)
            }
        print(
            region,
            sum(x["exact"] for x in scores[f"revert_{region}"]["ranking"]),
            flush=True,
        )
    if run_ablations:
        chosen = min(
            GROUPS,
            key=lambda region: sum(
                x["exact"] for x in scores[f"revert_{region}"]["ranking"]
            ),
        )
        with restore_weights(
            model, [k for k in keys if layer(k) in GROUPS[chosen]], "interpolate", 0.5
        ):
            scores[f"half_update_{chosen}"] = {
                "ranking": rank(model, tokenizer, rows, device)
            }
    save(
        "paired-behavior.json",
        {
            "scores": scores,
            "problems": [asdict(x) for x in rows],
            "device": str(device),
            "seconds": perf_counter() - started,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["weights", "behavior", "math500"])
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    p.add_argument("--greedy", type=int, default=4)
    p.add_argument("--no-ablation", action="store_true")
    p.add_argument("--count", type=int, default=12)
    args = p.parse_args()
    torch.set_num_threads(3)
    if args.mode == "weights":
        weights()
    elif args.mode == "math500":
        math_check(torch.device(args.device), args.count)
    else:
        behavior(torch.device(args.device), not args.no_ablation, args.greedy)


if __name__ == "__main__":
    main()

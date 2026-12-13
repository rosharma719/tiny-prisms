"""Measure paired open-answer math accuracy against actual decoding cost."""

import argparse
import json
import re
from contextlib import closing
from decimal import Decimal
from random import Random
from statistics import mean
from time import perf_counter

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, StoppingCriteria

from atlas.iteration3.text import encode, extract_number
from atlas.iteration4.paired import BASE, DONOR, load

from . import OUT, save

BUDGETS = (512, 2048, 8192)
EXPLICIT = re.compile(
    r"\\boxed\s*\{\s*(-?[\d,]+(?:\.\d+)?)\s*\}|final answer\s*(?:is|:)\s*\$?(-?[\d,]+(?:\.\d+)?)(?:[ \t]*[.\n]|[ \t]*$)",
    re.IGNORECASE,
)
CHECK_INTERVAL = 16


def answer(text, think, ended=False):
    if think:
        if "</think>" not in text:
            return None
        text = text.rsplit("</think>", 1)[-1]
    matches = list(EXPLICIT.finditer(text))
    if matches:
        match = matches[0]
        # Require a completed numeric field in a live trace.
        if (
            match.group(1)
            or ended
            or match.end() < len(text)
            or text.endswith((".", "\n"))
        ):
            return Decimal((match.group(1) or match.group(2)).replace(",", ""))
    return extract_number(text) if ended else None


class FinalAnswer(StoppingCriteria):
    def __init__(self, tokenizer, width, count, think, device):
        self.tokenizer = tokenizer
        self.width = width
        self.think = think
        self.finished = torch.zeros(count, dtype=torch.bool, device=device)
        self.stops = {}

    def __call__(self, input_ids, scores, **kwargs):
        generated = input_ids.shape[1] - self.width
        if generated % CHECK_INTERVAL == 0:
            texts = self.tokenizer.batch_decode(
                input_ids[:, self.width :], skip_special_tokens=False
            )
            for i, text in enumerate(texts):
                if i not in self.stops and answer(text, self.think) is not None:
                    self.stops[i] = generated
                    self.finished[i] = True
        return self.finished


def tasks(ledger):
    rng = Random(620819)
    result = []
    for panel, rows in ledger["panels"].items():
        count = 3 if panel == "gsm8k" else 1
        result.extend(dict(row, panel=panel) for row in rng.sample(rows, count))
    return result


def prompt(tokenizer, row, think):
    instruction = (
        f"Solve the problem. Put the final number in \\boxed{{}}.\n\n{row['question']}"
    )
    if think:
        messages = [{"role": "user", "content": instruction}]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if not formatted.rstrip().endswith("<think>"):
            formatted += "<think>\n"
        return encode(tokenizer, formatted)
    return encode(tokenizer, instruction + "\n\nSolution:\n")


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()


def block(model, tokenizer, rows, device, think):
    encoding = [torch.tensor(prompt(tokenizer, row, think)) for row in rows]
    ids = pad_sequence(
        encoding,
        batch_first=True,
        padding_side="left",
        padding_value=tokenizer.pad_token_id,
    ).to(device)
    width = ids.shape[1]
    mask = (
        torch.arange(width, device=device)[None]
        >= width - torch.tensor([len(x) for x in encoding], device=device)[:, None]
    )
    limit = min(BUDGETS[-1], model.config.max_position_embeddings - width)
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [tokenizer.eos_token_id])
    stopper = FinalAnswer(tokenizer, width, len(rows), think, device)
    sync(device)
    start = perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            input_ids=ids,
            attention_mask=mask.long(),
            max_new_tokens=limit,
            do_sample=False,
            use_cache=True,
            stopping_criteria=[stopper],
            eos_token_id=eos,
            pad_token_id=tokenizer.pad_token_id,
        )
    sync(device)
    seconds = perf_counter() - start
    tokens = generated[:, width:].tolist()
    results = []
    for i, (row, sequence) in enumerate(zip(rows, tokens, strict=True)):
        end = next((j + 1 for j, token in enumerate(sequence) if token in eos), None)
        usable = min(
            len(sequence), end or len(sequence), stopper.stops.get(i, len(sequence))
        )
        tokens_at = {}
        for budget in BUDGETS:
            observed = min(usable, budget)
            ended = end is not None and end <= observed
            available = budget <= limit or usable < limit
            value = answer(
                tokenizer.decode(sequence[:observed], skip_special_tokens=False),
                think,
                ended,
            )
            tokens_at[budget] = {
                "tokens": observed,
                "answer": str(value) if value is not None else None,
                "exact": value == Decimal(row["answer"]),
                "observed": available,
            }
        results.append(
            {
                "panel": row["panel"],
                "key": row["key"],
                "prompt_tokens": len(encoding[i]),
                "context_limit": model.config.max_position_embeddings,
                "cap": limit,
                "actual_tokens": usable,
                "stop": "eos"
                if end and end <= usable
                else "valid_answer"
                if i in stopper.stops
                else "cap",
                "text": tokenizer.decode(sequence[:usable], skip_special_tokens=False),
                "budgets": tokens_at,
            }
        )
    return results, {
        "seconds": seconds,
        "padded_prompt_tokens": width * len(rows),
        "decode_token_slots": len(tokens[0]) * len(rows),
        "rows": [(r["panel"], r["key"]) for r in rows],
    }


def mlx_case(model, tokenizer, row, think, context_limit):
    from mlx_lm import stream_generate

    prompt_ids = prompt(tokenizer, row, think)
    limit = min(BUDGETS[-1], context_limit - len(prompt_ids))
    sequence = []
    started = perf_counter()
    stop = "cap"
    with closing(
        stream_generate(model, tokenizer, prompt_ids, max_tokens=limit)
    ) as generator:
        for response in generator:
            sequence.append(response.token)
            if response.finish_reason == "stop":
                stop = "eos"
                break
            if len(sequence) % CHECK_INTERVAL == 0:
                text = tokenizer.decode(sequence, skip_special_tokens=False)
                if answer(text, think) is not None:
                    stop = "valid_answer"
                    break
    seconds = perf_counter() - started
    budget_results = {}
    for cap in BUDGETS:
        observed = min(cap, len(sequence))
        ended = stop == "eos" and observed == len(sequence)
        value = answer(
            tokenizer.decode(
                sequence[: observed - int(ended)], skip_special_tokens=False
            ),
            think,
            ended,
        )
        budget_results[cap] = {
            "tokens": observed,
            "answer": str(value) if value is not None else None,
            "exact": value == Decimal(row["answer"]),
            "observed": cap <= limit or stop != "cap",
        }
    result = {
        "panel": row["panel"],
        "key": row["key"],
        "prompt_tokens": len(prompt_ids),
        "context_limit": context_limit,
        "cap": limit,
        "actual_tokens": len(sequence),
        "stop": stop,
        "text": tokenizer.decode(sequence, skip_special_tokens=False),
        "budgets": budget_results,
    }
    timing = {
        "seconds": seconds,
        "padded_prompt_tokens": len(prompt_ids),
        "decode_token_slots": len(sequence),
        "rows": [(row["panel"], row["key"])],
    }
    return [result], timing


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="mps", choices=("mps", "cpu"))
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--backend", default="torch", choices=("torch", "mlx"))
    args = p.parse_args()
    torch.set_num_threads(3)
    device = torch.device(args.device)
    qwen = json.loads((OUT / "qwen.json").read_text())
    rows = tasks(qwen)
    mlx = args.backend == "mlx"
    ledger_name = "inference-budget-mlx" if mlx else "inference-budget"
    record = {
        "device": "mlx-metal" if mlx else str(device),
        "budgets": BUDGETS,
        "cases": rows,
        "models": {},
    }
    for name, path in (("distill", DONOR), ("base", BASE)):
        if mlx:
            from mlx_lm import load as mlx_load

            model, tokenizer, config = mlx_load(str(path), return_config=True)
            context_limit = config["max_position_embeddings"]
        else:
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = load(path, device)
        result = record["models"][name] = {"rows": [], "batches": []}
        batch_size = 1 if mlx else args.batch
        for i in range(0, len(rows), batch_size):
            if mlx:
                batch, timing = mlx_case(
                    model, tokenizer, rows[i], name == "distill", context_limit
                )
            else:
                batch, timing = block(
                    model,
                    tokenizer,
                    rows[i : i + batch_size],
                    device,
                    name == "distill",
                )
            result["rows"].extend(batch)
            result["batches"].append(timing)
            save(ledger_name, record)
            print(
                name,
                [(r["panel"], r["actual_tokens"], r["stop"]) for r in batch],
                timing,
                flush=True,
            )
        result["curve"] = {}
        for budget in BUDGETS:
            observations = [row["budgets"][budget] for row in result["rows"]]
            eligible = [r for r in observations if r["observed"]]
            result["curve"][budget] = {
                "exact": sum(r["exact"] for r in eligible),
                "n": len(eligible),
                "parsed": sum(r["answer"] is not None for r in eligible),
                "mean_actual_tokens": mean(r["tokens"] for r in observations),
                "n_at_native_context_limit": len(observations) - len(eligible),
            }
        save(ledger_name, record)
        del model
        if mlx:
            import mlx.core as mx

            mx.clear_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()

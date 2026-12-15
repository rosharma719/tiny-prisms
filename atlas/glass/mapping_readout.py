"""Validate textual mapping competence before interpreting latent transfer failures."""

import argparse
import json
from pathlib import Path
from random import Random

import torch

from atlas.glass.mapping_oracle import Recipient, SYMBOLS, encode


def forms(recipient, source, mapping, order):
    symbol = SYMBOLS[source]
    arrows = ", ".join(f"{SYMBOLS[j]} -> {SYMBOLS[mapping[j]]}" for j in order)
    lines = "\n".join(f"{SYMBOLS[j]}: {SYMBOLS[mapping[j]]}" for j in order)
    dictionary = json.dumps({SYMBOLS[j]: SYMBOLS[mapping[j]] for j in order})
    query = f"Look up the key {symbol} in this dictionary: {dictionary}. Reply with only its single uppercase letter value."
    chat = recipient.tokenizer.apply_chat_template(
        [{"role": "user", "content": query}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return {
        "original": f"Apply G to {symbol}. G: {arrows}. Result:",
        "table": f"Read the value that follows the requested key.\n{lines}\nKey: {symbol}\nValue:",
        "dictionary": f"{dictionary}\nThe value of key {symbol} is",
        "continued-example": (
            '{"Q": "X", "R": "S"}\nKey: R\nValue: S\n\n'
            f"{dictionary}\nKey: {symbol}\nValue:"
        ),
        "chat": chat,
        "chat-answer-prefix": chat + "Answer:",
    }


def run(args):
    torch.set_num_threads(args.threads)
    recipient = Recipient(args.model, args.device, args.offline)
    controls = {"model": args.model, "evaluation": {}}
    for seed in args.seeds:
        rng = Random(seed)
        panels = {}
        for index in range(args.examples):
            mapping = rng.sample(range(len(SYMBOLS)), len(SYMBOLS))
            source = index % len(SYMBOLS)
            for name, prompt in forms(recipient, source, mapping, rng.sample(range(len(SYMBOLS)), len(SYMBOLS))).items():
                panels.setdefault(name, []).append((prompt, mapping[source], None, None))
        result = controls["evaluation"].setdefault(seed, {})
        for style, rows in panels.items():
            result[style] = {}
            for format_name, prefix in (("without-space", ""), ("with-space", " ")):
                alternatives = [recipient.tokenizer.encode(prefix + symbol, add_special_tokens=False)
                                for symbol in SYMBOLS]
                if any(len(x) != 1 for x in alternatives):
                    continue
                recipient.choices = torch.tensor([x[0] for x in alternatives], device=args.device)
                result[style][format_name] = recipient.evaluate(encode(recipient.tokenizer, rows, args.device))
            args.out.parent.mkdir(parents=True, exist_ok=True)
            temp = args.out.with_suffix(".tmp")
            temp.write_text(json.dumps(controls, indent=2) + "\n")
            temp.replace(args.out)
            print(seed, style, {k: v["correct"] for k, v in result[style].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--examples", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[6201, 6202])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

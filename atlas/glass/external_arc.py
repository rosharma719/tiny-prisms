"""Verified RE-ARC episodes and a laptop MARC-style adaptation diagnostic."""

import argparse
import json
import random
import signal
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from atlas.iteration3.assets import ROOT
from atlas.iteration3.provenance import grid_area, rearc_cohort
from atlas.iteration3.transfer_data import valid

from .benchmark import OUT


def generate(count):
    sys.path.insert(0, str(ROOT / "upstream/re-arc"))
    import generators
    import verifiers

    def timeout(_sig, _frame):
        raise TimeoutError("RE-ARC generator timed out")

    tasks, metadata = rearc_cohort(9)
    episodes, omitted = {}, {}
    old_handler = signal.signal(signal.SIGALRM, timeout)
    try:
        for family, row in metadata.items():
            if sum(t["exposure"] == row["group"] for t in episodes.values()) == count:
                continue
            generator = getattr(generators, f"generate_{family}")
            verifier = getattr(verifiers, f"verify_{family}")
            accepted = {}
            previous = {
                tuple(map(tuple, p["input"]))
                for p in tasks[family]["train"] + tasks[family]["test"]
            }
            seed = f"glass-external-682512-{family}"
            random.seed(seed)
            try:
                signal.alarm(4)
                for _ in range(100):
                    pair = generator(0, 0.35)
                    signature = tuple(map(tuple, pair["input"]))
                    if (
                        signature not in previous
                        and max(map(grid_area, pair.values())) <= 64
                        and verifier(signature) == pair["output"]
                    ):
                        accepted.setdefault(signature, pair)
                        if len(accepted) == 5:
                            break
            except (
                TimeoutError,
                ValueError,
                IndexError,
                TypeError,
                StopIteration,
            ) as exc:
                omitted[family] = type(exc).__name__
            finally:
                signal.alarm(0)
            if len(accepted) != 5:
                omitted.setdefault(family, "insufficient verified short pairs")
                continue
            *demos, query = accepted.values()
            episode = {
                "family": family,
                "train": demos,
                "test": [query],
                "exposure": row["group"],
                "seed": seed,
            }
            if not valid(episode):
                raise RuntimeError(f"Invalid RE-ARC episode for {family}")
            episodes[family] = episode
    finally:
        signal.signal(signal.SIGALRM, old_handler)
    if len(episodes) != 2 * count:
        raise RuntimeError(f"Only {len(episodes)} RE-ARC episodes qualified: {omitted}")
    return episodes, omitted


def marclib_examples(test, augmented):
    from arclib.arc import Example, Task
    from arclib.augmenters import Flip, PermuteColors, Rotate, Transpose

    def convert(pair):
        return Example(np.array(pair["input"]), np.array(pair["output"]))

    def pack(example):
        return {"input": example.input.tolist(), "output": example.output.tolist()}

    views = [Rotate(90), Rotate(180), Flip(0), Transpose(), PermuteColors()]
    rng = np.random.RandomState(984011)
    demos = [convert(p) for p in test["train"]]
    query_input = np.asarray(test["test"][0]["input"])
    examples = []
    for i, pseudo_query in enumerate(demos):
        task = Task(
            name="",
            train_examples=demos[:i] + demos[i + 1 :],
            test_example=pseudo_query,
        )
        for one in [task] + (
            [
                v.apply_to_task(task, to_input=True, to_output=True, rng=rng)
                for v in views
            ]
            if augmented
            else []
        ):
            if any(
                np.array_equal(example.input, query_input)
                for example in (*one.train_examples, one.test_example)
            ):
                continue
            examples.append(
                {
                    "family": test["family"],
                    "train": [pack(p) for p in one.train_examples],
                    "test": [pack(one.test_example)],
                }
            )
    return examples


def recipient(tasks, device, steps):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    from atlas.iteration3.recipient import (
        PATH,
        arc_example,
        create_model,
        evaluate,
        model_batch,
    )
    from atlas.iteration3.recipient_diagnosis import MAX_NEW, greedy

    sys.path.insert(0, str(OUT / "upstream/marc"))
    tokenizer = AutoTokenizer.from_pretrained(PATH, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    rows = {}
    for family, task in tasks.items():
        test = [arc_example(tokenizer, family, task, 4, "re-arc")]
        if len(test[0].answer) > MAX_NEW:
            raise RuntimeError(f"Query answer exceeds the decoding budget for {family}")
        for mode in ("frozen", "leave-one-out", "marc-views"):
            started = perf_counter()
            torch.manual_seed(591521)
            base = create_model(device)
            tokens = 0
            if mode != "frozen":
                adapted = get_peft_model(
                    base,
                    LoraConfig(r=4, lora_alpha=8, target_modules=("q_proj", "v_proj")),
                )
                base = adapted.get_base_model()
                optimizer = torch.optim.AdamW(
                    [p for p in base.parameters() if p.requires_grad], lr=0.001
                )
                views = marclib_examples(task, mode == "marc-views")
                fit = [
                    arc_example(tokenizer, family, row, 3, "re-arc") for row in views
                ]
                order = random.Random(190021).sample(range(len(fit)), len(fit))
                for step in range(steps):
                    sample = fit[order[step % len(order)]]
                    logits, _ = model_batch(
                        base, [sample], device, tokenizer.pad_token_id
                    )
                    loss = F.cross_entropy(
                        logits, torch.tensor(sample.answer, device=device)
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    tokens += len(sample.answer) + len(sample.prompt)
            base.eval()
            score = greedy(base, tokenizer, test, device)[0]
            score["teacher_forced"] = evaluate(
                base, test, device, tokenizer.pad_token_id, None
            )[0]
            score["steps"] = 0 if mode == "frozen" else steps
            score["train_tokens"] = tokens
            score["seconds"] = perf_counter() - started
            rows.setdefault(family, {})[mode] = score
            print(
                family,
                mode,
                score["exact"],
                score["valid"],
                score["teacher_forced"]["nll"],
                flush=True,
            )
            if mode != "frozen":
                del adapted, optimizer
            del base
            if device.type == "mps":
                torch.mps.empty_cache()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("generate", "recipient", "trm"))
    parser.add_argument("--families-per-stratum", type=int, default=3)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    if min(args.families_per_stratum, args.steps) < 1:
        parser.error("Use positive family and update counts")
    torch.set_num_threads(3)
    device = torch.device(args.device)
    ledger = OUT / "rearc-external-episodes.json"
    if args.mode == "generate":
        episodes, omitted = generate(args.families_per_stratum)
        ledger.write_text(
            json.dumps({"episodes": episodes, "omitted": omitted}, indent=2) + "\n"
        )
        print("RE-ARC", {k: t["exposure"] for k, t in episodes.items()}, flush=True)
        return
    tasks = json.loads(ledger.read_text())["episodes"]
    started = perf_counter()
    if args.mode == "trm":
        from atlas.iteration3.donors import load_trm, run_trm

        rows = run_trm(load_trm(device), tasks, (1, 4), device)
    else:
        rows = recipient(tasks, device, args.steps)
    (OUT / f"rearc-external-{args.mode}.json").write_text(
        json.dumps({"rows": rows, "seconds": perf_counter() - started}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()

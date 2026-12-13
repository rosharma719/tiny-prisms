"""Measure memorization, format, recognition, and generalization in pretrained LMs."""

import argparse
from dataclasses import replace
import json
from random import Random
import re
from time import perf_counter

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

from .adaptation import LORA_TARGETS
from .assets import ROOT
from .provenance import grid_area
from .recipient import arc_example, encode, evaluate, grid_text, model_batch, references
from .transfer_data import OUT, write_json

SEED = 61921
UNSEEN_FAMILIES = 12
MAX_NEW = 80


def cohorts(tokenizer):
    fit_episodes = dict(list(json.loads((OUT / "adaptation.json").read_text()).items())[:32])
    fit = [arc_example(tokenizer, key, episode, len(episode["train"]), "fit")
           for key, episode in fit_episodes.items()]
    cases = {}
    adapted_families = {ep["family"] for ep in fit_episodes.values()}
    for family in sorted(adapted_families):
        path = ROOT / f"upstream/arc-agi-2/data/training/{family}.json"
        task = json.loads(path.read_text())
        cases[f"familiar-{family}"] = dict(family=family, train=task["train"][:3], test=task["test"][:1])
    screened = json.loads((OUT / "arc-mini-screened.json").read_text())
    selected = set()
    for key, episode in screened.items():
        if episode["family"] in selected or grid_area(episode["test"][0]["output"]) > 64:
            continue
        prompt = episode["train"] + episode["test"]
        if sum(grid_area(p["input"]) + grid_area(p["output"]) for p in prompt) > 700:
            continue
        cases[f"unseen-{key}"] = episode
        selected.add(episode["family"])
        if len(selected) == UNSEEN_FAMILIES:
            break
    if len(fit) != 32 or len(adapted_families) != 16 or len(selected) != UNSEEN_FAMILIES:
        raise ValueError("Unexpected diagnosis split size")
    examples = [arc_example(tokenizer, key, task, len(task["train"]), key.split("-")[0])
                for key, task in cases.items()]
    cross_domain = [ex for ex in references(tokenizer, fit_episodes) if ex.domain == "mlc"]
    return fit, examples + cross_domain, cases


def options(task, seed):
    """One gold grid and three plausible edits of the same dimensions."""
    pair = task["test"][0]
    gold = pair["output"]
    colors = sorted({v for row in gold for v in row})
    rng = Random(seed)
    guesses = {}
    truth = grid_text(gold)

    def offer(grid):
        rendered = grid_text(grid)
        if rendered != truth:
            guesses.setdefault(rendered, None)

    baseline = pair["input"]
    if (len(baseline), len(baseline[0])) == (len(gold), len(gold[0])):
        offer(baseline)
    if len(colors) >= 2:
        a, b = rng.sample(colors, 2)
        offer([[b if v == a else a if v == b else v for v in row] for row in gold])
    offer([row[::-1] for row in gold])
    offer(gold[::-1])
    background = max(range(10), key=lambda v: sum(row.count(v) for row in gold))
    for r, c in rng.sample([(r, c) for r, row in enumerate(gold) for c in range(len(row))],
                           len(gold) * len(gold[0])):
        for color in (background, *((gold[r][c]+i) % 10 for i in range(1, 5))):
            altered = [row.copy() for row in gold]
            altered[r][c] = color
            offer(altered)
        if len(guesses) >= 3:
            break
    candidates = [truth, *list(guesses)[:3]]
    if len(candidates) != 4:
        raise AssertionError("Could not generate three unique distractors")
    return [grid + ";" for grid in candidates]


@torch.inference_mode()
def recognize(model, tokenizer, dataset, cases, device):
    rows = []
    for ex in (example for example in dataset if example.key in cases):
        variants = [replace(ex, answer=encode(tokenizer, x)) for x in options(cases[ex.key], ex.key)]
        logits, _ = model_batch(model, variants, device, tokenizer.pad_token_id)
        nll = [F.cross_entropy(head, torch.tensor(item.answer, device=device)).item()
               for head, item in zip(logits.split([len(x.answer) for x in variants]), variants, strict=True)]
        # Conservatively count ties against the gold.
        rows.append(dict(key=ex.key, domain=ex.domain, exact=nll[0] < min(nll[1:]),
                         gold_nll=nll[0], margin=min(nll[1:])-nll[0]))
    return rows


def parse_grid(answer):
    prefix, sep, _ = answer.partition(";")
    if not sep or not re.fullmatch(r"[0-9]+(?:\|[0-9]+)*", prefix.strip()):
        return None
    rows = prefix.strip().split("|")
    if len({len(row) for row in rows}) != 1:
        return None
    return prefix.strip()


@torch.inference_mode()
def greedy(model, tokenizer, examples, device):
    tokenizer.padding_side = "left"
    rows = []
    for offset in range(0, len(examples), 4):
        batch = examples[offset:offset+4]
        padded = pad_sequence([torch.tensor(x.prompt) for x in batch], batch_first=True,
                              padding_value=tokenizer.pad_token_id, padding_side="left").to(device)
        lengths = torch.tensor([len(x.prompt) for x in batch], device=device)
        mask = torch.arange(padded.shape[1], device=device)[None, :] >= padded.shape[1] - lengths[:, None]
        end = encode(tokenizer, ";")
        stop = [tokenizer.eos_token_id] + (end if len(end) == 1 else [])
        outputs = model.generate(input_ids=padded, attention_mask=mask, max_new_tokens=MAX_NEW,
                                 eos_token_id=stop, pad_token_id=tokenizer.pad_token_id, do_sample=False)
        texts = tokenizer.batch_decode(outputs[:, padded.shape[1]:], skip_special_tokens=True)
        for ex, answer in zip(batch, texts, strict=True):
            gold = tokenizer.decode(ex.answer, skip_special_tokens=True)
            guessed = parse_grid(answer)
            rows.append(dict(key=ex.key, domain=ex.domain, exact=guessed is not None and guessed == parse_grid(gold),
                             valid=guessed is not None, generated=answer, missing_terminator=";" not in answer))
    return rows


def summarize(rows):
    groups = {}
    for domain in sorted({r["domain"] for r in rows}):
        subset = [r for r in rows if r["domain"] == domain]
        item = dict(exact=sum(r["exact"] for r in subset), total=len(subset))
        for field in ("nll", "margin", "token_accuracy", "valid", "terminator_correct"):
            if field in subset[0]:
                item[field] = sum(r[field] for r in subset) / len(subset)
        groups[domain] = item
    return groups


def diagnose(base, generator, tokenizer, fit, heldout, cases, device, mini=False):
    data = fit + heldout
    readouts = evaluate(base, data, device, tokenizer.pad_token_id, None)
    choices = recognize(base, tokenizer, heldout, cases, device)
    quick = [ex for domain in ("fit", "familiar", "unseen")
             for ex in [x for x in data if x.domain == domain][:2 if mini else 8]]
    generated = greedy(generator, tokenizer, quick, device)
    return dict(scored=readouts, recognition=choices, generation=generated,
                summary=dict(scored=summarize(readouts), recognition=summarize(choices), generation=summarize(generated)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    parser.add_argument("--model", default="smollm2", choices=["smollm2", "qwen-calibration"])
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    started = perf_counter()
    device = torch.device(args.device)
    path = ROOT / f"assets/{args.model}"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=True,
        dtype=torch.float16 if args.model == "qwen-calibration" and args.device == "mps" else torch.float32,
    ).eval().requires_grad_(False).to(device)
    fit, heldout, cases = cohorts(tokenizer)
    qwen = args.model == "qwen-calibration"
    evaluation_fit = [] if qwen else fit
    if qwen:
        heldout = [ex for domain in ("familiar", "unseen", "mlc")
                   for ex in [x for x in heldout if x.domain == domain][:4]]
    baseline = diagnose(base, base, tokenizer, evaluation_fit, heldout, cases, device, mini=qwen)
    report = dict(model=args.model, device=args.device, frozen=baseline, wall_seconds=perf_counter()-started)
    write_json(f"recipient-diagnosis-{args.model}.json", report)
    print("frozen", baseline["summary"], flush=True)
    if qwen:
        return
    wrapper = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, lora_dropout=0,
                                             target_modules=LORA_TARGETS["standard"]))
    base = wrapper.get_base_model()
    params = [p for p in base.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=.002, weight_decay=0.)
    learning, updates, train_tokens = [], 0, 0
    for epoch in range(1, args.epochs+1):
        order = Random(SEED+epoch).sample(fit, len(fit))
        for start in range(0, len(order), 4):
            batch = order[start:start+4]
            logits, _ = model_batch(base, batch, device, tokenizer.pad_token_id)
            target = torch.tensor([k for ex in batch for k in ex.answer], device=device)
            loss = F.cross_entropy(logits, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            updates += 1
            train_tokens += sum(len(x.prompt)+len(x.answer) for x in batch)
        if epoch % 2 == 0 or epoch == args.epochs:
            score = summarize(evaluate(base, fit, device, tokenizer.pad_token_id, None))["fit"]
            score.update(epoch=epoch, updates=updates, processed_tokens=train_tokens, seconds=perf_counter()-started)
            learning.append(score)
            print("fit", score, flush=True)
            wrapper.save_pretrained(OUT / "diagnosis-smollm2-adapter")
            report.update(learning_curve=learning, trainable_parameters=sum(p.numel() for p in params))
            write_json(f"recipient-diagnosis-{args.model}.json", report)
            if score["exact"] >= 29:
                break
    post = diagnose(base, wrapper, tokenizer, fit, heldout, cases, device)
    before = baseline["summary"]["scored"]
    scores = post["summary"]["scored"]
    qualified = (scores["fit"]["exact"] >= 29
                 and scores["familiar"]["exact"] >= max(6, before["familiar"]["exact"]+3)
                 and scores["unseen"]["exact"] >= max(4, before["unseen"]["exact"]+2))
    report.update(adapted=post, transfer_gate=qualified, wall_seconds=perf_counter()-started)
    write_json(f"recipient-diagnosis-{args.model}.json", report)
    print("adapted", post["summary"], flush=True)
    print("transfer gate", qualified, flush=True)


if __name__ == "__main__":
    main()

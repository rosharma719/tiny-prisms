"""Run symbolic, specialist and direct Qwen adaptation baselines."""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_model
from torch.nn import functional as F

from atlas.stage3 import tasks
from atlas.stage3.models import DemonstrationRouter, Library

from .benchmark import KNOWN, LABELS, OUT, parse, transitions

EVALUATION = (
    "development",
    "fresh",
    "renderer",
    "composition",
    "depth",
    "constructible",
    "new-operation",
)
ORACLE_GRAMMAR = (*KNOWN, (tasks.NOVEL,))


def read(folder, split):
    return [
        json.loads(line)
        for line in (folder / f"{split}.jsonl").read_text().splitlines()
    ]


def save(folder, report):
    dest = folder / "qualification.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(dest)


def decode(row, view):
    rendered = row["views"][view]
    texts = [example["input"] for example in rendered["demonstrations"]] + [
        rendered["query"]
    ]
    decoded = [parse(text, view) for text in texts]
    aliases = decoded[-1][2]
    assert all(scene[2] == aliases for scene in decoded)
    starts = np.asarray([scene[1] for scene in decoded])
    labels = np.asarray(
        [aliases.index(example["output"]) for example in rendered["demonstrations"]]
    )
    return [scene[0] for scene in decoded], starts, labels, aliases


def symbolic(scenes, starts, labels, aliases, program_space):
    exact = np.stack([transitions(scene) for scene in scenes])
    outcomes = tasks.solutions(exact[None], starts[None], program_space)[0]
    agrees = (outcomes[:-1] == labels[:, None]).all(axis=0)
    if not agrees.any():
        return None
    lengths = np.asarray([len(rule) for rule in program_space])
    options = agrees & (lengths == lengths[agrees].min())
    return aliases[np.bincount(outcomes[-1, options], minlength=9).argmax()]


def cards(scene):
    mode, shift, rows = scene
    link, left, right, a, b, first, second, x, y, gx, gy = np.asarray(rows).T
    bits = np.arange(5)
    scale = max(1, int(max(a.max(), b.max())))
    return np.concatenate(
        (
            np.eye(9),
            tasks.one_hot(link, 9),
            (left[:, None] >> bits) & 1,
            (right[:, None] >> bits) & 1,
            np.stack((a, b), axis=-1) / scale,
            tasks.one_hot(first, 9),
            tasks.one_hot(second, 9),
            tasks.one_hot(x, 3),
            tasks.one_hot(y, 3),
            tasks.one_hot(gx, 3),
            tasks.one_hot(gy, 3),
            np.repeat(tasks.one_hot(mode, 3)[None], 9, axis=0),
            np.repeat(tasks.one_hot(shift - 1, 2)[None], 9, axis=0),
        ),
        axis=-1,
        dtype=np.float32,
    )


def outcome(row, answer):
    return {
        "id": row["id"],
        "answer": answer,
        "valid": answer in tuple(LABELS),
        "correct": answer == row["answer"],
        "verifier": row["verifier"]["status"],
    }


def specialist_checkpoint(seed=0):
    bank, router = Library(19).eval(), DemonstrationRouter().eval()
    load_model(
        torch.nn.ModuleDict({"bank": bank, "router": router}),
        f"runs/stage3/controllers/frozen_specialists-{seed}.safetensors",
    )
    return bank, router


@torch.inference_mode()
def specialist(panels):
    bank, router = specialist_checkpoint()
    records = {}
    for panel, rows in panels.items():
        records[panel] = {"specialist": [], "symbolic": [], "extended_symbolic": []}
        for row in rows:
            view = "grid" if "grid" in row["views"] else "english"
            if panel == "renderer-reordered":
                view = "english-reordered"
            scenes, starts, labels, aliases = decode(row, view)
            features = torch.from_numpy(np.stack([cards(scene) for scene in scenes]))[
                None
            ]
            prediction = (
                router(
                    bank(features).softmax(-1),
                    torch.from_numpy(starts)[None],
                    torch.from_numpy(labels)[None],
                    tasks.MAX_DEPTH,
                )
                .argmax()
                .item()
            )
            predictions = (
                aliases[prediction],
                symbolic(scenes, starts, labels, aliases, KNOWN),
                symbolic(scenes, starts, labels, aliases, ORACLE_GRAMMAR),
            )
            for values, answer in zip(
                records[panel].values(), predictions, strict=True
            ):
                values.append(outcome(row, answer))
    return records


@torch.inference_mode()
def factorial_positive_control(folder):
    """Replay the donor router's selected rule on the recipient's own scene."""
    bank, router = specialist_checkpoint()
    groups = json.loads((folder / "factorial.json").read_text())

    def native(row):
        scenes, starts, labels, aliases = decode(row, "grid")
        features = torch.from_numpy(np.stack([cards(scene) for scene in scenes]))[None]
        probs = bank(features).softmax(-1)
        prediction, posterior = router(
            probs,
            torch.from_numpy(starts)[None],
            torch.from_numpy(labels)[None],
            tasks.MAX_DEPTH,
            return_routes=True,
        )
        return (
            aliases[prediction.argmax().item()],
            KNOWN[posterior.argmax().item()],
            probs[0, -1],
            starts[-1],
            aliases,
        )

    results = []
    for pair in groups:
        recipient = pair["recipient"]
        other = pair["counterfactual"]
        original, _, maps, start, aliases = native(recipient)
        alternate = native(other)[0]
        donors = {name: native(row)[:2] for name, row in pair["donors"].items()}
        qualified = (
            original == recipient["answer"]
            and alternate == other["answer"]
            and all(
                value[0] == pair["donors"][name]["answer"]
                for name, value in donors.items()
            )
        )
        recorded = {
            "id": recipient["id"],
            "qualified": qualified,
            "original_prediction": original,
            "alternate_prediction": alternate,
        }
        if qualified:
            arms = {}
            for name, (prediction, rule) in donors.items():
                state = F.one_hot(torch.tensor(start), tasks.ENTITIES).float()
                for op in rule:
                    state = state @ maps[op]
                answer = aliases[state.argmax().item()]
                expected = pair["answers"][
                    "counterfactual" if name[0] == "1" else "original"
                ]
                arms[name] = {
                    "answer": answer,
                    "expected": expected,
                    "exact": answer == expected,
                    "donor_answer": prediction,
                    "applied_program": rule,
                }
            recorded["arms"] = arms
        results.append(recorded)
    eligible = [row for row in results if row["qualified"]]
    report = {
        "proposed": len(results),
        "qualified": len(eligible),
        "exact": {
            name: sum(r["arms"][name]["exact"] for r in eligible)
            for name in ("00", "01", "10", "11")
        },
        "decisive_donor_copies": sum(
            r["arms"]["11"]["answer"] == r["arms"]["11"]["donor_answer"]
            for r in eligible
        ),
        "rows": results,
    }
    (folder / "factorial-positive.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}))


def encode(tokenizer, row, view):
    rendered = row["views"][view]
    reordered = view == "english-reordered"
    schema = (
        "cell, assignment x/y, requirement x/total, link, left/right tags, rank1/rank2, choice1/choice2"
        if reordered
        else "cell, link, left/right tags, rank1/rank2, choice1/choice2, requirement x/total, assignment x/y"
    )

    def scene(text):
        (mode, shift, cards), start, aliases = parse(text, view)
        header = f"Mode {mode}, offset {shift}. Start at {aliases[start]}."
        lines = [header]
        for cell, card in zip(aliases, cards, strict=True):
            link, a, b, r, s, first, second, x, y, gx, gy = card
            fields = (aliases[link], a, b, r, s, aliases[first], aliases[second])
            values = (gx, gy, x, y, *fields) if reordered else (*fields, x, y, gx, gy)
            lines.append(" ".join(map(str, (cell, *values))))
        return "\n".join(lines)

    instruction = (
        "Infer the rule from the examples. Each board is listed in row order. "
        f"Fields in each row: {schema}. Give one letter from A through I.\n"
    )
    parts = [instruction]
    for example in rendered["demonstrations"]:
        parts.append(f"{scene(example['input'])}\nAnswer: {example['output']}\n\n")
    parts.append(f"{scene(rendered['query'])}\nAnswer:")
    return tokenizer.encode("".join(parts), add_special_tokens=False)


def logits(model, sequences, device, pad):
    if len(sequences) == 1:
        ids = torch.tensor(sequences, device=device)
        context = model.model(input_ids=ids, use_cache=False).last_hidden_state
        return model.lm_head(context[:, -1]).float()
    from torch.nn.utils.rnn import pad_sequence

    ids = pad_sequence(
        [torch.tensor(seq) for seq in sequences], batch_first=True, padding_value=pad
    )
    # Model only needs the query endpoint logits. Bucket padding reuses Metal shapes.
    ids = F.pad(ids, (0, -ids.shape[1] % 64), value=pad).to(device)
    lengths = torch.tensor([len(x) for x in sequences], device=device)
    mask = torch.arange(ids.shape[1], device=device)[None] < lengths[:, None]
    hidden = model.model(
        input_ids=ids, attention_mask=mask, use_cache=False
    ).last_hidden_state
    return model.lm_head(
        hidden[torch.arange(len(sequences), device=device), lengths - 1]
    ).float()


@torch.inference_mode()
def predict(model, tokenizer, panels, indices, device):
    model.eval()
    output = {}
    for split, rows in panels.items():
        view = "english-reordered" if split == "renderer-reordered" else "english"
        output[split] = []
        for batch in ([row] for row in rows):
            scores = logits(
                model,
                [encode(tokenizer, row, view) for row in batch],
                device,
                tokenizer.pad_token_id,
            )
            greedy = tokenizer.batch_decode(scores.argmax(-1)[:, None].tolist())
            forced = scores[:, list(indices.values())].argmax(-1).tolist()
            for row, token, label in zip(batch, greedy, forced, strict=True):
                value = token.strip()
                output[split].append(
                    dict(
                        outcome(row, value),
                        token=token,
                        forced=LABELS[label],
                        forced_exact=LABELS[label] == row["answer"],
                    )
                )
        print("evaluated", split, len(rows), flush=True)
    return output


def qwen_checkpoint(device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = Path("runs/iteration3/assets/qwen-calibration")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    indices = {
        letter: tokenizer.encode(" " + letter, add_special_tokens=False)[0]
        for letter in LABELS
    }
    if any(
        tokenizer.decode(token).strip() != letter for letter, token in indices.items()
    ):
        raise ValueError("This tokenizer needs an alternative one-token answer format")
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            dtype=torch.float16 if device.type == "mps" else torch.float32,
        )
        .requires_grad_(False)
        .to(device)
    )
    return model, tokenizer, indices


def language(folder, panels, report, steps, batch_size, device):
    from peft import LoraConfig, get_peft_model

    model, tokenizer, indices = qwen_checkpoint(device)
    scores = report["qwen"] = {
        "frozen": predict(model, tokenizer, panels, indices, device)
    }
    save(folder, report)
    print(
        "frozen Qwen scored",
        sum(len(x) for x in panels.values()),
        "prompts",
        flush=True,
    )
    if steps == 0:
        return
    torch.manual_seed(69310)
    wrapper = get_peft_model(
        model, LoraConfig(r=8, lora_alpha=16, target_modules=("q_proj", "v_proj"))
    )
    model = wrapper.get_base_model()
    parameters = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(parameters, lr=0.0003)
    train = [
        row
        for row in read(folder, "recipient")
        if row["verifier"]["status"] in ("unique-rule", "unique-answer")
    ]
    rng = Random(69311)
    deck = []
    records = scores["training"] = []
    model.train()
    for step in range(steps):
        if len(deck) < batch_size:
            deck = list(train)
            rng.shuffle(deck)
        batch, deck = deck[:batch_size], deck[batch_size:]
        ids = [encode(tokenizer, row, "english") for row in batch]
        gold = torch.tensor([indices[row["answer"]] for row in batch], device=device)
        opt.zero_grad(set_to_none=True)
        current = logits(model, ids, device, tokenizer.pad_token_id)
        loss = F.cross_entropy(current, gold)
        loss.backward()
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Nonfinite Qwen adaptation loss")
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        opt.step()
        records.append(
            {
                "step": step + 1,
                "nll": loss.item(),
                "tokens": sum(map(len, ids)),
                "ids": [row["id"] for row in batch],
                "train_exact": current.argmax(-1).eq(gold).sum().item(),
            }
        )
        if (step + 1) % 4 == 0:
            print(step + 1, round(loss.item(), 4), flush=True)
            save(folder, report)
    scores["adapter_parameters"] = sum(p.numel() for p in parameters)
    scores["adapted"] = predict(model, tokenizer, panels, indices, device)
    wrapper.save_pretrained(folder / "qwen-direct-adapter")
    save(folder, report)


def summarize(report):
    result = {}
    if "qwen" not in report:
        return result
    for arm, panels in report["qwen"].items():
        if arm not in ("frozen", "adapted"):
            continue
        result[arm] = {
            split: {
                "n": len(rows),
                **Counter(
                    key
                    for row in rows
                    for key, label in (
                        ("greedy_exact", "correct"),
                        ("greedy_valid", "valid"),
                        ("forced_exact", "forced_exact"),
                    )
                    if row[label]
                ),
            }
            for split, rows in panels.items()
        }
    fresh = ["fresh", "renderer-reordered", "composition"]
    if all(panel in result.get("adapted", {}) for panel in fresh):
        comparison = Counter(
            (a["correct"], b["correct"])
            for s in fresh
            for a, b in zip(
                report["qwen"]["frozen"][s], report["qwen"]["adapted"][s], strict=True
            )
        )
        result["prospective_gate"] = {
            "units": fresh,
            "adapted_only": comparison[False, True],
            "frozen_only": comparison[True, False],
        }
    return result


def compare_adapter(folder, panels, device, destination):
    from peft import PeftModel

    model, tokenizer, ids = qwen_checkpoint(device)
    frozen = predict(model, tokenizer, panels, ids, device)
    reloaded = PeftModel.from_pretrained(
        model, folder / "qwen-direct-adapter"
    ).get_base_model()
    adapted = predict(reloaded, tokenizer, panels, ids, device)
    report = {"frozen": frozen, "adapted": adapted}
    (folder / destination).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summarize({"qwen": report}), indent=2))


def adapter_check(folder, device):
    from copy import deepcopy

    archived = json.loads((folder / "qualification.json").read_text())["qwen"]
    all_training = {r["id"]: r for r in read(folder, "recipient")}
    seen = [
        all_training[key] for step in archived["training"][:12] for key in step["ids"]
    ][:12]
    evaluation_ids = {r["id"] for r in archived["frozen"]["fresh"]}
    zero = [
        deepcopy(row) for row in read(folder, "fresh") if row["id"] in evaluation_ids
    ]
    for row in zero:
        row["views"]["english"]["demonstrations"] = []
    panels = {"training-seen": seen, "fresh-zero-examples": zero}
    compare_adapter(folder, panels, device, "adapter-check.json")


def confirm_adapter(folder, device):
    prior = json.loads((folder / "qualification.json").read_text())["qwen"]["frozen"]
    panels = {}
    for split in ("fresh", "composition"):
        already_seen = {r["id"] for r in prior[split]}
        panels[split] = [
            row for row in read(folder, split) if row["id"] not in already_seen
        ]
    compare_adapter(folder, panels, device, "confirmation.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=OUT)
    p.add_argument("--limit", type=int, default=16)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--device", default="mps", choices=("mps", "cpu"))
    p.add_argument("--specialist-only", action="store_true")
    p.add_argument("--factorial-only", action="store_true")
    p.add_argument("--adapter-check", action="store_true")
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    if min(args.limit, args.batch) < 1 or args.steps < 0:
        p.error(
            "Use a positive case limit and batch size, and a nonnegative update count"
        )
    torch.set_num_threads(3)
    if args.factorial_only:
        factorial_positive_control(args.data)
        return
    if args.adapter_check:
        adapter_check(args.data, torch.device(args.device))
        return
    if args.confirm:
        confirm_adapter(args.data, torch.device(args.device))
        return
    started = perf_counter()
    panels = {name: read(args.data, name)[: args.limit] for name in EVALUATION}
    panels["renderer-reordered"] = panels["renderer"]
    report = {
        "devices": {"specialist": "cpu", "qwen": args.device},
        "specialist": specialist(panels),
    }
    save(args.data, report)
    if not args.specialist_only:
        language(
            args.data, panels, report, args.steps, args.batch, torch.device(args.device)
        )
    report["summary"] = summarize(report)
    report["seconds"] = perf_counter() - started
    save(args.data, report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()

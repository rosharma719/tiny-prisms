"""Orthogonally vary a donor rule and donor answer in frozen mdlARC patches."""

import argparse
import json
from copy import deepcopy
from random import Random
from time import perf_counter
from unittest.mock import patch

import torch
import torch.nn.functional as F

from atlas.iteration3.donor_transfer import score_batch
from atlas.iteration3.donors import load_mdlarc, load_mdlarc_checkpoint
from atlas.iteration3.trajectory import forward, patched

from .paired import OUT, save

SEED = 720604
LOOPS = (5, 6)


def panel(rng):
    data = [0] * 9
    for index in rng.sample(range(9), rng.randint(3, 6)):
        data[index] = rng.choice((1, 2, 3, 4, 6, 7, 8, 9))
    return [data[i : i + 3] for i in (0, 3, 6)]


def grid(left, right):
    return [l + [5] + r for l, r in zip(left, right, strict=True)]


def episode(demos, left, right, rule, axis):
    def orient(x):
        return x if axis == "horizontal" else [list(r) for r in zip(*x, strict=True)]

    def pair(l, r):
        return {"input": orient(grid(l, r)), "output": orient((l, r)[rule])}

    return {"train": [pair(l, r) for l, r in demos], "test": [pair(left, right)]}


def trial(seed, axis):
    rng = Random(seed)
    a, b, c, d = map(list, (panel(rng) for _ in range(4)))
    if len({str(x) for x in (a, b, c, d)}) != 4:
        raise ValueError("Seed produced duplicate answer panels")
    demos = [(panel(rng), panel(rng)) for _ in range(3)]
    other = [(panel(rng), panel(rng)) for _ in range(3)]
    source = {
        "original": episode(demos, a, b, 0, axis),
        "alternate": episode(demos, a, b, 1, axis),
    }
    scenarios = {}
    for rule in (0, 1):
        for same in (True, False):
            answer = a if same else c
            panels = (answer, d) if rule == 0 else (d, answer)
            donor = episode(other, *panels, rule, axis)
            candidates = {
                "original": source["original"]["test"][0]["output"],
                "alternate": source["alternate"]["test"][0]["output"],
                "donor": donor["test"][0]["output"],
            }
            scenarios[
                f"{'same' if rule == 0 else 'different'}_rule_{'same' if same else 'different'}_answer"
            ] = (donor, candidates, rule)
    return source, scenarios


def variants(task, candidates):
    targets = {}
    for name, answer in candidates.items():
        if any(case["test"][0]["output"] == answer for case in targets.values()):
            continue
        case = deepcopy(task)
        case["test"][0]["output"] = answer
        targets[name] = case
    return targets


def evaluate(model, receiver, candidates, patch, device):
    scores = {}
    exact = {}
    for key, item in variants(receiver, candidates).items():
        logits, target, *_ = forward(model, item, device, patches=patch, capture=False)
        scores[key] = -F.cross_entropy(logits, target).item()
        exact[key] = bool(logits.argmax(-1).eq(target).all())
    return {"winner": max(scores, key=scores.get), "scores": scores, "exact": exact}


def interventions(model, source, scenarios, device, seed):
    receiver = source["original"]
    _, _, original, pos = forward(model, receiver, device)
    generator = torch.Generator().manual_seed(seed)
    rows = {}
    for name, (donor, candidates, rule) in scenarios.items():
        _, _, target, _ = forward(model, donor, device)
        if original.shape != target.shape:
            raise ValueError("The native prompt does not preserve token correspondence")
        arm = {}
        for name_patch, state, noise in (
            ("trained", target, None),
            ("noise", target, generator),
            ("identity", original, None),
        ):
            arm[name_patch] = evaluate(
                model,
                receiver,
                candidates,
                patched(original, state, pos, LOOPS, "joint", noise),
                device,
            )
        arm["expected_rule"] = "alternate" if rule else "original"
        arm["donor_distinct"] = candidates["donor"] not in (
            candidates["original"],
            candidates["alternate"],
        )
        rows[name] = arm
    return rows


@torch.inference_mode()
def cached_choice(model, receiver, candidate, patches, positions, device):
    return cached_choices(model, receiver, candidate, {"choice": patches}, positions, device)["choice"]


@torch.inference_mode()
def cached_choices(model, receiver, candidate, arms, positions, device):
    """Decode intervention arms on one native prompt in a single cached batch."""
    from common import (
        END_PAIR_TOKEN_ID,
        compute_positions_3d,
        encode_context,
        tokens_to_grid,
    )
    from evaluate import batched_greedy_generate

    tokens, _ = encode_context(
        receiver["train"], {"input": receiver["test"][0]["input"]}
    )
    xyz = compute_positions_3d(
        tokens[None], torch.ones_like(tokens[None], dtype=torch.bool)
    )[0]
    module = model.blocks[model.config.loop_end_layer - 1]
    inner = module.forward_with_cache
    loop = 0
    active = {
        index: [(row, changes[index]) for row, changes in enumerate(arms.values()) if index in changes]
        for index in range(1, 7)
    }

    def alter(*args, **kwargs):
        nonlocal loop
        hidden, cache = inner(*args, **kwargs)
        if hidden.shape[1] > 1:
            loop += 1
            if active.get(loop):
                hidden = hidden.clone()
                for row, (role, value) in active[loop]:
                    hidden[row, positions[role]] = value.to(hidden)
        return hidden, cache

    with patch.object(module, "forward_with_cache", alter):
        sequences = batched_greedy_generate(
            model,
            [tokens.tolist()] * len(arms),
            [(0, 0)] * len(arms),
            device,
            max_new_tokens=16,
            cached_positions=[xyz] * len(arms),
            dihedral_ids=[0] * len(arms),
            cuda_graphs=False,
        )
    if loop != 6:
        raise ValueError(f"Expected six cached prefill loops, got {loop}")
    outcomes = {}
    for arm, sequence in zip(arms, sequences, strict=True):
        answer = sequence[len(tokens) :]
        predicted = (
            tokens_to_grid(answer[: answer.index(END_PAIR_TOKEN_ID)])
            if END_PAIR_TOKEN_ID in answer
            else []
        )
        labels = [label for label, target in candidate.items() if predicted == target]
        outcomes[arm] = {"matches": labels, "prediction": predicted}
    return outcomes


def validate_greedy(model, device, suffix):
    ledger = json.loads((OUT / f"mdlarc-factorial{suffix}.json").read_text())
    results = []
    for row in ledger["rows"]:
        if "interventions" not in row:
            continue
        receiver, scenarios = trial(row["seed"], row["axis"])
        original = receiver["original"]
        donor, answers, _ = scenarios["different_rule_different_answer"]
        _, _, source, pos = forward(model, original, device)
        _, _, target, _ = forward(model, donor, device)
        generator = torch.Generator().manual_seed(row["seed"] + 222)
        result = {}
        for name, states, noise in (
            ("identity", source, None),
            ("patched", target, None),
            ("noise", target, generator),
        ):
            intervention = patched(source, states, pos, LOOPS, "joint", noise)
            result[name] = cached_choice(
                model, original, answers, intervention, pos, device
            )
        results.append(dict(seed=row["seed"], **result))
        print(row["seed"], {k: x["matches"] for k, x in result.items()}, flush=True)
    save(f"mdlarc-factorial-greedy{suffix}.json", results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    p.add_argument("--cases", type=int, default=12)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--validate-greedy", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(3)
    device = torch.device(args.device)
    started = perf_counter()
    model = load_mdlarc(load_mdlarc_checkpoint(), 6, device)
    suffix = "" if args.seed == SEED else f"-{args.seed}"
    if args.validate_greedy:
        validate_greedy(model, device, suffix)
        return
    rows = []
    for i in range(args.cases):
        seed = args.seed + i
        axis = ("horizontal", "vertical")[i % 2]
        source, scenarios = trial(seed, axis)
        ordered = list(source.values()) + [d for d, _, _ in scenarios.values()]
        qualification = score_batch(model, ordered, device)
        control = {
            "original": qualification[0]["exact"],
            "alternate": qualification[1]["exact"],
            "donors": {
                name: row["exact"]
                for name, row in zip(scenarios, qualification[2:], strict=True)
            },
        }
        rows.append({"seed": seed, "axis": axis, "controls": control})
    eligible = [
        r
        for r in rows
        if r["controls"]["original"]
        and r["controls"]["alternate"]
        and all(r["controls"]["donors"].values())
    ]
    ledger = {
        "rows": rows,
        "eligible": len(eligible),
        "minimum_eligible": 4,
        "seconds": perf_counter() - started,
    }
    print("qualified", len(eligible), "of", len(rows), flush=True)
    save(f"mdlarc-factorial{suffix}.json", ledger)
    if len(eligible) < 4:
        return
    for row in eligible:
        source, scenarios = trial(row["seed"], row["axis"])
        row["interventions"] = interventions(
            model, source, scenarios, device, row["seed"] + 100
        )
        ledger["seconds"] = perf_counter() - started
        save(f"mdlarc-factorial{suffix}.json", ledger)
        print(
            row["seed"],
            {k: v["trained"]["winner"] for k, v in row["interventions"].items()},
            flush=True,
        )


if __name__ == "__main__":
    main()

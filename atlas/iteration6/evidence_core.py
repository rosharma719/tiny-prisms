"""Test candidate gains for diagnostic evidence with ACE and pyvene."""

import argparse
import json
import sys
from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F

from atlas.iteration3.donor_transfer import pack, score_batch
from atlas.iteration3.donors import load_mdlarc, load_mdlarc_checkpoint
from atlas.iteration3.trajectory import forward
from atlas.iteration4.factorial import cached_choices, grid, panel
from atlas.iteration5.factorial import FAMILIES, transform

from . import OUT, save
from .align import lowrank

LOOP = 4
CORE_REVISION = "527948bb3573199d123d331cb2adc1e54647b317"


def episode(family, seed, conflict=False):
    rng = Random(seed)
    rule = seed % 2
    transpose = seed // 2 % 2

    def scene(informative):
        if family == "panel":
            a = panel(rng)
            value = grid(a, panel(rng) if informative else a)
            return (
                [list(row) for row in zip(*value, strict=True)] if transpose else value
            )
        if informative:
            return panel(rng)
        if family == "color-swap":
            return [
                [rng.choice((0, 1, 5, 6, 7, 8, 9)) for _ in range(3)] for _ in range(3)
            ]
        a, b, c, d, e = rng.sample(range(10), 5)
        return [[a, b, c], [d, e, d], [c, b, a]]

    def rule_outputs(value):
        if family != "panel":
            return [transform(value, family, i) for i in (rule, 1 - rule)]
        if transpose:
            return [value[:3], value[-3:]][:: 1 if rule == 0 else -1]
        return [[row[:3] for row in value], [row[-3:] for row in value]][
            :: 1 if rule == 0 else -1
        ]

    def diagnostic():
        while True:
            candidate = scene(True)
            if rule_outputs(candidate)[0] != rule_outputs(candidate)[1]:
                return candidate

    def pair(value):
        return {"input": value, "output": rule_outputs(value)[0]}

    ambiguous = [scene(False) for _ in range(4)]
    assert all(rule_outputs(x)[0] == rule_outputs(x)[1] for x in ambiguous)
    informative = [diagnostic() for _ in range(3)]
    query = diagnostic()
    answers = rule_outputs(query)
    support = {
        "zero": ambiguous[:3],
        "irrelevant": [*ambiguous[:2], ambiguous[3]],
        "one": [*ambiguous[:2], informative[2]],
        "two": [ambiguous[0], *informative[1:]],
        "three": informative,
    }
    contexts = {
        label: [
            {
                "train": [pair(value) for value in demos],
                "test": [{"input": query, "output": output}],
            }
            for output in answers
        ]
        for label, demos in support.items()
    }
    if conflict:
        # Keep one corrupted early label and a clean early label fixed in all arms.
        wrong_scene = diagnostic()
        wrong = {"input": wrong_scene, "output": rule_outputs(wrong_scene)[1]}
        prior = [wrong, pair(informative[0])]
        for label, tasks in contexts.items():
            if label in ("zero", "irrelevant", "one"):
                for task in tasks:
                    task["train"] = prior + task["train"][2:]
    return contexts, {"target": answers[0], "alternate": answers[1]}


def grad_site(model, tasks, device):
    args, seps, ends = pack(tasks, device)
    block = model.blocks[model.config.loop_end_layer - 1]
    count = 0
    hidden = None

    def capture(_module, _args, value):
        nonlocal count, hidden
        count += 1
        if count == LOOP:
            hidden = value.detach().requires_grad_(True)
            return hidden
        return None

    with block.register_forward_hook(capture):
        logits = model(**args)["logits"]
    likelihoods = [
        -F.cross_entropy(
            logits[i, sep : end - 1].float(),
            args["input_ids"][i, sep + 1 : end].long(),
            reduction="sum",
        )
        for i, (sep, end) in enumerate(zip(seps, ends, strict=True))
    ]
    (gradient,) = torch.autograd.grad(likelihoods[0] - likelihoods[1], hidden)
    return gradient.detach().cpu().float().sum(0)


def trace(model, cases, device):
    states = {}
    for label in ("zero", "one", "irrelevant"):
        _, _, hidden, positions = forward(model, cases[label][0], device)
        states[label] = hidden[LOOP - 1, positions["query"]].cpu().float().clone()
    return states, positions


def cores(rows, rank):
    source = OUT / "upstream/cores/src"
    if not source.is_dir():
        raise FileNotFoundError(
            "Check out the pinned ACE repository described in "
            "experiments/03-pretrained-reasoners/rule-acquisition-methodology.md"
        )
    sys.path.insert(0, str(source))
    from cores.extraction import ace_from_matrices

    activations = torch.cat(
        [(r["states"]["one"] - r["states"]["zero"]) for r in rows]
    ).double()
    scores = torch.cat([r["gradient"] for r in rows]).double()
    activations -= activations.mean(0, keepdim=True)
    basis, energy = ace_from_matrices(
        activations.T @ activations, scores.T @ scores, r=rank
    )
    assert torch.allclose(basis.T @ basis, torch.eye(rank), atol=1e-5)
    return basis, energy


def train_das(model, rows, rank, device):
    alignment = lowrank(rows[0]["states"]["zero"].size(-1), rank)
    optimizer = torch.optim.AdamW(alignment.parameters(), lr=0.008, weight_decay=0)
    order = [(row, label) for row in rows for label in ("one", "irrelevant")]
    rng = Random(885021)
    block = model.blocks[model.config.loop_end_layer - 1]
    losses = []
    for _ in range(2):
        rng.shuffle(order)
        for start in range(0, len(order), 6):
            batch = order[start : start + 6]
            args, seps, ends = pack(
                [r["cases"][label][0] for r, label in batch], device
            )
            step = 0

            def intervene(_module, _args, value, examples=batch):
                nonlocal step
                step += 1
                if step != LOOP:
                    return None
                result = value.clone()
                with torch.nn.utils.parametrize.cached():
                    for i, (row, label) in enumerate(examples):
                        pos = row["positions"]["query"]
                        anchor = row["states"]["zero"]
                        state = value[i, pos].float().cpu()
                        update = alignment(anchor, state) - anchor
                        result[i, pos] = (state + update).to(value)
                return result

            with block.register_forward_hook(intervene):
                logits = model(**args)["logits"]
            losses_for_batch = []
            for i, ((row, label), sep, end) in enumerate(
                zip(batch, seps, ends, strict=True)
            ):
                scores = logits[i, sep : end - 1].float()
                if label == "one":
                    objective = F.cross_entropy(
                        scores, args["input_ids"][i, sep + 1 : end].long()
                    )
                else:
                    reference = row["irrelevant_logits"].to(scores).softmax(-1)
                    objective = F.kl_div(
                        scores.log_softmax(-1), reference, reduction="batchmean"
                    )
                losses_for_batch.append(objective)
            loss = torch.stack(losses_for_batch).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite evidence-alignment loss")
            optimizer.step()
            losses.append(loss.item())
    assert all(p.grad is None for p in model.parameters())
    return alignment.rotate_layer.weight.detach().clone(), losses


@torch.inference_mode()
def experiment(model, family, seed, bases, device, conflict=False):
    contexts, candidates = episode(family, seed, conflict=conflict)
    states, positions = trace(model, contexts, device)
    donor_seed = seed + (401 if seed % 2 == 0 else 399)
    donor_context, donor_answers = episode(family, donor_seed)
    while any(value in candidates.values() for value in donor_answers.values()):
        donor_seed += 4
        donor_context, donor_answers = episode(family, donor_seed)
    candidates = dict(candidates, donor_answer=donor_answers["target"])
    donor, _ = trace(model, donor_context, device)
    difference = donor["one"] - donor["zero"]

    def project(value, basis):
        return (value @ basis) @ basis.T

    evaluated = {}
    for label in ("one", "irrelevant"):
        state = states[label]
        delta = state - states["zero"]
        observed = {"clean": state, "full_gain": state + delta}
        for name in ("ace", "das"):
            axis = bases[name]
            component = project(delta, axis)
            random = project(delta, bases["random"])
            random = (
                random
                * component.norm(dim=-1, keepdim=True)
                / random.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            )
            observed[f"{name}_gain"] = state + component
            observed[f"{name}_placebo"] = state + random
            observed[f"{name}_opposite_donor"] = state + project(difference, axis)
        ace_part = project(delta, bases["ace"])
        observed["ace_remove_update"] = state - ace_part
        observed["ace_keep_update"] = states["zero"] + ace_part
        if label == "one":
            absolute = project(state, bases["ace"])
            observed["ace_absolute_keep"] = absolute
            observed["ace_absolute_remove"] = state - absolute
        arms = {name: {LOOP: ("query", value)} for name, value in observed.items()}
        evaluated[label] = cached_choices(
            model, contexts[label][0], candidates, arms, positions, device
        )
    if conflict:
        prior = cached_choices(
            model, contexts["zero"][0], candidates, {"clean": {}}, positions, device
        )
        return {"prior": prior["clean"], "treatments": evaluated}
    clean = score_batch(
        model,
        [task for key in ("zero", "one", "two", "three") for task in contexts[key]],
        device,
    )
    curve = [
        {
            "target_exact": a["exact"],
            "margin": (b["nll"] - a["nll"]) * a["target_tokens"],
        }
        for a, b in zip(clean[::2], clean[1::2], strict=True)
    ]
    return {"curve": curve, "treatments": evaluated}


@torch.inference_mode()
def acquisition_curves(model, report, device):
    """Carry the same intervention through the full evidence-count curve."""
    results = {}
    for family, fold in report["folds"].items():
        bases = torch.load(
            OUT / f"evidence-bases-{family}.pt", map_location="cpu", weights_only=True
        )
        rows = []
        for row in fold["test"]:
            contexts, answers = episode(family, row["seed"])
            _, _, hidden, positions = forward(model, contexts["zero"][0], device)
            where = positions["query"]
            anchor = hidden[LOOP - 1, where].cpu().float()
            zero = cached_choices(
                model, contexts["zero"][0], answers, {"clean": {}}, positions, device
            )["clean"]
            one = row["treatments"]["one"]
            arm_names = ("clean", "ace_gain", "ace_placebo", "das_gain", "das_placebo")
            observations = {arm: [zero, one[arm]] for arm in arm_names}
            for label in ("two", "three"):
                _, _, hidden, poses = forward(model, contexts[label][0], device)
                if poses["query"] != where:
                    raise ValueError(
                        "Evidence exposures must share a query token layout"
                    )
                state = hidden[LOOP - 1, where].cpu().float()
                delta = state - anchor
                random = (delta @ bases["random"]) @ bases["random"].T
                patches = {"clean": {}}
                for name in ("ace", "das"):
                    component = (delta @ bases[name]) @ bases[name].T
                    placebo = random * (
                        component.norm(dim=-1, keepdim=True)
                        / random.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    )
                    patches[f"{name}_gain"] = {LOOP: ("query", state + component)}
                    patches[f"{name}_placebo"] = {LOOP: ("query", state + placebo)}
                evaluated = cached_choices(
                    model, contexts[label][0], answers, patches, positions, device
                )
                for arm in arm_names:
                    observations[arm].append(evaluated[arm])
            rows.append({"seed": row["seed"], "observations": observations})
        curves = {}
        for arm in arm_names:
            rates = [
                sum("target" in row["observations"][arm][i]["matches"] for row in rows)
                / len(rows)
                for i in range(4)
            ]
            curves[arm] = {
                "rates": rates,
                "auc": (sum(rates) - (rates[0] + rates[-1]) / 2) / 3,
            }
        results[family] = {"rows": rows, "curves": curves}
        save("acquisition-curves", results)
        print(family, curves, flush=True)


def conflicting_evidence(model, count, device):
    results = {}
    for family in FAMILIES:
        bases = torch.load(
            OUT / f"evidence-bases-{family}.pt", map_location="cpu", weights_only=True
        )
        records = [
            dict(
                seed=seed,
                **experiment(model, family, seed, bases, device, conflict=True),
            )
            for seed in range(995300, 995300 + count)
        ]
        results[family] = records
        save("evidence-conflicts", results)
        print(family, len(records), "conflict scenes", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    p.add_argument("--train", type=int, default=6)
    p.add_argument("--test", type=int, default=6)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--curves-only", action="store_true")
    p.add_argument("--conflicts-only", action="store_true")
    args = p.parse_args()
    start = perf_counter()
    torch.set_num_threads(3)
    torch.manual_seed(447315)
    device = torch.device(args.device)
    model = load_mdlarc(load_mdlarc_checkpoint(), 6, device).requires_grad_(False)
    if args.conflicts_only:
        conflicting_evidence(model, args.test, device)
        return
    if args.curves_only:
        acquisition_curves(
            model, json.loads((OUT / "evidence-core.json").read_text()), device
        )
        return
    collected = {}
    for family in FAMILIES:
        records = []
        for seed in range(993100, 993100 + args.train):
            cases, _ = episode(family, seed)
            states, positions = trace(model, cases, device)
            grad = grad_site(model, cases["one"], device)[positions["query"]]
            clean_logits = forward(
                model, cases["irrelevant"][0], device, capture=False
            )[0].clone()
            records.append(
                {
                    "seed": seed,
                    "cases": cases,
                    "states": states,
                    "positions": positions,
                    "gradient": grad,
                    "irrelevant_logits": clean_logits,
                }
            )
        collected[family] = records
    report = {
        "ace_revision": CORE_REVISION,
        "rank": args.rank,
        "hook_loop": LOOP,
        "folds": {},
    }
    for family in FAMILIES:
        train = [
            r for other, items in collected.items() if other != family for r in items
        ]
        ace, energy = cores(train, args.rank)
        das, losses = train_das(model, train, args.rank, device)
        random = torch.linalg.qr(torch.randn(ace.shape))[0]
        basis = {"ace": ace, "das": das, "random": random}
        fold = report["folds"][family] = {
            "train": {
                k: [r["seed"] for r in rows]
                for k, rows in collected.items()
                if k != family
            },
            "ace_energy": energy[:32].tolist(),
            "das_loss": losses,
            "test": [],
        }
        OUT.mkdir(exist_ok=True, parents=True)
        torch.save(basis, OUT / f"evidence-bases-{family}.pt")
        for seed in range(994100, 994100 + args.test):
            fold["test"].append(
                dict(seed=seed, **experiment(model, family, seed, basis, device))
            )
            save("evidence-core", report)
        n = len(fold["test"])
        fold["curve_exact"] = [
            sum(row["curve"][k]["target_exact"] for row in fold["test"]) / n
            for k in range(4)
        ]
        fold["curve_auc"] = (
            sum(fold["curve_exact"])
            - (fold["curve_exact"][0] + fold["curve_exact"][-1]) / 2
        ) / 3
        fold["effects"] = {
            label: {
                arm: sum(
                    "target" in r["treatments"][label][arm]["matches"]
                    for r in fold["test"]
                )
                for arm in fold["test"][0]["treatments"][label]
            }
            for label in ("one", "irrelevant")
        }
        print(family, fold["curve_exact"], fold["effects"], flush=True)
        save("evidence-core", report)
    report["seconds"] = perf_counter() - start
    save("evidence-core", report)


if __name__ == "__main__":
    main()

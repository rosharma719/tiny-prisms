"""Learn pyvene rule interventions on the frozen mdlARC recurrent block."""

import argparse
import json
from collections import defaultdict
from random import Random
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from atlas.iteration3.donor_transfer import pack
from atlas.iteration3.donors import load_mdlarc, load_mdlarc_checkpoint
from atlas.iteration3.trajectory import forward, patched
from atlas.iteration4.factorial import LOOPS, cached_choices

from . import OUT, save
from .factorial import KEY, fixtures, qualifies, summary


def examples(model, start, limit, device):
    rows = []
    for seed in range(start, start + 3 * limit):
        if not all(qualifies(model, "panel", seed, device).values()):
            continue
        rows.append(seed)
        if len(rows) == limit:
            return rows
    raise RuntimeError(f"Only {len(rows)} qualified panel scenes in the fixed range")


def collect(model, seed, device, family="panel", labels=None, reverse=False):
    scenes, arms = fixtures(family, seed)
    if reverse:
        scenes = {"original": scenes["alternate"], "alternate": scenes["original"]}
        swapped = {}
        same = "same_rule_different_answer"
        for label, other in ((KEY, same), (same, KEY)):
            donor, answers, _ = arms[other]
            swapped[label] = (
                donor,
                {
                    "original": answers["alternate"],
                    "alternate": answers["original"],
                    "donor": answers["donor"],
                },
                int(label == KEY),
            )
        arms = swapped
    original = scenes["original"]
    _, _, base, positions = forward(model, original, device)
    sources = {}
    for label in arms if labels is None else labels:
        donor = arms[label][0]
        _, _, states, _ = forward(model, donor, device)
        sources[label] = states.cpu().clone()
    return scenes, arms, base.cpu().clone(), sources, positions


def inputs(records, labels):
    args = []
    for (scenes, _, _, _, _), label in zip(records, labels, strict=True):
        target = "alternate" if label.startswith("different") else "original"
        args.append(
            {"train": scenes["original"]["train"], "test": scenes[target]["test"]}
        )
    return args


def interchanged(model, intervention, loop, region, records, labels, device):
    kwargs, separators, lengths = pack(inputs(records, labels), device)
    positions = [row[4][region] for row in records]
    sources = [
        row[3][label][loop - 1, where]
        for row, label, where in zip(records, labels, positions, strict=True)
    ]
    turns = 0

    def edit(_module, _args, hidden):
        nonlocal turns
        turns += 1
        if turns == loop:
            # Keep the upstream orthogonal parametrization in CPU float32.
            result = hidden.clone()
            with nn.utils.parametrize.cached():
                for index, (where, source) in enumerate(
                    zip(positions, sources, strict=True)
                ):
                    base = hidden[index, where].float().cpu()
                    result[index, where] = intervention(base, source.float()).to(hidden)
            return result
        return None

    block = model.blocks[model.config.loop_end_layer - 1]
    with block.register_forward_hook(edit):
        logits = model(**kwargs)["logits"]
    assert turns == 6
    return [
        (logits[i, sep : end - 1].float(), kwargs["input_ids"][i, sep + 1 : end].long())
        for i, (sep, end) in enumerate(zip(separators, lengths, strict=True))
    ]


def correspondence(intervention, a, b):
    with nn.utils.parametrize.cached():
        return intervention(a.float(), b.float())


def fit(model, train, development, device, loop, region, rank, epochs):
    from pyvene import LowRankRotatedSpaceIntervention

    torch.manual_seed(951030 + rank)
    layer = LowRankRotatedSpaceIntervention(
        embed_dim=train[0][2].shape[-1], low_rank_dimension=rank
    )
    optimizer = torch.optim.AdamW(layer.parameters(), lr=0.008, weight_decay=0)
    batches = [(i, label) for i, row in enumerate(train) for label in row[1]]
    rng = Random(12306)
    losses = []
    for _ in range(epochs):
        rng.shuffle(batches)
        for offset in range(0, len(batches), 4):
            ids, labels = zip(*batches[offset : offset + 4], strict=True)
            rows = interchanged(
                model, layer, loop, region, [train[i] for i in ids], labels, device
            )
            loss = torch.stack(
                [F.cross_entropy(scores, gold) for scores, gold in rows]
            ).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in layer.parameters()
            ):
                raise RuntimeError(
                    "The pyvene alignment did not receive finite gradients"
                )
            assert all(p.grad is None for p in model.parameters())
            optimizer.step()
            losses.append(loss.item())
    metrics = {}
    with torch.no_grad():
        for label in (
            KEY,
            "same_rule_different_answer",
            "different_rule_same_answer",
            "same_rule_same_answer",
        ):
            outcomes = []
            for offset in range(0, len(development), 4):
                batch = development[offset : offset + 4]
                rows = interchanged(
                    model, layer, loop, region, batch, [label] * len(batch), device
                )
                outcomes.extend(
                    (
                        bool(scores.argmax(-1).eq(gold).all()),
                        F.cross_entropy(scores, gold).item(),
                    )
                    for scores, gold in rows
                )
            metrics[label] = {
                "exact": sum(x[0] for x in outcomes),
                "n": len(outcomes),
                "nll": sum(x[1] for x in outcomes) / len(outcomes),
            }
    return layer, {
        "loop": loop,
        "region": region,
        "rank": rank,
        "losses": losses,
        "development": metrics,
    }


def selection_key(row):
    decisive = row["development"][KEY]
    # Exact free-running generation is reserved for the locked confirmation set.
    return (decisive["exact"], -decisive["nll"])


@torch.no_grad()
def native_controls(
    model, layer, random_layer, selected, record, shuffled, donor_label, device, seed
):
    scenes, arms, base, sources, positions = record
    loop, region = selected["loop"], selected["region"]
    where = positions[region]
    a, b = base[loop - 1, where], sources[KEY][loop - 1, where]
    learned = correspondence(layer, a, b)
    matched = torch.randn(a.shape, generator=torch.Generator().manual_seed(seed + 451))
    noise = a.float() + F.normalize(matched, dim=-1) * (learned - a.float()).norm(
        dim=-1, keepdim=True
    )
    shuffled_state = shuffled[3][donor_label][loop - 1, where]
    assert shuffled_state.shape == a.shape
    arms_patches = {
        "das": {loop: (region, learned)},
        "random_subspace": {loop: (region, correspondence(random_layer, a, b))},
        "noise": {loop: (region, noise)},
        "shuffled": {loop: (region, correspondence(layer, a, shuffled_state))},
        "identity": {loop: (region, a)},
        "full": patched(base, sources[KEY], positions, LOOPS, "joint"),
    }
    return cached_choices(
        model, scenes["original"], arms[KEY][1], arms_patches, positions, device
    )


def confirm(model, layer, selected, device, report, reverse=False):
    from pyvene import LowRankRotatedSpaceIntervention

    torch.manual_seed(951030 + selected["rank"])
    width = int(layer.embed_dim)
    random_layer = LowRankRotatedSpaceIntervention(
        embed_dim=width, low_rank_dimension=selected["rank"]
    )
    replication = json.loads((OUT / "replication.json").read_text())["families"]
    name = "das-reverse" if reverse else "das"
    if reverse:
        replication = {"panel": replication["panel"]}
    for family, rows in replication.items():
        seeds = [r["seed"] for r in rows if all(r["controls"].values())]
        ledger = report["confirmation"].setdefault(family, [])
        records = [
            collect(
                model,
                seed,
                device,
                family,
                (KEY, "same_rule_different_answer"),
                reverse,
            )
            for seed in seeds
        ]
        layouts = defaultdict(list)
        for index, record in enumerate(records):
            where = record[4][selected["region"]]
            layouts[where.start, where.stop].append(index)
        rng = Random(43928)
        donors = {}
        shuffled_rules = {}
        for order in layouts.values():
            if len(order) > 1:
                rng.shuffle(order)
                donors.update(zip(order, order[1:] + order[:1], strict=True))
                shuffled_rules.update(
                    (index, offset % 2) for offset, index in enumerate(order)
                )
        if len(donors) != len(records):
            raise ValueError(
                f"Each native token layout needs at least two donors in {family}"
            )
        for index, (seed, record) in enumerate(zip(seeds, records, strict=True)):
            donor_index = donors[index]
            donor_seed = seeds[donor_index]
            difference = shuffled_rules[index]
            if family != "panel":
                difference ^= (seed ^ donor_seed) % 2
            donor_label = KEY if difference else "same_rule_different_answer"
            ledger.append(
                dict(
                    seed=seed,
                    shuffled_donor_seed=donor_seed,
                    shuffled_rule_different=bool(shuffled_rules[index]),
                    **native_controls(
                        model,
                        layer,
                        random_layer,
                        selected,
                        record,
                        records[donor_index],
                        donor_label,
                        device,
                        seed,
                    ),
                )
            )
            save(name, report)
        print(f"confirmation {family} n={len(ledger)}", flush=True)
    report["summaries"] = {
        family: {
            arm: summary(rows, "das", arm)
            for arm in ("full", "random_subspace", "noise", "shuffled", "identity")
        }
        for family, rows in report["confirmation"].items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument("--train", type=int, default=12)
    parser.add_argument("--development", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument(
        "--confirm-only",
        action="store_true",
        help="Reuse the selected alignment checkpoint",
    )
    parser.add_argument(
        "--reverse-panel",
        action="store_true",
        help="Test the selected alignment with panel roles reversed",
    )
    args = parser.parse_args()
    started = perf_counter()
    torch.set_num_threads(3)
    device = torch.device(args.device)
    model = load_mdlarc(load_mdlarc_checkpoint(), 6, device).requires_grad_(False)
    if args.confirm_only or args.reverse_panel:
        from pyvene import LowRankRotatedSpaceIntervention

        report = json.loads((OUT / "das.json").read_text())
        state = torch.load(
            OUT / "das-selected.pt", map_location="cpu", weights_only=True
        )
        selected = report["selected"]
        layer = LowRankRotatedSpaceIntervention(
            embed_dim=int(state["embed_dim"]), low_rank_dimension=selected["rank"]
        )
        layer.load_state_dict(state)
        if args.reverse_panel:
            report = {"selected": selected, "confirmation": {}}
        else:
            report["confirmation"] = {}
        confirm(model, layer, selected, device, report, reverse=args.reverse_panel)
        report["confirmation_seconds"] = perf_counter() - started
        save("das-reverse" if args.reverse_panel else "das", report)
        return
    train_ids = examples(model, 903000, args.train, device)
    dev_ids = examples(model, 904000, args.development, device)
    train = [collect(model, seed, device) for seed in train_ids]
    dev = [collect(model, seed, device) for seed in dev_ids]
    report = {
        "train": train_ids,
        "development": dev_ids,
        "epochs": args.epochs,
        "configs": [],
        "confirmation": {},
    }
    alignments = {}

    def screen(loop, region, rank):
        config = (loop, region, rank)
        if config in alignments:
            return
        layer, row = fit(model, train, dev, device, *config, args.epochs)
        alignments[config] = (layer, row)
        report["configs"].append(row)
        save("das", report)
        print(f"{config}: {row['development'][KEY]}", flush=True)

    for loop in range(1, 7):
        screen(loop, "joint", 16)
    loop, _, _ = max(
        alignments, key=lambda config: selection_key(alignments[config][1])
    )
    for region in ("demos", "query"):
        screen(loop, region, 16)
    _, region, _ = max(
        alignments, key=lambda config: selection_key(alignments[config][1])
    )
    for rank in (4, 64, 128):
        screen(loop, region, rank)
    layer, selected = max(alignments.values(), key=lambda pair: selection_key(pair[1]))
    report["selected"] = {key: selected[key] for key in ("loop", "region", "rank")}
    torch.save(layer.state_dict(), OUT / "das-selected.pt")
    save("das", report)
    confirm(model, layer, selected, device, report)
    report["seconds"] = perf_counter() - started
    save("das", report)


if __name__ == "__main__":
    main()

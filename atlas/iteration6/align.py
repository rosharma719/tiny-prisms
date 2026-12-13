"""Fit family-specific and shared pyvene alignments on frozen recurrent mdlARC."""

import argparse
import json
from collections import Counter
from itertools import combinations
from random import Random
from time import perf_counter

import torch
from pyvene import LowRankRotatedSpaceIntervention
from torch import nn
from torch.nn import functional as F

from atlas.iteration3.donor_transfer import pack, score_batch
from atlas.iteration3.donors import load_mdlarc, load_mdlarc_checkpoint
from atlas.iteration3.trajectory import patched
from atlas.iteration4.factorial import LOOPS, cached_choices
from atlas.iteration5.factorial import FAMILIES, KEY, classify, fixtures, summary
from atlas.iteration5.report import exact_families, wilson

from . import OUT, save

LOOP = 5
SAME = "same_rule_different_answer"
LABELS = (KEY, SAME)


def split(model, family, start, count, device):
    records = []
    proposed = 0
    for seed in range(start, start + 6 * count):
        scenes, arms = fixtures(family, seed)
        tasks = [*scenes.values(), *(donor for donor, _, _ in arms.values())]
        proposed += 1
        if all(row["exact"] for row in score_batch(model, tasks, device)):
            records.append((seed, family, scenes, arms))
        if len(records) == count:
            break
    if len(records) != count:
        raise RuntimeError(f"{family} supplied {len(records)}/{count} qualified pairs")
    return records, proposed


@torch.inference_mode()
def capture(model, records, device):
    from common import encode_context

    collected = []
    for offset in range(0, len(records), 4):
        batch = records[offset : offset + 4]
        tasks = [
            task
            for _, _, scenes, arms in batch
            for task in (scenes["original"], *(arms[label][0] for label in LABELS))
        ]
        args, seps, _ = pack(tasks, device)
        layers = []

        def trace(_module, _args, hidden, captured=layers):
            captured.append(
                hidden.detach().cpu() if len(captured) + 1 in LOOPS else None
            )

        block = model.blocks[model.config.loop_end_layer - 1]
        with block.register_forward_hook(trace):
            model(**args)
        for i, (seed, family, scenes, arms) in enumerate(batch):
            index = i * 3
            end = seps[index] + 1
            _, sep = encode_context([], {"input": tasks[index]["test"][0]["input"]})
            demos = slice(1, end - sep)
            positions = {"joint": slice(1, end), "demos": demos}
            if len(set(seps[index : index + 3])) != 1:
                raise ValueError(
                    "The factorial arms do not have corresponding prefix lengths"
                )

            def recurrent_suffix(row, layers=layers, end=end):
                late = layers[LOOP - 1][row, :end]
                return torch.stack(
                    [
                        torch.zeros_like(late) if layer is None else layer[row, :end]
                        for layer in layers
                    ]
                )

            base = recurrent_suffix(index)
            sources = {
                label: recurrent_suffix(index + j) for j, label in enumerate(LABELS, 1)
            }
            collected.append((seed, family, scenes, arms, base, sources, positions))
    return collected


def lowrank(width, rank):
    return LowRankRotatedSpaceIntervention(embed_dim=width, low_rank_dimension=rank)


class Alignment(nn.Module):
    def __init__(self, kind, width, rank, families):
        super().__init__()
        self.kind = kind
        self.primary = lowrank(width, rank if kind == "fixed" else rank // 2)
        if kind == "residual":
            self.residuals = nn.ModuleDict(
                {family: lowrank(width, rank // 2) for family in families}
            )
        if kind == "context":
            self.second = lowrank(width, rank // 2)
            self.gate = nn.Linear(width, 2)

    def forward(self, base, source, context, family):
        first = self.primary(base, source)
        if self.kind == "context":
            other = self.second(base, source)
            weights = self.gate(context).softmax(-1)
            return base + weights[0] * (first - base) + weights[1] * (other - base)
        if self.kind == "residual" and family in self.residuals:
            basis = self.primary.rotate_layer.weight
            delta = source - base
            complement = delta - (delta @ basis) @ basis.T
            residual = self.residuals[family](torch.zeros_like(delta), complement)
            return first + residual - (residual @ basis) @ basis.T
        return first


def objectives(model, layer, batch, device):
    tasks = [
        {
            "train": row[2]["original"]["train"],
            "test": row[2]["alternate" if label == KEY else "original"]["test"],
        }
        for row, label in batch
    ]
    args, separators, ends = pack(tasks, device)
    step = 0

    def intervene(_module, _args, hidden):
        nonlocal step
        step += 1
        if step != LOOP:
            return None
        result = hidden.clone()
        with nn.utils.parametrize.cached():
            for i, (row, label) in enumerate(batch):
                _, family, _, _, _, sources, positions = row
                where = positions["joint"]
                base = hidden[i, where].float().cpu()
                source = sources[label][LOOP - 1, where].clone().float()
                context = hidden[i, positions["demos"]].float().cpu().mean(0)
                result[i, where] = layer(base, source, context, family).to(hidden)
        return result

    block = model.blocks[model.config.loop_end_layer - 1]
    with block.register_forward_hook(intervene):
        logits = model(**args)["logits"]
    return torch.stack(
        [
            F.cross_entropy(
                logits[i, sep : end - 1].float(),
                args["input_ids"][i, sep + 1 : end].long(),
            )
            for i, (sep, end) in enumerate(zip(separators, ends, strict=True))
        ]
    ).mean()


def fit(model, rows, device, rank, epochs, kind, name):
    families = sorted({row[1] for row in rows})
    layer = Alignment(kind, rows[0][4].shape[-1], rank, families)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=0.008, weight_decay=0)
    rng = Random(7355)
    examples = [(row, label) for row in rows for label in LABELS]
    losses = []
    for _ in range(epochs):
        rng.shuffle(examples)
        for i in range(0, len(examples), 8):
            loss = objectives(model, layer, examples[i : i + 8], device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not torch.isfinite(loss) or any(
                p.grad is not None and not torch.isfinite(p.grad).all()
                for p in layer.parameters()
            ):
                raise RuntimeError(f"Non-finite alignment update for {name}")
            optimizer.step()
            losses.append(loss.item())
    assert all(p.grad is None for p in model.parameters())
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(layer.state_dict(), OUT / f"{name}.pt")
    print(
        f"{name}: {len(losses)} updates, loss {losses[0]:.4f} → {losses[-1]:.4f}",
        flush=True,
    )
    return layer.eval(), losses


@torch.no_grad()
def run_case(model, row, layers, heldout, device):
    seed, family, scenes, arms, base, sources, positions = row
    where = positions["joint"]
    a = base[LOOP - 1, where].float()
    b = sources[KEY][LOOP - 1, where].float()
    context = base[LOOP - 1, positions["demos"]].float().mean(0)
    treatments = {
        "identity": {LOOP: ("joint", a)},
        "full": patched(base, sources[KEY], positions, LOOPS, "joint"),
    }
    for name, layer in layers.items():
        route = None if name.endswith("-shared-only") else family
        with nn.utils.parametrize.cached():
            treatment = layer(a, b, context, route)
        treatments[name] = {LOOP: ("joint", treatment)}
    # Match the withheld shared intervention's realized displacement per token.
    reference = treatments.get(
        f"hold-{heldout}-shared", treatments[f"individual-{family}"]
    )[LOOP][1]
    rng = torch.Generator().manual_seed(seed + 301)
    direction = F.normalize(torch.randn(a.shape, generator=rng), dim=-1)
    treatments["noise"] = {
        LOOP: ("joint", a + direction * (reference - a).norm(dim=-1, keepdim=True))
    }
    predictions = cached_choices(
        model, scenes["original"], arms[KEY][1], treatments, positions, device
    )
    return {"seed": seed, **predictions}


@torch.no_grad()
def geometry(individual):
    bases = {
        family: layer.primary.rotate_layer.weight.double()
        for family, layer in individual.items()
    }
    result = {}
    for a, b in combinations(bases, 2):
        singular = torch.linalg.svdvals(bases[a].T @ bases[b]).clamp(0, 1)
        result[f"{a}/{b}"] = {
            "overlap": singular.square().mean().item(),
            "principal_angles_deg": singular.acos().rad2deg().tolist(),
        }
    return result


def reports(ledger):
    arms = {}
    for family, rows in ledger["cases"].items():
        outcomes = {}
        for key in rows[0]:
            if key != "seed" and all(key in row for row in rows):
                labels = Counter(classify(row[key]) for row in rows)
                outcomes[key] = {
                    "n": len(rows),
                    "outcomes": labels,
                    "wilson_95": wilson(labels["alternate"], len(rows)),
                }
        arms[family] = outcomes
    ledger["outcomes"] = arms
    ledger["withheld"] = {}
    for treatment in ("shared", "residual", "context"):
        comparisons, effects = {}, []
        for family in ledger["holdouts"]:
            rows = ledger["cases"][family]
            result = summary(rows, f"hold-{family}-{treatment}", "random")
            comparisons[family] = result
            effects.append(
                (result["treatment_only"] - result["control_only"]) / result["n"]
            )
        ledger["withheld"][treatment] = {
            "vs_random": comparisons,
            "across_families": exact_families(effects),
        }
    for pair, row in ledger["geometry"].items():
        a, b = pair.split("/")
        row["a_to_b"] = arms[b][f"individual-{a}"]["outcomes"]["alternate"] / len(
            ledger["cases"][b]
        )
        row["b_to_a"] = arms[a][f"individual-{b}"]["outcomes"]["alternate"] / len(
            ledger["cases"][a]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--train", type=int, default=12)
    parser.add_argument("--test", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--shared-epochs", type=int, default=2)
    parser.add_argument(
        "--holdouts", choices=FAMILIES, nargs="+", default=("reflection", "color-swap")
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if len(set(args.holdouts)) < 2 or len(set(args.holdouts)) != len(args.holdouts):
        parser.error("--holdouts requires at least two distinct families")
    if args.rank < 2 or args.rank % 2:
        parser.error("--rank must be a positive even rank")
    torch.set_num_threads(3)
    torch.manual_seed(605550)
    started = perf_counter()
    device = torch.device(args.device)
    model = load_mdlarc(load_mdlarc_checkpoint(), 6, device).requires_grad_(False)
    ledger = {
        "splits": {},
        "fits": {},
        "cases": {},
        "rank": args.rank,
        "epochs": args.epochs,
        "loop": LOOP,
    }
    if args.resume:
        ledger = json.loads((OUT / "align.json").read_text())
        if (ledger["rank"], ledger["epochs"]) != (args.rank, args.epochs):
            raise ValueError(
                "The saved alignments must use the requested individual rank and epochs"
            )
    ledger.update(holdouts=list(args.holdouts), shared_epochs=args.shared_epochs)
    train, test = {}, {}
    for i, family in enumerate(FAMILIES):
        if family in ledger["splits"]:
            train[family] = [
                (seed, family, *fixtures(family, seed))
                for seed in ledger["splits"][family]["train"]
            ]
            test[family] = [
                (seed, family, *fixtures(family, seed))
                for seed in ledger["splits"][family]["test"]
            ]
            continue
        train[family], proposed = split(
            model, family, 960000 + i * 1000, args.train, device
        )
        test[family], test_proposed = split(
            model, family, 970000 + i * 1000, args.test, device
        )
        ledger["splits"][family] = {
            "train": [r[0] for r in train[family]],
            "test": [r[0] for r in test[family]],
            "train_proposed": proposed,
            "test_proposed": test_proposed,
        }
        print(family, "qualified train/test", args.train, args.test, flush=True)
    train = {family: capture(model, rows, device) for family, rows in train.items()}
    width = train[FAMILIES[0]][0][4].shape[-1]
    random = Alignment("fixed", width, args.rank, ())

    def learn(name, rows, kind, epochs):
        if args.resume and name in ledger["fits"]:
            layer = Alignment(kind, width, args.rank, sorted({row[1] for row in rows}))
            layer.load_state_dict(
                torch.load(OUT / f"{name}.pt", weights_only=True, map_location="cpu")
            )
            return layer.eval()
        layer, ledger["fits"][name] = fit(
            model, rows, device, args.rank, epochs, kind, name
        )
        save("align", ledger)
        return layer

    individual = {
        family: learn(f"individual-{family}", train[family], "fixed", args.epochs)
        for family in FAMILIES
    }
    ledger["geometry"] = geometry(individual)
    shared = {}
    for holdout in args.holdouts:
        rows = [
            row
            for family, values in train.items()
            if family != holdout
            for row in values
        ]
        for treatment, kind in (
            ("shared", "fixed"),
            ("residual", "residual"),
            ("context", "context"),
        ):
            name = f"hold-{holdout}-{treatment}"
            shared[name] = learn(name, rows, kind, args.shared_epochs)
    fixed = {"random": random, **{f"individual-{k}": v for k, v in individual.items()}}
    for family, fixtures_for_family in test.items():
        ledger["cases"][family] = []
        applicable = {
            name: layer
            for name, layer in shared.items()
            if name.startswith(f"hold-{family}-")
        }
        # Evaluate the specialized residual against its shared-only counterpart on familiar scenes.
        familiar = next(holdout for holdout in args.holdouts if holdout != family)
        residual = f"hold-{familiar}-residual"
        for row in capture(model, fixtures_for_family, device):
            ledger["cases"][family].append(
                run_case(
                    model,
                    row,
                    {
                        **fixed,
                        **applicable,
                        residual: shared[residual],
                        residual + "-shared-only": shared[residual],
                    },
                    family,
                    device,
                )
            )
            save("align", ledger)
        print(family, len(ledger["cases"][family]), "test cases decoded", flush=True)
    reports(ledger)
    ledger["seconds"] = perf_counter() - started
    save("align", ledger)


if __name__ == "__main__":
    main()

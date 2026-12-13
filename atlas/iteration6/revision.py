"""Probe competing rotations under ambiguous and disambiguating evidence."""

import argparse
from random import Random
from statistics import mean
from time import perf_counter

import torch

from atlas.iteration3.donor_transfer import score_batch
from atlas.iteration3.donors import load_mdlarc, load_mdlarc_checkpoint
from atlas.iteration3.trajectory import forward, patched
from atlas.iteration4.factorial import cached_choices, panel

from . import save

RULES = (1, 3, 2)


def rotate(grid, turns):
    for _ in range(turns):
        grid = [list(row) for row in zip(*grid[::-1], strict=True)]
    return grid


def outcomes(grid):
    return [rotate(grid, turns) for turns in RULES]


def inputs(seed):
    rng = Random(seed)
    target = seed % 2
    opposite = 1 - target

    def invariant():
        a, b, c = rng.sample(range(10), 3)
        return [[a, b, a], [b, c, b], [a, b, a]]

    def distinct():
        while True:
            value = panel(rng)
            if len({str(grid) for grid in outcomes(value)}) == 3:
                return value

    a, neutral, neutral_last = (invariant() for _ in range(3))
    while True:
        x, y, z, u, v = rng.sample(range(10), 5)
        partial = [[x, y, z], [u, v, u], [z, y, x]]
        if outcomes(partial)[0] != outcomes(partial)[2]:
            break
    disambiguation, query = distinct(), distinct()
    while True:
        donor_query = distinct()
        if not any(item in outcomes(query) for item in outcomes(donor_query)):
            break

    def support(grids, rule):
        return [{"input": grid, "output": outcomes(grid)[rule]} for grid in grids]

    stages = {
        "A": support((a,), target),
        "AA": support((a, neutral), target),
        "AP": support((a, partial), target),
        "AAA": support((a, neutral, neutral_last), target),
        "APA": support((a, partial, neutral_last), target),
        "APD": support((a, partial, disambiguation), target),
        "DPA": support((disambiguation, partial, a), target),
        **{
            f"anchor-{rule}": support((a, partial, disambiguation), rule)
            for rule in range(3)
        },
    }
    answers = outcomes(query)
    episodes = {
        label: [
            {"train": demos, "test": [{"input": query, "output": answer}]}
            for answer in answers
        ]
        for label, demos in stages.items()
    }
    donors = [
        {
            "train": stages[f"anchor-{rule}"],
            "test": [{"input": donor_query, "output": outcomes(donor_query)[rule]}],
        }
        for rule in (target, opposite)
    ]
    assert len(set(map(str, outcomes(a)))) == 1
    assert outcomes(partial)[0] == outcomes(partial)[1] != outcomes(partial)[2]
    return target, episodes, donors


def probability(rows):
    logits = torch.tensor([-row["nll"] * row["target_tokens"] for row in rows])
    return {
        "mass": logits.softmax(0).tolist(),
        "winner": logits.argmax().item(),
        "exact": [i for i, row in enumerate(rows) if row["exact"]],
    }


def sweep(checkpoint, cases, device, report):
    for depth in range(1, 7):
        model = load_mdlarc(checkpoint, depth, device).requires_grad_(False)
        results = []
        for seed, (target, episodes, _) in cases:
            names = list(episodes)
            results_for_seed = {}
            for start in range(0, len(names), 3):
                batch = names[start : start + 3]
                scores = score_batch(
                    model, [task for name in batch for task in episodes[name]], device
                )
                for i, name in enumerate(batch):
                    results_for_seed[name] = probability(scores[3 * i : 3 * i + 3])
            results.append(
                {"seed": seed, "target": target, "conditions": results_for_seed}
            )
        report["depth"][depth] = results
        save("revision", report)
        print("evidence exit", depth, "scenes", len(results), flush=True)
        del model


@torch.inference_mode()
def trace_interventions(model, cases, device, report):
    for seed, (target, episodes, donors) in cases:
        receiver = episodes["APA"][target]
        candidate = {
            "target": receiver["test"][0]["output"],
            "competing": episodes["APA"][1 - target]["test"][0]["output"],
            "eliminated": episodes["APA"][2]["test"][0]["output"],
            "donor_target": donors[0]["test"][0]["output"],
            "donor_competing": donors[1]["test"][0]["output"],
        }
        _, _, base, positions = forward(model, receiver, device)
        states = [forward(model, donor, device)[2] for donor in donors]
        interventions = {
            "identity": patched(base, base, positions, (5,), "demos"),
            "matched_noise": patched(
                base,
                states[0],
                positions,
                (5,),
                "demos",
                torch.Generator().manual_seed(seed + 739),
            ),
            "target_query": patched(base, states[0], positions, (5,), "query"),
            "target_joint": patched(base, states[0], positions, (5, 6), "joint"),
        }
        for loop in (1, 3, 5):
            for name, source in zip(("target", "competing"), states, strict=True):
                interventions[f"{name}_demo_{loop}"] = patched(
                    base, source, positions, (loop,), "demos"
                )
        choices = cached_choices(
            model, receiver, candidate, interventions, positions, device
        )
        anchor = torch.stack(
            [
                forward(model, episodes[f"anchor-{rule}"][rule], device)[2][
                    :, positions["query"], :
                ]
                .float()
                .cpu()
                for rule in range(3)
            ]
        )
        coordinates = {}
        for label in ("AAA", "APA", "APD", "DPA"):
            _, _, features, _ = forward(model, episodes[label][target], device)
            current = features[:, positions["query"], :].float().cpu()
            axes = (anchor[:2] - anchor[2]).flatten(2).permute(1, 2, 0)
            delta = (current - anchor[2]).flatten(1)
            # Affine coordinates relative to all three same-scene coherent anchors.
            fit = torch.linalg.lstsq(axes, delta.unsqueeze(-1)).solution.squeeze(-1)
            residual = delta - (axes @ fit.unsqueeze(-1)).squeeze(-1)
            coordinates[label] = {
                "coefficients": torch.cat(
                    (fit, 1 - fit.sum(-1, keepdim=True)), dim=1
                ).tolist(),
                "relative_residual": (
                    residual.norm(dim=-1) / delta.norm(dim=-1).clamp_min(1e-8)
                ).tolist(),
            }
        report["causal"].append(
            {
                "seed": seed,
                "target": target,
                "outputs": choices,
                "query_state": coordinates,
            }
        )
        save("revision", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="mps", choices=("mps", "cpu"))
    p.add_argument("--cases", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(3)
    device = torch.device(args.device)
    begin = perf_counter()
    checkpoint = load_mdlarc_checkpoint()
    cases = [(seed, inputs(seed)) for seed in range(980000, 980000 + args.cases)]
    report = {"depth": {}, "causal": []}
    sweep(checkpoint, cases, device, report)
    model = load_mdlarc(checkpoint, 6, device).requires_grad_(False)
    trace_interventions(model, cases, device, report)
    report["trace_summary"] = {
        key: {
            label: sum(label in r["outputs"][key]["matches"] for r in report["causal"])
            for label in (
                "target",
                "competing",
                "eliminated",
                "donor_target",
                "donor_competing",
            )
        }
        for key in report["causal"][0]["outputs"]
    }
    report["depth_summary"] = {
        depth: {
            label: {
                "target_mass": mean(
                    r["conditions"][label]["mass"][r["target"]] for r in records
                ),
                "half_turn_mass": mean(
                    r["conditions"][label]["mass"][2] for r in records
                ),
                "target_exact": sum(
                    r["target"] in r["conditions"][label]["exact"] for r in records
                ),
            }
            for label in records[0]["conditions"]
        }
        for depth, records in report["depth"].items()
    }
    report["seconds"] = perf_counter() - begin
    save("revision", report)


if __name__ == "__main__":
    main()

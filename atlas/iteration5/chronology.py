"""Measure mdlARC's rule preference under conflicting and accumulating evidence."""

import argparse
import json
from itertools import product
from time import perf_counter

import torch
import torch.nn.functional as F

from atlas.iteration3.donor_transfer import score_batch
from atlas.iteration3.donors import load_mdlarc, load_mdlarc_checkpoint
from atlas.iteration3.trajectory import forward

from . import OUT, save
from .das import correspondence
from .factorial import KEY, fixtures


def evidence(scenes):
    a, b = scenes["original"], scenes["alternate"]
    for count in (1, 2, 3):
        for votes in product((0, 1), repeat=count):
            demonstrations = [
                scenes[("original", "alternate")[vote]]["train"][i]
                for i, vote in enumerate(votes)
            ]
            yield (
                "".join(map(str, votes)),
                [{"train": demonstrations, "test": row["test"]} for row in (a, b)],
            )


def margin(original, alternate):
    target_a, target_b = original["target"], alternate["target"]
    first = int(torch.where(target_a != target_b)[0][0])
    logits = original["output_logits"][first]
    if (logits - alternate["output_logits"][first]).abs().max().item() > 0.25:
        raise ValueError("First divergent token was sensitive to the unread answer")
    return {
        "first_color_log_odds": (
            logits[target_b[first]] - logits[target_a[first]]
        ).item(),
        "mean_log_prob_margin": original["nll"] - alternate["nll"],
        "original_exact": original["exact"],
        "alternate_exact": alternate["exact"],
    }


def rule_coordinate(coordinates, reference_a, reference_b):
    direction = (reference_b - reference_a).flatten(1)
    delta = (coordinates - reference_a).flatten(1)
    length2 = direction.square().sum(1).clamp_min(1e-12)
    progress = (direction * delta).sum(1) / length2
    residual = (delta - progress[:, None] * direction).norm(dim=1) / length2.sqrt()
    return {
        "alignment_coordinate": progress.tolist(),
        "relative_residual": residual.tolist(),
    }


@torch.no_grad()
def project(device, count):
    from pyvene import LowRankRotatedSpaceIntervention

    stats = json.loads((OUT / "statistics.json").read_text())
    if not stats["das"]["gates"]["scene_gate"]:
        print(
            "The scene gate failed. Rule-state and convergence probes are conditional on that gate."
        )
        return
    setup = json.loads((OUT / "das.json").read_text())["selected"]
    state = torch.load(OUT / "das-selected.pt", weights_only=True, map_location="cpu")
    layer = LowRankRotatedSpaceIntervention(
        embed_dim=int(state["embed_dim"]), low_rank_dimension=setup["rank"]
    )
    layer.load_state_dict(state)
    selected_loop, region = setup["loop"], setup["region"]
    checkpoint = load_mdlarc_checkpoint()
    full_model = load_mdlarc(checkpoint, 6, device).requires_grad_(False)
    records, interventions = [], []
    with torch.nn.utils.parametrize.cached():
        for seed in range(909000, 909000 + count):
            scenes, arms = fixtures("panel", seed)
            hypotheses = {}
            for votes, pair in evidence(scenes):
                _, _, hidden, positions = forward(full_model, pair[0], device)
                hidden = hidden.cpu()
                views = {
                    name: layer.rotate_layer(hidden[:, positions[name]].float())
                    for name in dict.fromkeys((region, "query"))
                }
                hypotheses[votes] = (
                    pair,
                    hidden,
                    positions[region],
                    views,
                )
            _, _, source, _ = forward(full_model, arms[KEY][0], device)
            source = source.cpu()
            for votes, (pair, hidden, tokens, coordinates) in hypotheses.items():
                reference_a = hypotheses["0" * len(votes)][3]
                reference_b = hypotheses["1" * len(votes)][3]
                record = {
                    "seed": seed,
                    "votes": votes,
                    "positions": {
                        name: rule_coordinate(
                            view, reference_a[name], reference_b[name]
                        )
                        for name, view in coordinates.items()
                    },
                }
                records.append(record)
                if len(votes) == 3 and votes.count("1") == 2:
                    original = hidden[selected_loop - 1, tokens]
                    donor = source[selected_loop - 1, tokens]
                    patch = {
                        selected_loop: (region, correspondence(layer, original, donor))
                    }
                    interventions.append((seed, votes, pair, patch))
    del full_model
    outcomes = []
    for loop in range(selected_loop, 7):
        model = load_mdlarc(checkpoint, loop, device).requires_grad_(False)
        for seed, votes, pair, patch in interventions:
            arms = {}
            for label, patches in (("clean", None), ("das", patch)):
                scores = []
                for task in pair:
                    logits, target, _, _ = forward(
                        model, task, device, patches=patches, capture=False
                    )
                    scores.append(
                        {
                            "target": target,
                            "output_logits": logits,
                            "nll": F.cross_entropy(logits, target).item(),
                            "exact": bool(logits.argmax(-1).eq(target).all()),
                        }
                    )
                arms[label] = margin(*scores)
            outcomes.append({"depth": loop, "seed": seed, "votes": votes, **arms})
        del model
    save(
        "chronology-das",
        {"setup": setup, "projections": records, "intervention": outcomes},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--cases", type=int, default=6)
    parser.add_argument("--project-das", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    device = torch.device(args.device)
    if args.project_das:
        project(device, args.cases)
        return
    started = perf_counter()
    checkpoint = load_mdlarc_checkpoint()
    tasks = [
        (family, seed, list(evidence(fixtures(family, seed)[0])))
        for family in ("panel", "reflection")
        for seed in range(909000, 909000 + args.cases)
    ]
    report = {"loops": {}}
    for loop in range(1, 7):
        model = load_mdlarc(checkpoint, loop, device).requires_grad_(False)
        records = []
        for family, seed, conditions in tasks:
            rows = []
            for start in range(0, len(conditions), 4):
                batch = conditions[start : start + 4]
                scores = score_batch(
                    model, [task for _, pair in batch for task in pair], device
                )
                for idx, (votes, _) in enumerate(batch):
                    rows.append(
                        dict(votes=votes, **margin(*scores[2 * idx : 2 * idx + 2]))
                    )
            records.append({"family": family, "seed": seed, "conditions": rows})
        del model
        report["loops"][loop] = records
        report["seconds"] = perf_counter() - started
        save("chronology", report)
        print(
            f"loop {loop}: {sum(len(x['conditions']) for x in records)} evidence variants",
            flush=True,
        )


if __name__ == "__main__":
    main()

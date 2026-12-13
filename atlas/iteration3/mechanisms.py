"""Probe recurrence and intervene on query-boundary states in released mdlARC."""

import argparse
from copy import deepcopy
import json
from random import Random
from time import perf_counter

import torch
import torch.nn.functional as F

from .donor_transfer import score_batch
from .donors import load_mdlarc, load_mdlarc_checkpoint
from .transfer_data import OUT, write_json


def recode(grid, palette, flip=False):
    return [[palette[c] for c in (row[::-1] if flip else row)] for row in grid]


def surface(task, seed):
    colors = [0, *Random(seed).sample(list(range(1, 10)), 9)]
    return {s: [{"input": recode(row["input"], colors, True),
                 "output": recode(row["output"], colors, True)} for row in task[s]]
            for s in ("train", "test")}


def edit_rule(task, conflicting=False):
    """Keep the query fixed and teach a post-transformation color swap in demos."""
    clone = deepcopy(task)
    colors = [c for row in task["test"][0]["output"] for c in row if c]
    possible = {c for pair in task["train"] for row in pair["output"] for c in row}
    if not colors or not any(c in possible for c in colors):
        return None
    a = next(c for c in colors if c in possible)
    b = next(c for c in range(1, 10) if c != a and c not in possible) if len(possible) < 9 else (a % 9 + 1)
    palette = list(range(10))
    palette[a], palette[b] = b, a
    demos = clone["train"][-1:] if conflicting else clone["train"]
    for pair in demos + clone["test"]:
        pair["output"] = recode(pair["output"], palette)
    return clone


def probe(clean, transformed, families, fit):
    family_names = sorted(set(families))
    label = torch.tensor([family_names.index(f) for f in families])
    results = []
    for layer in range(clean.shape[1]):
        train_features = F.normalize(clean[fit, layer])
        representatives = F.normalize(torch.stack([train_features[label[fit] == i].mean(0)
                                                    for i in range(len(family_names))]))
        scored = {}
        for name, states in (("identity", clean), ("color_reflection", transformed)):
            logits = F.normalize(states[~fit, layer]) @ representatives.T
            scored[name] = logits.argmax(-1).eq(label[~fit]).float().mean().item()
        invariance = F.cosine_similarity(clean[~fit, layer], transformed[~fit, layer])
        shuffled = F.cosine_similarity(clean[~fit, layer], transformed[~fit, layer].roll(1, 0))
        results.append(dict(loop=layer+1, chance=1/len(family_names), **scored,
                            paired_cos=invariance.mean().item(), shuffled_cos=shuffled.mean().item()))
    return results


def counterfactual(model, tasks, device):
    rows = []
    generator = torch.Generator().manual_seed(41804)
    for key, task in tasks.items():
        edited = edit_rule(task)
        if edited is None:
            continue
        conflict = edit_rule(task, conflicting=True)
        original, rewrite, mixed = score_batch(model, [task, edited, conflict], device, trace=True)
        divergence = (original["target"] != rewrite["target"]).nonzero().flatten()
        if not len(divergence):
            continue
        i = int(divergence[0])
        a = int(original["target"][i])
        b = int(rewrite["target"][i])

        def log_odds(scores):
            return float(scores["output_logits"][i, b] - scores["output_logits"][i, a])

        # Pointwise intervention after the second recurrence. The answer prefixes through i-1 agree.
        noise = torch.randn(original["states"][1].shape, generator=generator)
        direction = rewrite["states"][1] - original["states"][1]
        control = original["states"][1] + direction.norm() * F.normalize(noise, dim=0)
        donor_state, control_state = rewrite["states"][1:2], control[None]
        passed, noise_pass, identity = (
            score_batch(model, [task], device, patch_at=2, value=state)[0]
            for state in (donor_state, control_state, original["states"][1:2])
        )
        rows.append(dict(task=key, family=task["family"], first_divergence=i,
                         original=log_odds(original), coherent_edit=log_odds(rewrite),
                         contradictory_last_demo=log_odds(mixed), identity_patch=log_odds(identity),
                         trained_state_patch=log_odds(passed), matched_norm_noise=log_odds(noise_pass),
                         coherent_state_distance=(rewrite["states"]-original["states"]).norm(dim=-1).tolist(),
                         contradiction_state_distance=(mixed["states"]-original["states"]).norm(dim=-1).tolist()))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    args = parser.parse_args()
    torch.set_num_threads(3)
    device = torch.device(args.device)
    started = perf_counter()
    model = load_mdlarc(load_mdlarc_checkpoint(), 6, device)
    all_tasks = json.loads((OUT / "arc-mini-screened.json").read_text())
    keys = [k for k in all_tasks if int(k.rsplit("-", 1)[1]) < 4][:32]
    clean, invariant = [], []
    for key in keys:
        task = all_tasks[key]
        first, second = score_batch(model, [task, surface(task, 41803)], device, trace=True)
        clean.append(first["states"])
        invariant.append(second["states"])
    fit = torch.tensor([int(k.rsplit("-", 1)[1]) < 2 for k in keys])
    probes = probe(torch.stack(clean), torch.stack(invariant), [all_tasks[k]["family"] for k in keys], fit)
    interventions = counterfactual(model, {k: all_tasks[k] for k in keys if k.endswith("-03")}, device)
    write_json("mechanisms.json", dict(probe=probes, interventions=interventions,
                                      seconds=perf_counter()-started))
    print("Probe cases", len(keys), "causal comparisons", len(interventions), flush=True)


if __name__ == "__main__":
    main()

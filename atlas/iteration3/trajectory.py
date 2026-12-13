"""Trace and patch recurrent mdlARC states over demonstrations and query tokens."""

import argparse
from copy import deepcopy
import json
from random import Random
from time import perf_counter

import torch
import torch.nn.functional as F

from .donor_transfer import pack
from .donors import load_mdlarc, load_mdlarc_checkpoint
from .mechanisms import edit_rule, recode
from .transfer_data import OUT, write_json

WINDOWS = {"early": (1, 2), "late": (5, 6), "all": tuple(range(1, 7))}
REGIONS = ("demos", "query", "joint")


@torch.inference_mode()
def forward(model, task, device, patches=None, capture=True):
    from common import encode_context

    args, (sep,), (end,) = pack([task], device)
    _, query_sep = encode_context([], {"input": task["test"][0]["input"]})
    demo_end = sep - query_sep + 1
    if demo_end <= 1 or demo_end > sep:
        raise ValueError("Could not locate both demonstration and query tokens")
    positions = {"demos": slice(1, demo_end), "query": slice(demo_end, sep+1), "joint": slice(1, sep+1)}
    states = []

    def capture_loop(_module, _inputs, hidden):
        loop = len(states) + 1
        states.append(hidden[0, :sep+1].detach() if capture else None)
        if patches and loop in patches:
            region, value = patches[loop]
            hidden = hidden.clone()
            hidden[0, positions[region], :] = value.to(hidden)
            return hidden
        return None

    block = model.blocks[model.config.loop_end_layer - 1]
    with block.register_forward_hook(capture_loop):
        outputs = model(**args)
    scores = outputs["logits"][0, sep:end-1].float().cpu()
    targets = args["input_ids"][0, sep+1:end].cpu()
    return scores, targets, (torch.stack(states) if capture else None), positions


def patched(original, altered, poses, loops, region, generator=None):
    where = poses[region]
    patches = {}
    for loop in loops:
        a, b = original[loop-1, where], altered[loop-1, where]
        if generator is not None:
            noise = torch.randn(a.shape, generator=generator).to(a.device)
            displacement = (b.float()-a.float()).norm(dim=-1, keepdim=True)
            b = a.float() + displacement * F.normalize(noise, dim=-1)
        patches[loop] = region, b
    return patches


def causal_case(model, task, edited, device, seed):
    clean, reference, orig_states, poses = forward(model, task, device)
    coherent, counter, edited_states, _ = forward(model, edited, device)
    diverge = torch.where(reference != counter)[0]
    if not len(diverge):
        return None
    pos = diverge[0].item()
    a, b = reference[pos], counter[pos]

    def log_odds(scores):
        return (scores[pos, b] - scores[pos, a]).item()

    with_edit_suffix = {"train": task["train"], "test": edited["test"]}
    same_prefix, _, _, _ = forward(model, with_edit_suffix, device, capture=False)
    # Verify that the intervention endpoint agrees when the unread suffix changes.
    leak = (same_prefix[pos]-clean[pos]).abs().max().item()
    if leak > .15:
        raise ValueError(f"Noncausal answer suffix sensitivity: {leak}")
    conflicts = {}
    for label, index in (("first", 0), ("last", -1)):
        mixed = deepcopy(task)
        mixed["train"][index] = edited["train"][index]
        conflicts[label] = log_odds(forward(model, mixed, device, capture=False)[0])
    identity = patched(orig_states, orig_states, poses, WINDOWS["all"], "joint")
    identity_scores, *_ = forward(model, task, device, identity, capture=False)
    rows = []
    generator = torch.Generator().manual_seed(seed)
    for window, loops in WINDOWS.items():
        for region in REGIONS:
            entry = dict(window=window, region=region, positions=poses[region].stop - poses[region].start)
            for treatment, control in (("coherent_patch", None), ("noise", generator)):
                patch = patched(orig_states, edited_states, poses, loops, region, control)
                scores, *_ = forward(model, task, device, patch, capture=False)
                entry[treatment] = log_odds(scores)
            rows.append(entry)
    return dict(original=log_odds(clean), coherent=log_odds(coherent),
                conflict=conflicts, identity=log_odds(identity_scores), shared_prefix_drift=leak,
                formula="log p(edited color) - log p(original color) at first divergence",
                interventions=rows)


def recolor(task, seed):
    colors = [0, *Random(seed).sample(list(range(1, 10)), 9)]
    return {split: [dict(input=recode(pair["input"], colors), output=recode(pair["output"], colors))
                    for pair in task[split]] for split in ("train", "test")}


def vector(model, task, device):
    _, _, states, poses = forward(model, task, device)
    return torch.stack([states[:, region, :].float().mean(dim=1).cpu()
                        for label, region in poses.items() if label != "joint"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument("--cases", type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(3)
    device = torch.device(args.device)
    started = perf_counter()
    model = load_mdlarc(load_mdlarc_checkpoint(), 6, device)
    source = json.loads((OUT / "arc-mini-screened.json").read_text())
    seeds = (61921, 61922)
    candidates = [(k, task) for k, task in source.items() if k.endswith("-06")]
    selected = [(k, t, e) for k, t in candidates if (e := edit_rule(t)) is not None][:args.cases]
    vectors, results = [], []
    pools = ("demos", "query")
    for index, (key, original, edited) in enumerate(selected):
        independent = source[key.removesuffix("-06") + "-07"]
        states = [
            vector(model, original, device),
            vector(model, recolor(original, seeds[0]+index), device),
            vector(model, independent, device),
            vector(model, edited, device),
        ]
        vectors.append(torch.stack(states))
        row = causal_case(model, original, edited, device, seeds[1]+index)
        if row:
            results.append(dict(case=key, family=original["family"], **row))
        print(key, "trajectory", len(results), f"{perf_counter()-started:.1f}s", flush=True)
        write_json("trajectory.json", dict(rows=results, seconds=perf_counter()-started))
    pooled = torch.stack(vectors)
    baseline = pooled[:, 0]
    distances = []
    for i, pool in enumerate(pools):
        for loop in range(6):
            clean = baseline[:, i, loop]
            values = {label: F.cosine_similarity(clean, other).mean().item()
                      for label, other in (
                          ("color_relabeling", pooled[:, 1, i, loop]),
                          ("independent_generator_draw", pooled[:, 2, i, loop]),
                          ("coherent_rule_edit", pooled[:, 3, i, loop]),
                          ("different_generator", baseline[:, i, loop].roll(1, 0)),
                      )}
            distances.append(dict(pool=pool, loop=loop+1, **values))
    write_json("trajectory.json", dict(rows=results, similarity=distances, seconds=perf_counter()-started))


if __name__ == "__main__":
    main()

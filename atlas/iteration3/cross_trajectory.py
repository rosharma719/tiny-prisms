"""Test late recurrent edit directions on separate scenes from the same generator."""

from copy import deepcopy
import json
from time import perf_counter

import torch
import torch.nn.functional as F

from .donors import load_mdlarc, load_mdlarc_checkpoint
from .mechanisms import edit_rule, recode
from .trajectory import forward
from .transfer_data import OUT, write_json


def changed_colors(original, edit):
    for left, right in zip(original["test"][0]["output"], edit["test"][0]["output"], strict=True):
        for a, b in zip(left, right, strict=True):
            if a != b:
                return a, b
    raise ValueError("Counterfactual query retained its output")


def edit_scene(task, a, b):
    """Re-express an independent scene with a matching active intervention color."""
    original = deepcopy(task)
    query = original["test"][0]
    demos = {c for pair in original["train"] for row in pair["output"] for c in row if c}
    shared = sorted(demos & {c for row in query["output"] for c in row})
    if not shared:
        return None
    color = a if a in shared else shared[0]
    align = list(range(10))
    align[color], align[a] = a, color
    for pair in [*original["train"], *original["test"]]:
        for field in ("input", "output"):
            pair[field] = recode(pair[field], align)
    alternate = deepcopy(original)
    palette = list(range(10))
    palette[a], palette[b] = b, a
    for pair in [*alternate["train"], *alternate["test"]]:
        pair["output"] = recode(pair["output"], palette)
    return original, alternate


def compare(model, task, edited, novel, device, seed):
    scores, truth, states, roles = forward(model, task, device)
    alternative, revised, changed, _ = forward(model, edited, device)
    _, _, source_clean, source_roles = forward(model, novel[0], device)
    _, _, source_edited, _ = forward(model, novel[1], device)
    pos = (truth != revised).nonzero()[0].item()
    a, b = truth[pos], revised[pos]

    def odds(result):
        return (result[pos, b]-result[pos, a]).item()

    joint = roles["joint"]
    length = joint.stop-joint.start
    coordinates = {"demos": slice(0, roles["demos"].stop-joint.start),
                   "query": slice(roles["query"].start-joint.start, length)}
    generator = torch.Generator().manual_seed(seed)
    rows = {}
    direction_cos = []
    for label in ("within_scene", "cross_scene", "noise"):
        changes = {}
        for layer in (5, 6):
            state = states[layer-1, joint].float().clone()
            for group, here in coordinates.items():
                recipient = roles[group]
                donor = source_roles[group]
                within = (changed[layer-1, recipient].float()-states[layer-1, recipient].float()).mean(0)
                cross = (source_edited[layer-1, donor].float()-source_clean[layer-1, donor].float()).mean(0)
                noise = torch.randn(within.shape, generator=generator).to(device)
                if label == "cross_scene":
                    direction_cos.append(F.cosine_similarity(within, cross, dim=0).item())
                direction = {"within_scene": within, "cross_scene": cross, "noise": noise}[label]
                state[here] += F.normalize(direction, dim=0)*within.norm()
            changes[layer] = ("joint", state)
        result, *_ = forward(model, task, device, patches=changes, capture=False)
        rows[label] = odds(result)
    return dict(original=odds(scores), edited=odds(alternative), patch=rows, direction_cosine=direction_cos)


def main():
    torch.set_num_threads(3)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    started = perf_counter()
    model = load_mdlarc(load_mdlarc_checkpoint(), 6, device)
    source = json.loads((OUT / "arc-mini-screened.json").read_text())
    targets = json.loads((OUT / "trajectory.json").read_text())["rows"]
    results = []
    for index, row in enumerate(targets):
        key = row["case"]
        current = source[key]
        edited = edit_rule(current)
        novel = edit_scene(source[key.removesuffix("-06")+"-07"], *changed_colors(current, edited))
        if novel is None:
            continue
        score = compare(model, current, edited, novel, device, 61931+index)
        results.append(dict(case=key, **score))
        print(key, score["patch"], flush=True)
        write_json("cross-trajectory.json", dict(rows=results, seconds=perf_counter()-started))


if __name__ == "__main__":
    main()

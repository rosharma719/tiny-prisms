"""Test recurrent updater stitching, sequential acquisition, and expert routing."""

import copy
import json
from time import perf_counter

import torch
from torch import nn

from .benchmark import OUT
from .update_generalization import (
    BATCH,
    COUNTS,
    Learner,
    batch,
    orientation,
    ridge,
    rng,
    rollout,
    score,
    stitch,
    train,
    transplant,
)

A = (4, "gaussian", "linear")
B = (8, "impulse", "linear")
C = (8, "gaussian", "quadratic")
CHECKS = (0, 8, 24, 72)


def path(model, seed, spec, heldout, *, replay=False):
    opt = torch.optim.AdamW(model.parameters(), lr=0.006)
    train_seconds = 0.0
    measurements = {}
    for step in range(CHECKS[-1] + 1):
        if step in CHECKS:
            measurements[step] = {
                "panels": {
                    k: score(data, {"recipient": model})["recipient"]
                    for k, data in heldout.items()
                },
                "updates": step,
                "train_seconds": train_seconds,
            }
        if step == CHECKS[-1]:
            break
        start = perf_counter()
        training_spec = B if replay and step % 4 == 3 else spec
        data = batch(seed + step, BATCH, *training_spec)
        loss = rollout(data, model)[:, 1:].mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()
        train_seconds += perf_counter() - start
    return measurements


@torch.no_grad()
def alignment(donor, native, adapted_native, root):
    rot = orientation(root, 8)
    x, y, q, gold = batch(root + 1, 256, *B)
    rotated = (x @ rot, y, q @ rot, gold)
    anchors, *_ = batch(root + 2, 16, *B)
    anchors = anchors.flatten(0, 1)
    source, target = anchors, anchors @ rot
    operators = {
        "recipient": native,
        "recipient-trained-on-B": adapted_native,
        "unstitched": donor,
        "known-basis": stitch(donor, rot.T),
    }
    g = rng(root + 3)
    for count in (4, 8, 32):
        for arm, reference in (
            ("matched", source[:count]),
            ("shuffled", source[torch.randperm(len(source), generator=g)[:count]]),
        ):
            u, _, v = torch.linalg.svd(target[:count].T @ reference)
            operators[f"{arm}-{count}"] = stitch(donor, u @ v)
    return score(rotated, operators)


def make_route(clean, robust, gate, mode):
    history = None

    def step(x, gram, n, residual):
        nonlocal history
        current = residual.detach().abs()
        if n == 0:
            history = torch.zeros_like(current)
        scale = history / max(1, n)
        # Only preceding innovations are available to determine reliability.
        chance = torch.sigmoid(gate[0] + gate[1] * scale.log1p())[:, None]
        history = history + current
        if mode == "constant":
            chance = torch.full_like(chance, 0.5)
        if mode == "hard":
            selected = chance[:, 0] >= 0.5
            result = torch.empty_like(x)
            for indices, expert in ((selected, robust), (~selected, clean)):
                if indices.any():
                    result[indices] = expert(
                        x[indices], gram[indices], n, residual[indices]
                    )
            return result
        a, b = clean(x, gram, n, residual), robust(x, gram, n, residual)
        return (1 - chance) * a + chance * b

    return step


def mixture(seed, count):
    clean = batch(seed, count, 8, "gaussian", "linear")
    dirty = batch(seed + 1, count, *B)
    return tuple(torch.cat((a, b)) for a, b in zip(clean, dirty, strict=True))


def routed(clean, robust, root, heldout, source_seeds):
    gate = nn.Parameter(torch.tensor([-2.0, 4.0]))
    opt = torch.optim.AdamW([gate], lr=0.04)
    start = perf_counter()
    for i in range(72):
        data = mixture(root + 2 * i, 32)
        loss = rollout(data, make_route(clean, robust, gate, "soft"))[:, 1:].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    gate_seconds = perf_counter() - start
    generalists, general_seconds = {}, {}
    for j, style in enumerate(("polynomial", "coordinate")):
        general = Learner(style, root + 250 + j)
        opt_general = torch.optim.AdamW(general.parameters(), lr=0.006)
        start = perf_counter()
        for i in range(240):
            a = batch(source_seeds[0] + i, BATCH, 8, "gaussian", "linear")
            b = batch(source_seeds[1] + i, BATCH, *B)
            # Both generalists consume the exact episodes used by the two experts.
            data = tuple(torch.cat((x, y)) for x, y in zip(a, b, strict=True))
            loss = rollout(data, general)[:, 1:].mean()
            opt_general.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(general.parameters(), 1)
            opt_general.step()
        generalists[f"generalist-{style}"] = general
        general_seconds[style] = perf_counter() - start
    report = {}
    for family, data in heldout.items():
        report[family] = score(
            data,
            {
                "clean": clean,
                "robust": robust,
                **generalists,
                "constant-mix": make_route(clean, robust, gate, "constant"),
                "soft-route": make_route(clean, robust, gate, "soft"),
                "hard-select": make_route(clean, robust, gate, "hard"),
                "oracle-domain": robust if family == "impulse" else clean,
                "ridge": ridge(0.08),
                "huber": None,
            },
        )
    return {
        "panels": report,
        "gate": gate.detach().tolist(),
        "gate_seconds": gate_seconds,
        "generalist_seconds": general_seconds,
        "generalist_source_episodes": 240 * 96,
        "gate_calibration_episodes": 72 * 64,
    }


def main():
    torch.set_num_threads(3)
    report = {"counts": COUNTS, "lineages": {}}
    for lineage in range(3):
        root = 996000 + 10000 * lineage
        pretrained = Learner("coordinate", root)
        native = Learner("polynomial", root + 1)
        charges = {
            "source": train(pretrained, root + 100, 240, A),
            "native-polynomial": train(native, root + 100, 240, A),
        }
        learned_b = copy.deepcopy(pretrained)
        adapted_native = copy.deepcopy(native)
        generic = copy.deepcopy(pretrained)
        charges["prior-B"] = train(learned_b, root + 400, 144, B)
        charges["native-prior-B"] = train(adapted_native, root + 400, 144, B)
        charges["extra-A"] = train(generic, root + 400, 144, A)
        heldout = {
            k: batch(root + 5000 + i, 192, *spec)
            for i, (k, spec) in enumerate(zip("ABC", (A, B, C), strict=True))
        }
        variants = {
            "common-init": (copy.deepcopy(pretrained), False),
            "extra-generic-pretraining": (generic, False),
            "sequential": (copy.deepcopy(learned_b), False),
            "modular-sequential": (transplant(pretrained, learned_b), False),
            "sequential-replay": (copy.deepcopy(learned_b), True),
        }
        acquisition = {
            key: path(model, root + 700, C, heldout, replay=replay)
            for key, (model, replay) in variants.items()
        }
        clean, robust = Learner("coordinate", root + 4), Learner("coordinate", root + 5)
        charges["clean-expert"] = train(
            clean, root + 1000, 240, (8, "gaussian", "linear")
        )
        charges["robust-expert"] = train(robust, root + 1300, 240, B)
        clean.requires_grad_(False)
        robust.requires_grad_(False)
        routing = routed(
            clean,
            robust,
            root + 2000,
            {
                "clean": batch(root + 6000, 192, 8, "gaussian", "linear"),
                "impulse": batch(root + 6001, 192, *B),
                "hetero": batch(root + 6002, 192, 8, "hetero", "linear"),
            },
            (root + 1000, root + 1300),
        )
        report["lineages"][lineage] = {
            "cost": charges,
            "stitch": alignment(learned_b, native, adapted_native, root + 4000),
            "sequence": acquisition,
            "route": routing,
        }
        (OUT / "update-sequence.json").write_text(json.dumps(report, indent=2) + "\n")
        print(lineage, flush=True)


if __name__ == "__main__":
    main()

"""Test aligned evidence routers with learned execution on each side of the bridge."""

import argparse
import json
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from atlas.stage3 import tasks
from atlas.stage3.models import FieldMatchedTransformer

from .audit import stage3_stream
from .benchmark import LABELS, OUT, digest, factorial, parse, render, unpack
from .qualify import cards, decode, specialist_checkpoint
from .views import CONDITIONS, EvidenceRouter, bridge, mapped, population


def training_batch(seed, size, track=None):
    rng = np.random.default_rng(seed)
    raw, output = tasks.scenes(rng, size)
    rendered_features = []
    for row in raw:
        scene = unpack(row)
        if track is not None:
            track.add(digest(scene))
        text = render(scene, 0, "".join(rng.permutation(list(LABELS))), "english")
        decoded, _, _ = parse(text, "english")
        rendered_features.append(cards(decoded))
    return torch.from_numpy(np.stack(rendered_features)), torch.from_numpy(
        output[:, : tasks.NOVEL]
    )


def learn_executor(steps, batch_size, seed=765591, checkpoint=None):
    torch.manual_seed(seed)
    model = FieldMatchedTransformer(14)
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    seen = set()
    first_losses, last_losses = [], []
    for step in range(steps):
        inputs, labels = training_batch([seed + 1, step], batch_size, seen)
        scores = model(inputs)
        loss = F.cross_entropy(scores.reshape(-1, 9), labels.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step < 10:
            first_losses.append(loss.item())
        if step >= steps - 10:
            last_losses.append(loss.item())
        if (step + 1) % 100 == 0:
            print("executor update", step + 1, round(loss.item(), 3), flush=True)
    with torch.inference_mode():
        features, targets = training_batch(seed + 2, 256)
        hits = model(features).argmax(-1).eq(targets).sum(dim=(0, 2)).tolist()
    torch.save(model.state_dict(), checkpoint or OUT / "controlled-english-executor.pt")
    return (
        model.eval(),
        seen,
        {
            "steps": steps,
            "batch": batch_size,
            "target_n": 256 * 9,
            "accuracy": dict(zip(tasks.OPERATIONS, hits, strict=True)),
            "first_loss": mean(first_losses),
            "last_loss": mean(last_losses),
        },
    )


@torch.inference_mode()
def episode_facts(bank, case, view):
    scenes, starts, labels, aliases = decode(case, view)
    features = torch.from_numpy(np.stack([cards(scene) for scene in scenes]))
    transitions = bank(features).argmax(-1)
    candidates = transitions[torch.arange(len(starts)), :, torch.from_numpy(starts)]
    observations = torch.from_numpy(labels).unsqueeze(-1)
    values = torch.cat((candidates[:-1], observations), dim=-1)
    if view == "english":
        # The router takes named cells from the controlled English fact strings.
        values = torch.tensor([LABELS.index(x) for x in aliases])[values]
    return values, candidates[-1], aliases


def load_router(modality, name):
    route = EvidenceRouter(modality)
    route.load_state_dict(torch.load(OUT / name, weights_only=True, map_location="cpu"))
    return route.eval()


@torch.inference_mode()
def evaluate(seed, condition, spatial_facts, english_facts, origins, anchors):
    spatial = load_router("spatial", f"controlled-spatial-{seed}.pt")
    english = load_router("english", f"controlled-english-{seed}-{condition}.pt")
    anchors_spatial, anchors_english = (
        spatial.latent(anchors[0]),
        english.latent(anchors[1]),
    )
    maps = {
        k: bridge(anchors_spatial, anchors_english, k)
        for k in ("aligned", "shuffled", "same-answer")
    }
    source = {idx: spatial.latent(v[0][None]) for idx, v in spatial_facts.items()}
    target = {idx: english.latent(v[0][None]) for idx, v in english_facts.items()}

    def output(case, intervention=None):
        idx = case["id"]
        _, query, aliases = english_facts[idx]
        z = target[idx] if intervention is None else intervention
        rule = english.read(z).argmax(-1).item()
        return aliases[query[rule]], rule

    results = []
    for group in origins:
        a, b = group["recipient"], group["counterfactual"]
        donors = group["donors"]
        prediction = {
            name: spatial.read(source[row["id"]]).argmax(-1).item()
            for name, row in donors.items()
        }
        spatial_correct = all(
            prediction[name] == row["program"][0]
            and spatial_facts[row["id"]][2][
                spatial_facts[row["id"]][1][prediction[name]]
            ]
            == row["answer"]
            for name, row in donors.items()
        )
        checks = [
            output(case) == (case["answer"], case["program"][0]) for case in (a, b)
        ]
        qualified = spatial_correct and all(checks)
        row = {
            "id": a["id"],
            "qualified": qualified,
            "factual": {
                "source": spatial_correct,
                "original": checks[0],
                "alternate": checks[1],
            },
            "arms": {},
        }
        for label, donor in donors.items():
            z = source[donor["id"]]
            applied = {
                "identity": target[a["id"]],
                "direct": z,
                **{k: mapped(z, m) for k, m in maps.items()},
            }
            expected = b if label[0] == "1" else a
            scores = {}
            for name, patched in applied.items():
                answer, rule = output(a, patched)
                scores[name] = {
                    "answer": answer,
                    "rule": rule,
                    "exact": answer == expected["answer"],
                    "rule_exact": rule == expected["program"][0],
                    "donor_copy": label[1] == "1" and answer == donor["answer"],
                }
            row["arms"][label] = scores
        results.append(row)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--cases", type=int, default=64)
    args = p.parse_args()
    if min(args.steps, args.batch, args.cases) < 1:
        p.error("Use positive counts")
    started = perf_counter()
    torch.set_num_threads(3)
    source_ledger = json.loads((OUT / "view-alignment.json").read_text())
    if "seconds" not in source_ledger:
        raise RuntimeError(
            "Run the controlled view matrix before the learned-execution check"
        )
    model, training, summary = learn_executor(args.steps, args.batch)
    origins = factorial(np.random.default_rng(765594), args.cases)
    (OUT / "native-view-pairs.json").write_text(json.dumps(origins, indent=2) + "\n")
    test_scenes = set()
    for group in origins:
        shapes = {
            x
            for row in (group["recipient"], *group["donors"].values())
            for x in row["scene_hashes"]
        }
        if training.intersection(shapes):
            raise RuntimeError("Evaluation contains an executor training scene")
        test_scenes.update(shapes)
    archive_total = 0
    archive_overlap = 0
    for raw in stage3_stream():
        archive_total += 1
        archive_overlap += digest(unpack(raw)) in test_scenes
    if archive_overlap:
        raise RuntimeError("Evaluation contains an archived specialist training scene")
    spatial_bank, _ = specialist_checkpoint()
    english_facts, spatial_facts = {}, {}
    for group in origins:
        for case in (group["recipient"], group["counterfactual"]):
            english_facts[case["id"]] = episode_facts(model, case, "english")
        for case in group["donors"].values():
            spatial_facts[case["id"]] = episode_facts(spatial_bank, case, "grid")
    anchors = population(113122, 8)
    report = {
        "executor": summary,
        "seeds": {},
        "proposed": len(origins),
        "provenance": {
            "native_unique_scenes": len(test_scenes),
            "archived_spatial_fitting_scenes": archive_total,
            "overlap": archive_overlap,
        },
    }
    path = OUT / "native-view-alignment.json"
    for seed in map(int, source_ledger["seeds"]):
        entry = report["seeds"][seed] = {}
        for condition in CONDITIONS:
            rows = evaluate(
                seed, condition, spatial_facts, english_facts, origins, anchors
            )
            eligible = [row for row in rows if row["qualified"]]
            entry[condition] = {
                "rows": rows,
                "eligible": len(eligible),
                "decisive": {
                    k: sum(r["arms"]["11"][k]["exact"] for r in eligible)
                    for k in (
                        "aligned",
                        "identity",
                        "direct",
                        "shuffled",
                        "same-answer",
                    )
                },
            }
            print(
                seed, condition, len(eligible), entry[condition]["decisive"], flush=True
            )
            path.write_text(json.dumps(report, indent=2) + "\n")
    report["seconds"] = perf_counter() - started
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

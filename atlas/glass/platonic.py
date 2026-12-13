"""Replay the released Platonic Reasoning maps, then use their ridge with Stage 3."""

import json
import sys

import numpy as np
import torch
from safetensors import safe_open

from atlas.stage3.models import FieldMatchedTransformer

from .benchmark import OUT, factorial
from .native_views import episode_facts, load_router
from .qualify import cards, decode, specialist_checkpoint

UPSTREAM = OUT / "upstream"


def physics(reasoner_class):
    demo = UPSTREAM / "platonic-demo" / "assets"
    runs = json.loads((demo / "runs.json").read_text())["runs"]
    with safe_open(demo / "walrus_features.safetensors", framework="np") as handle:
        ids = json.loads(handle.metadata()["ids"])
        features = dict(zip(ids, handle.get_tensor("features"), strict=True))
    queries = np.stack([features[row["id"]] for row in runs])
    results = {}
    for name, path in (
        ("gallery", demo / "reasoner"),
        ("physics-checkpoint", UPSTREAM / "platonic-physics"),
    ):
        reasoner = reasoner_class.from_pretrained(path)
        results[name] = {}
        for pairs in reasoner.pairs:
            rows = []
            for row, predicted in zip(
                runs, reasoner.hypotheses(queries, pairs=pairs), strict=True
            ):
                reference = row["hypotheses"][str(pairs)]
                error = max(
                    abs(p[1] - r[1]) for p, r in zip(predicted, reference, strict=True)
                )
                ranks = [x[0] for x in predicted] == [x[0] for x in reference]
                rows.append(
                    {"id": row["id"], "ranks": ranks, "max_cosine_error": error}
                )
            results[name][pairs] = {
                "matched": sum(
                    r["ranks"] and r["max_cosine_error"] <= 1e-4 for r in rows
                ),
                "n": len(rows),
                "rows": rows,
            }
    return results


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def source_posterior(bank, router, case):
    scenes, starts, labels, _ = decode(case, "grid")
    board = torch.from_numpy(np.stack([cards(row) for row in scenes]))
    _, posterior = router(
        bank(board)[None].softmax(-1),
        torch.from_numpy(starts)[None],
        torch.from_numpy(labels)[None],
        depth=1,
        return_routes=True,
    )
    return posterior[0]


@torch.inference_mode()
def stage3(
    ridge, english, *, lineage=0, condition="single", calibration=None, tests=None
):
    bank, router = specialist_checkpoint(lineage)
    recipient = load_router("english", f"controlled-english-{lineage}-{condition}.pt")
    if calibration is None:
        calibration = factorial(np.random.default_rng(682511), 20)
    if tests is None:
        tests = json.loads((OUT / "native-view-pairs.json").read_text())

    def candidates(group):
        return [group["recipient"], *group["donors"].values()]

    def encode_source(case):
        return source_posterior(bank, router, case).numpy().astype(np.float64)

    def encode_target(case):
        values, query, aliases = episode_facts(english, case, "english")
        return recipient.latent(values[None])[0], query, aliases

    fit = [row for group in calibration for row in candidates(group)]
    calibration_scenes = {s for case in fit for s in case["scene_hashes"]}
    test_scenes = {
        s for group in tests for case in candidates(group) for s in case["scene_hashes"]
    }
    if calibration_scenes & test_scenes:
        raise RuntimeError("Stage 3 calibration and evaluation overlap")
    x = np.stack([encode_source(case) for case in fit])
    y = np.stack([encode_target(case)[0].numpy() for case in fit]).astype(np.float64)
    mean_x, sd_x = x.mean(0), x.std(0, ddof=1) + 1e-6
    mean_y = y.mean(0)
    scale = np.median(np.linalg.norm(y - mean_y, axis=1))
    standardized = (x - mean_x) / sd_x
    paired = unit(y - mean_y)
    rng = np.random.default_rng(675211)

    def read(state, query, aliases):
        rule = int(recipient.read(state.float()).argmax())
        return rule, aliases[query[rule]]

    donors = [group["donors"]["11"] for group in tests]
    source = np.stack([encode_source(donor) for donor in donors])
    maps = {
        "aligned": paired,
        "shuffled": paired[rng.permutation(len(paired))],
    }
    patches = {
        name: torch.from_numpy(
            mean_y
            + scale
            * unit(ridge(standardized, (source - mean_x) / sd_x, destinations, 1.0))
        )
        for name, destinations in maps.items()
    }
    if lineage:
        fit_rules = np.array([row["program"][0] for row in fit])
        test_rules = np.array([row["program"][0] for row in donors])
        withheld = np.empty_like(patches["aligned"].numpy())
        for rule in np.unique(test_rules):
            keep = fit_rules != rule
            chosen = test_rules == rule
            # Refit normalization on the allowed anchors as well.
            xm, xs = x[keep].mean(0), x[keep].std(0, ddof=1) + 1e-6
            ym = y[keep].mean(0)
            spread = np.median(np.linalg.norm(y[keep] - ym, axis=1))
            withheld[chosen] = ym + spread * unit(
                ridge(
                    (x[keep] - xm) / xs,
                    (source[chosen] - xm) / xs,
                    unit(y[keep] - ym),
                    1.0,
                )
            )
        patches["withheld_rule"] = torch.from_numpy(withheld)
    records = []
    for i, (group, donor) in enumerate(zip(tests, donors, strict=True)):
        a, b = group["recipient"], group["counterfactual"]
        state, query, aliases = encode_target(a)
        expected = b["program"][0], b["answer"]
        original = read(state, query, aliases)
        alternate = read(*encode_target(b))
        donor_rule = int(source[i].argmax())
        factual = {
            "donor_rule": donor_rule == donor["program"][0],
            "recipient_original": original == (a["program"][0], a["answer"]),
            "recipient_alternate": alternate == expected,
        }
        qualified = all(factual.values())
        scores = {}
        for name, intervention in {
            "identity": state,
            **{k: v[i] for k, v in patches.items()},
        }.items():
            produced = read(intervention, query, aliases)
            scores[name] = {
                "rule": produced[0],
                "answer": produced[1],
                "exact": produced == expected,
                "donor_copy": produced[1] == donor["answer"],
            }
        records.append(
            {
                "id": a["id"],
                "qualified": qualified,
                "factual": factual,
                "predictions": {
                    "donor_rule": donor_rule,
                    "original": original,
                    "alternate": alternate,
                },
                "scores": scores,
            }
        )
    return {
        "fit_pairs": len(fit),
        "proposed": len(records),
        "qualified": sum(r["qualified"] for r in records),
        "exact_qualified": {
            name: sum(r["qualified"] and r["scores"][name]["exact"] for r in records)
            for name in ("identity", *patches)
        },
        "rows": records,
    }


def main():
    torch.set_num_threads(3)
    sys.path.insert(0, str(UPSTREAM / "platonic-reasoning"))
    from platonic_reasoning import PlatonicReasoner
    from platonic_reasoning.reasoner import ridge

    report = {"physics": physics(PlatonicReasoner)}
    for artifact, maps in report["physics"].items():
        print(
            artifact,
            {p: (row["matched"], row["n"]) for p, row in maps.items()},
            flush=True,
        )
    executor = FieldMatchedTransformer(14)
    executor.load_state_dict(
        torch.load(
            OUT / "controlled-english-executor.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    report["stage3"] = stage3(ridge, executor.eval())
    (OUT / "platonic-replication.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        report["stage3"]["exact_qualified"], report["stage3"]["qualified"], flush=True
    )


if __name__ == "__main__":
    main()

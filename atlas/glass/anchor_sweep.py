"""Sample-efficiency of cross-view training on operations withheld from bridge fitting."""

import json
import sys

import numpy as np
import torch

from atlas.stage3.models import FieldMatchedTransformer

from .benchmark import OUT, factorial, fixed, serialize
from .native_views import episode_facts, load_router
from .platonic import UPSTREAM, source_posterior, unit
from .qualify import specialist_checkpoint

COUNTS = (4, 8, 16, 32, 64)
CONDITIONS = ("single", "shuffled", "same-answer", "cross")


def pool(seed, count):
    rng = np.random.default_rng(seed)
    return [
        serialize(fixed(rng, (rule,))[0], (rule,), "factorial", f"{seed}-{rule}-{i}")
        for rule in range(5)
        for i in range(count)
    ]


def load_executor(lineage):
    executor = FieldMatchedTransformer(14)
    suffix = f"-{lineage}" if lineage else ""
    executor.load_state_dict(
        torch.load(
            OUT / f"controlled-english-executor{suffix}.pt",
            weights_only=True,
            map_location="cpu",
        )
    )
    return executor.eval()


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    sys.path.insert(0, str(UPSTREAM / "platonic-reasoning"))
    from platonic_reasoning.reasoner import ridge

    anchors = pool(518821, 32)
    tests = factorial(np.random.default_rng(518822), 100)
    donors = [g["donors"]["11"] for g in tests]
    originals = [g["recipient"] for g in tests]
    alternatives = [g["counterfactual"] for g in tests]
    fit_scenes = {s for r in anchors for s in r["scene_hashes"]}
    if any(fit_scenes.intersection(r["scene_hashes"]) for r in [*donors, *originals]):
        raise RuntimeError("Overlapping calibration and test scenes")
    fit_rule = np.array([r["program"][0] for r in anchors])
    rules = torch.tensor([r["program"][0] for r in donors])
    rng = np.random.default_rng(518823)
    orders = [
        [rng.permutation(np.flatnonzero(fit_rule == rule)) for rule in range(5)]
        for _ in range(8)
    ]
    report = {"test": tests, "anchors": anchors, "lineages": {}}
    for lineage in (0, 1, 2):
        executor = load_executor(lineage)
        bank, router = specialist_checkpoint(lineage)
        fx = (
            torch.stack([source_posterior(bank, router, row) for row in anchors])
            .double()
            .numpy()
        )
        sx = (
            torch.stack([source_posterior(bank, router, row) for row in donors])
            .double()
            .numpy()
        )
        facts = [
            [episode_facts(executor, row, "english") for row in cases]
            for cases in (anchors, originals, alternatives)
        ]
        states = [torch.stack([r[0] for r in rows]) for rows in facts]
        recipients = {
            key: load_router("english", f"controlled-english-{lineage}-{key}.pt")
            for key in CONDITIONS
        }

        def exact(rows, guesses, cases):
            return torch.tensor(
                [
                    int(m) == r["program"][0] and alias[q[m]] == r["answer"]
                    for (_, q, alias), m, r in zip(rows, guesses, cases, strict=True)
                ]
            )

        eligible = torch.from_numpy(sx.argmax(-1)).eq(rules)
        for recipient in recipients.values():
            eligible &= exact(
                facts[1],
                recipient.read(recipient.latent(states[1])).argmax(-1),
                originals,
            )
            eligible &= exact(
                facts[2],
                recipient.read(recipient.latent(states[2])).argmax(-1),
                alternatives,
            )
        results = {}
        for label, recipient in recipients.items():
            fy = recipient.latent(states[0]).double().numpy()
            chosen = {}
            for count in COUNTS:
                scores = []
                for order in orders:
                    out = np.empty((len(tests), fy.shape[1]))
                    for rule in range(5):
                        keep = np.concatenate(
                            [
                                ids[: count // 4]
                                for k, ids in enumerate(order)
                                if k != rule
                            ]
                        )
                        select = rules.numpy() == rule
                        x, y = fx[keep], fy[keep]
                        xm, sd = x.mean(0), x.std(0, ddof=1) + 1e-6
                        ym = y.mean(0)
                        scale = np.median(np.linalg.norm(y - ym, axis=1))
                        out[select] = ym + scale * unit(
                            ridge(
                                (x - xm) / sd, (sx[select] - xm) / sd, unit(y - ym), 1.0
                            )
                        )
                    pred = recipient.read(torch.from_numpy(out).float()).argmax(-1)
                    localized = exact(facts[1], pred, alternatives)
                    scores.append(localized[eligible].tolist())
                chosen[count] = scores
            results[label] = chosen
        report["lineages"][lineage] = {
            "eligible": eligible.tolist(),
            "results": results,
        }
        (OUT / "anchor-efficiency.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            lineage,
            int(eligible.sum()),
            {
                k: [round(np.mean(value), 3) for value in v.values()]
                for k, v in results.items()
            },
            flush=True,
        )


if __name__ == "__main__":
    main()

"""Measure class-conditioned geometry and calibration requirements for the controlled bridge."""

import json

import torch

from .benchmark import OUT
from .native_views import load_router
from .views import CONDITIONS, RULES, bridge, factorial, mapped, population


def kernel_alignment(x, y):
    x, y = x - x.mean(0), y - y.mean(0)
    denom = (x.T @ x).norm() * (y.T @ y).norm()
    return ((x.T @ y).square().sum() / denom.clamp_min(1e-8)).item()


def remove_rule_means(x, rules):
    means = torch.stack([x[rules == k].mean(0) for k in range(RULES)])
    return x - means[rules]


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    ledger = json.loads((OUT / "view-alignment.json").read_text())
    anchors = population(113122, 8)
    test = population(113123, 8)
    trials = factorial(test)["11"]
    base, donor, expected, target, _ = trials.T
    report = {}
    for seed_user, seed_ledger in ledger["seeds"].items():
        seed = int(seed_user)
        source = load_router("spatial", f"controlled-spatial-{seed}.pt")
        anchor_x = source.latent(anchors[0])
        x = source.latent(test[0])
        shared = torch.tensor(
            [
                all(
                    row["factorial"]["11"]["eligible"][i]
                    for row in seed_ledger["conditions"].values()
                )
                for i in range(len(trials))
            ]
        )
        groups = torch.arange(len(anchor_x)).reshape(RULES, -1)
        rng = torch.Generator().manual_seed(726016)
        permutations = [
            groups[
                torch.arange(RULES)[:, None],
                torch.rand((RULES, groups.size(1)), generator=rng).argsort(-1),
            ]
            for _ in range(8)
        ]
        entry = report[seed] = {}
        for condition in CONDITIONS:
            receiver = load_router(
                "english", f"controlled-english-{seed}-{condition}.pt"
            )
            anchor_y = receiver.latent(anchors[1])
            y = receiver.latent(test[1])

            def exact(weights, mask, receiver=receiver, x=x):
                labels = receiver.read(mapped(x[donor[mask]], weights)).argmax(-1)
                prediction = test[2][base[mask], labels]
                return int(prediction.eq(target[mask]).sum())

            calibration = {}
            for count in (1, 2, 4, 8, 72):
                rates = []
                for order in permutations:
                    selected = order[:, :count].flatten()
                    rates.append(
                        exact(
                            bridge(anchor_x[selected], anchor_y[selected], "aligned"),
                            shared,
                        )
                    )
                calibration[count] = rates
            omitted = {}
            for rule in range(RULES):
                train = anchors[-2] != rule
                rows = shared & (expected == rule)
                predicted = exact(
                    bridge(anchor_x[train], anchor_y[train], "aligned"), rows
                )
                omitted[rule] = {"n": int(rows.sum()), "exact": predicted}
            entry[condition] = {
                "matched_n": int(shared.sum()),
                "raw_cka": kernel_alignment(x, y),
                "rule_centered_cka": kernel_alignment(
                    remove_rule_means(x, test[-2]), remove_rule_means(y, test[-2])
                ),
                "calibration": calibration,
                "withheld_bridge_rule": omitted,
            }
    (OUT / "view-analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    for condition in CONDITIONS:
        ratios = [row[condition] for row in report.values()]
        print(
            condition,
            "single-anchor",
            sum(sum(r["calibration"][1]) / 8 for r in ratios)
            / sum(r["matched_n"] for r in ratios),
            "omitted",
            sum(p["exact"] for r in ratios for p in r["withheld_bridge_rule"].values()),
        )


if __name__ == "__main__":
    main()

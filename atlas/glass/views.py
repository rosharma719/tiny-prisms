"""Train independently initialized evidence routers with controlled view pairing."""

import argparse
import json
from itertools import product
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from atlas.stage3 import tasks

from .benchmark import OUT

CELL_WORDS = ("link", "tag", "rank", "constraint", "move", "seen")
CONDITIONS = ("single", "within", "shuffled", "same-answer", "cross")
WIDTH = 24
LATENT = 12
RULES = len(tasks.OPERATIONS)


def population(seed, per_cell):
    """Sample disjoint complete scenes balanced over rule and query output."""
    rng = np.random.default_rng(seed)
    group = {(o, y): [] for o, y in product(range(RULES), range(9))}
    for _ in range(40):
        _, native = tasks.scenes(rng, 3600)
        exact = native.reshape(-1, 5, 6, 9)
        n = len(exact)
        starts = rng.integers(9, size=(n, 5))
        rule = rng.integers(RULES, size=n)
        predicted = np.take_along_axis(
            exact[:, :, :RULES], starts[:, :, None, None], -1
        ).squeeze(-1)
        labels = predicted[np.arange(n)[:, None], np.arange(5)[None, :], rule[:, None]]
        compatible = (predicted[:, :4] == labels[:, :4, None]).all(1)
        for i in np.flatnonzero(compatible.sum(1) == 1):
            key = int(rule[i]), int(labels[i, 4])
            if len(group[key]) == per_cell:
                continue
            values = np.column_stack((predicted[i, :4], labels[i, :4]))
            names = rng.permutation(9)
            # Complete transition tables and starts are used only for provenance and scoring.
            group[key].append(
                (values, names[values], predicted[i, 4], exact[i], starts[i])
            )
        if min(map(len, group.values())) == per_cell:
            break
    if min(map(len, group.values())) != per_cell:
        raise RuntimeError(f"Failed to fill population {seed}")
    examples = [row for rows in group.values() for row in rows]
    fields = [torch.from_numpy(np.stack(x)) for x in zip(*examples, strict=True)]
    keys = torch.tensor(list(group)).repeat_interleave(per_cell, dim=0)
    return tuple(fields) + (keys[:, 0], keys[:, 1])


class EvidenceRouter(nn.Module):
    """Aggregate learned relations between observed and candidate destinations."""

    def __init__(self, modality):
        super().__init__()
        self.modality = modality
        self.symbol = (
            nn.Embedding(15, WIDTH)
            if modality == "english"
            else nn.Linear(9, WIDTH, bias=False)
        )
        self.role = nn.Parameter(torch.randn(6, WIDTH) * 0.1)
        self.context = nn.TransformerEncoderLayer(
            WIDTH, 4, 2 * WIDTH, dropout=0, batch_first=True, norm_first=True
        )
        self.relation = nn.Sequential(
            nn.Linear(3 * WIDTH + 1, WIDTH), nn.GELU(), nn.Linear(WIDTH, 1)
        )
        self.encode = nn.Sequential(
            nn.Linear(RULES, LATENT), nn.Tanh(), nn.Linear(LATENT, LATENT), nn.Tanh()
        )
        self.read = nn.Linear(LATENT, RULES)

    def latent(self, cells):
        b, d = cells.shape[:2]
        if self.modality == "english":
            # Literal Controlled English tokens, e.g. "link B tag C ... seen C".
            roles = torch.arange(9, 15).expand_as(cells)
            token_ids = torch.stack((roles, cells), dim=-1).flatten(-2)
            tokens = self.symbol(token_ids)
            initial = tokens[..., 1::2, :]
            language = self.context(tokens.reshape(b * d, 12, WIDTH))
            context = language[:, 1::2].reshape(b, d, 6, WIDTH)
        else:
            initial = self.symbol(F.one_hot(cells, 9).float())
            context = self.context(
                (initial + self.role).reshape(b * d, 6, WIDTH)
            ).reshape(b, d, 6, WIDTH)
        choices, observation = context[:, :, :RULES], context[:, :, -1:]
        evidence = observation.expand_as(choices)
        similarity = F.cosine_similarity(
            initial[:, :, :RULES], initial[:, :, -1:], dim=-1
        ).unsqueeze(-1)
        logits = self.relation(
            torch.cat((choices, evidence, choices * evidence, similarity), dim=-1)
        )
        return self.encode(logits.squeeze(-1).mean(1))


def fit(data, seed, condition, modality, steps, teacher=None):
    torch.manual_seed(seed)
    model = EvidenceRouter(modality)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    generator = torch.Generator().manual_seed(227909)
    pair_generator = torch.Generator().manual_seed(227910)
    spatial, english, _, _, _, rules, _answers = data
    values = english if modality == "english" else spatial
    groups = torch.arange(len(rules)).reshape(RULES, 9, -1)
    if teacher is not None:
        with torch.no_grad():
            teacher_features = torch.cat(
                [teacher.latent(x) for x in spatial.split(128)]
            )
    indices = torch.arange(RULES * 9 * 2).reshape(RULES, 9, 2)
    same_rule = indices.roll(1, dims=1).flatten()
    different_rule_same_answer = indices.roll(1, dims=0).flatten()
    losses = []
    for _ in range(steps):
        chosen = groups.gather(
            -1, torch.randint(groups.size(-1), (RULES, 9, 2), generator=generator)
        ).flatten()
        z = model.latent(values[chosen])
        prediction = model.read(z)
        objective = F.cross_entropy(prediction, rules[chosen])
        if condition == "cross":
            paired = teacher_features[chosen]
        elif condition == "within":
            paired = z[same_rule]
        elif condition == "same-answer":
            paired = z[different_rule_same_answer]
        elif condition == "shuffled":
            paired = z[torch.randperm(len(z), generator=pair_generator)]
        else:
            paired = None
        if paired is not None:
            objective = objective + 0.35 * (1 - F.cosine_similarity(z, paired).mean())
        opt.zero_grad(set_to_none=True)
        objective.backward()
        opt.step()
        losses.append(round(objective.item(), 6))
    return model.eval(), losses


@torch.no_grad()
def bridge(source, target, condition):
    x, y = source, target
    if condition == "shuffled":
        y = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(177))]
    elif condition == "same-answer":
        y = y.reshape(RULES, 9, -1, LATENT).roll(1, dims=0).reshape_as(y)
    x = torch.cat((x, torch.ones(len(x), 1)), dim=-1)
    return torch.linalg.solve(x.T @ x + 0.01 * torch.eye(x.size(-1)), x.T @ y)


def mapped(z, weight):
    return torch.cat((z, torch.ones(len(z), 1)), dim=-1) @ weight


def factorial(data):
    """Construct both axes with independent donor scenes and a third answer."""
    _spatial, _english, query, _, _, rules, answers = data
    groups = torch.arange(len(rules)).reshape(RULES, 9, -1)
    arms = {name: [] for name in ("00", "01", "10", "11")}
    for i, (rule, gold) in enumerate(
        zip(rules.tolist(), answers.tolist(), strict=True)
    ):
        alternative = next(
            (j for j in range(RULES) if query[i, j] != gold and j != rule), None
        )
        if alternative is None:
            continue
        alternate_answer = query[i, alternative].item()
        third = next(y for y in range(9) if y not in (gold, alternate_answer))
        for label, indices in arms.items():
            donor_rule = alternative if label[0] == "1" else rule
            donor_answer = third if label[1] == "1" else gold
            pool = groups[donor_rule, donor_answer]
            source = int(pool[(i * 5 + 3) % len(pool)])
            if source == i:
                source = int(pool[(i * 5 + 4) % len(pool)])
            indices.append(
                (i, source, donor_rule, int(query[i, donor_rule]), donor_answer)
            )
    return {k: torch.tensor(v) for k, v in arms.items()}


@torch.no_grad()
def evaluate(spatial, text, anchors, test, pairs):
    xs, ys = spatial.latent(anchors[0]), text.latent(anchors[1])
    source, recipient = spatial.latent(test[0]), text.latent(test[1])
    maps = {
        name: bridge(xs, ys, name) for name in ("aligned", "shuffled", "same-answer")
    }
    pred_s, pred_t = spatial.read(source).argmax(-1), text.read(recipient).argmax(-1)
    qualified = {}
    records = {}
    for label, data in pairs.items():
        base, donor, rule, gold, donor_answer = data.T
        eligibility = pred_s[donor].eq(test[-2][donor]) & pred_t[base].eq(
            test[-2][base]
        )
        qualified[label] = int(eligibility.sum())
        candidates = {
            "identity": pred_t[base],
            "direct": text.read(source[donor]).argmax(-1),
        }
        candidates.update(
            {
                name: text.read(mapped(source[donor], m)).argmax(-1)
                for name, m in maps.items()
            }
        )
        results = {}
        for name, choice in candidates.items():
            produced = test[2][base, choice]
            results[name] = {
                "exact": int((produced.eq(gold) & eligibility).sum()),
                "rule_exact": int((choice.eq(rule) & eligibility).sum()),
                "proposed_exact": int(produced.eq(gold).sum()),
                "donor_copy": int((produced.eq(donor_answer) & eligibility).sum())
                if label[1] == "1"
                else None,
                "predicted_rules": choice.tolist(),
                "predicted_answers": produced.tolist(),
            }
        records[label] = {
            "proposed": len(data),
            "eligible": eligibility.tolist(),
            "results": results,
        }
    return {
        "native_spatial": int(pred_s.eq(test[-2]).sum()),
        "native_english": int(pred_t.eq(test[-2]).sum()),
        "native_n": len(pred_s),
        "qualified": qualified,
        "factorial": records,
        "bridge_cosine": {
            k: F.cosine_similarity(mapped(source, m), recipient).mean().item()
            for k, m in maps.items()
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=160)
    args = p.parse_args()
    if min(args.seeds, args.steps) < 1:
        p.error("Use positive seed and step counts")
    torch.set_num_threads(4)
    started = perf_counter()
    source, target, anchors, testing = [
        population(seed, size)
        for seed, size in ((113120, 24), (113121, 24), (113122, 8), (113123, 8))
    ]
    hashes = [
        {
            (x.numpy().tobytes(), z.numpy().tobytes())
            for x, z in zip(data[3], data[4], strict=True)
        }
        for data in (source, target, anchors, testing)
    ]
    assert all(
        not a.intersection(b) for i, a in enumerate(hashes) for b in hashes[i + 1 :]
    )
    pairs = factorial(testing)
    report = {
        "protocol": "primitive-selection-with-oracle-execution-facts",
        "steps": args.steps,
        "populations": [len(x) for x in hashes],
        "pairs": {k: v.tolist() for k, v in pairs.items()},
        "seeds": {},
    }
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "view-alignment.json"
    for seed in range(args.seeds):
        spatial, source_loss = fit(
            source, 53900 + seed, "single", "spatial", args.steps
        )
        recorded = report["seeds"][seed] = {
            "spatial_loss": source_loss,
            "conditions": {},
        }
        for condition in CONDITIONS:
            model, loss = fit(
                target,
                63900 + seed,
                condition,
                "english",
                args.steps,
                spatial if condition == "cross" else None,
            )
            metrics = evaluate(spatial, model, anchors, testing, pairs)
            recorded["conditions"][condition] = dict(metrics, loss=loss)
            torch.save(
                model.state_dict(), OUT / f"controlled-english-{seed}-{condition}.pt"
            )
            path.write_text(json.dumps(report, indent=2) + "\n")
            print(
                seed,
                condition,
                metrics["native_spatial"],
                metrics["native_english"],
                metrics["qualified"]["11"],
                {
                    k: v["exact"]
                    for k, v in metrics["factorial"]["11"]["results"].items()
                },
                flush=True,
            )
        torch.save(spatial.state_dict(), OUT / f"controlled-spatial-{seed}.pt")
    report["seconds"] = perf_counter() - started
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

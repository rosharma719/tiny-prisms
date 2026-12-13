"""Fold a specialist's familiar rule readout into a standalone English router."""

import json
from time import perf_counter

import torch
from torch.nn import functional as F

from .anchor_sweep import load_executor, pool
from .benchmark import OUT
from .native_views import episode_facts, load_router
from .qualify import specialist_checkpoint
from .views import EvidenceRouter, population

BUDGETS = (5, 10, 20, 40, 80, 160)
ARMS = ("folded", "label-ridge", "direct", "distillation")


def fit_host(seed, missing):
    torch.manual_seed(seed)
    model = EvidenceRouter("english")
    data = population(896017 + seed, 12)
    index = torch.where(data[-2] != missing)[0]
    rng = torch.Generator().manual_seed(215001 + seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(120):
        ids = index[torch.randint(len(index), (64,), generator=rng)]
        logits = model.read(model.latent(data[1][ids]))
        loss = F.cross_entropy(logits, data[-2][ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def describe(executor, cases):
    scenes = [episode_facts(executor, row, "english") for row in cases]
    labels = torch.tensor([row["program"][0] for row in cases])
    returns = torch.tensor(
        [[ord(alias[x]) - ord("A") for x in q] for _, q, alias in scenes]
    )
    gold = torch.tensor([ord(row["answer"]) - ord("A") for row in cases])
    return torch.stack([row[0] for row in scenes]), labels, returns, gold


def linear_fit(x, y):
    augmented = F.pad(x, (0, 1), value=1)
    return torch.linalg.solve(
        augmented.T @ augmented + 0.01 * torch.eye(augmented.shape[-1]), augmented.T @ y
    )


def install(model, weight):
    with torch.no_grad():
        model.read.weight.copy_(weight[:-1].T)
        model.read.bias.copy_(weight[-1])


def train_head(model, feature, labels, soft, supervised):
    opt = torch.optim.AdamW(model.read.parameters(), lr=0.02)
    for _ in range(75):
        logits = model.read(feature)
        loss = F.cross_entropy(logits, labels if supervised else soft)
        opt.zero_grad()
        loss.backward()
        opt.step()


@torch.no_grad()
def measure(model, fixtures, missing):
    x, expected, options, gold = fixtures
    choice = model.read(model.latent(x)).argmax(-1)
    answer = options.gather(1, choice[:, None]).squeeze(1)
    hit = choice.eq(expected) & answer.eq(gold)
    familiar = expected != missing
    return {
        "novel_router_rule": [int(hit[~familiar].sum()), int((~familiar).sum())],
        "retention": [int(hit[familiar].sum()), int(familiar.sum())],
        "rule": choice.tolist(),
        "answer": answer.tolist(),
        "exact": hit.tolist(),
    }


def main():
    torch.set_num_threads(3)
    calibration = pool(898101, 32)
    test = pool(898102, 64)
    scenes = {h for r in calibration for h in r["scene_hashes"]}
    if any(scenes.intersection(r["scene_hashes"]) for r in test):
        raise RuntimeError("Overlapping native integration splits")
    report = {"test_ids": [r["id"] for r in test], "lineages": {}}
    for lineage, missing in enumerate((1, 2, 3)):
        begun = perf_counter()
        host = fit_host(185000 + lineage, missing)
        host_fit_seconds = perf_counter() - begun
        torch.save(host.state_dict(), OUT / f"native-integrated-{lineage}-host.pt")
        spatial = load_router("spatial", f"controlled-spatial-{lineage}.pt")
        executor = load_executor(lineage)
        preprocessing = perf_counter()
        fit = describe(executor, calibration)
        heldout = describe(executor, test)
        recipient_render_seconds = perf_counter() - preprocessing
        spatial_bank, _ = specialist_checkpoint(lineage)
        with torch.no_grad():
            source_started = perf_counter()
            spatial_facts = torch.stack(
                [episode_facts(spatial_bank, row, "grid")[0] for row in calibration]
            )
            teacher_features = spatial.latent(spatial_facts)
            soft = spatial.read(teacher_features).softmax(-1)
            donor_seconds = perf_counter() - source_started
            features = host.latent(fit[0])
        base = measure(host, heldout, missing)
        rows = {}
        for count in BUDGETS:
            take = torch.arange(160).reshape(5, 32)[:, : count // 5].flatten()
            x, labels = features[take], fit[1][take]
            measurements = {}
            for arm in ARMS:
                start = perf_counter()
                target = EvidenceRouter("english").eval()
                target.load_state_dict(host.state_dict())
                if arm == "folded":
                    bridge = linear_fit(x, teacher_features[take])
                    weight = bridge @ spatial.read.weight.detach().T
                    weight[-1] += spatial.read.bias.detach()
                    install(target, weight)
                elif arm == "label-ridge":
                    install(target, linear_fit(x, F.one_hot(labels, 5).float()))
                else:
                    train_head(target, x, labels, soft[take], arm == "direct")
                fit_seconds = perf_counter() - start
                path = OUT / f"native-integrated-{lineage}-{arm}-{count}.pt"
                torch.save(target.state_dict(), path)
                reloaded = load_router("english", path.name)
                measurements[arm] = measure(reloaded, heldout, missing)
                measurements[arm]["fit_seconds"] = fit_seconds
                measurements[arm]["calibration_ids"] = [
                    calibration[i]["id"] for i in take.tolist()
                ]
            rows[count] = measurements
        engine = load_router("english", f"native-integrated-{lineage}-folded-160.pt")
        engine.read.load_state_dict(host.read.state_dict())
        reverted = measure(engine, heldout, missing)
        if reverted != base:
            raise RuntimeError(
                "Restoring the host readout did not recover the host outputs"
            )
        report["lineages"][lineage] = {
            "missing": missing,
            "baseline": base,
            "reverted": reverted,
            "budgets": rows,
            "elapsed": perf_counter() - begun,
            "host_fit_seconds": host_fit_seconds,
            "recipient_render_seconds": recipient_render_seconds,
            "donor_trace_seconds_for_160": donor_seconds,
            "deployed_parameters": sum(p.numel() for p in host.parameters())
            + sum(p.numel() for p in executor.parameters()),
        }
        (OUT / "native-integration.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(
            lineage,
            {
                n: {k: v["novel_router_rule"] for k, v in row.items()}
                for n, row in rows.items()
            },
            flush=True,
        )


if __name__ == "__main__":
    main()

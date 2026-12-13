"""Replay the released Looped mdlARC on the frozen graft pilot splits."""

import argparse
import json
import random
from time import perf_counter

import torch
from torch.nn import functional as F

from atlas.iteration3.donor_transfer import pack
from atlas.iteration3.donors import (
    load_mdlarc,
    load_mdlarc_checkpoint,
    mdlarc_dataset,
    sync,
)

from .arc_graft_data import gold, laptop_panel, load, save_ledger
from .benchmark import OUT


def head_adaptation(model, cases, device, cap):
    """Probe cheap leave-one-demo-out decoding with only the output head updated."""
    model.requires_grad_(False)
    original = model.lm_head.weight.detach().clone()
    baseline = predict(model, cases, device, cap=cap)
    rows = {}
    for case in cases:
        support = case.task["train"]
        examples = [
            {"train": support[:i] + support[i + 1 :], "test": [p]}
            for i, p in enumerate(support)
        ]
        args, positions, lengths = pack(examples, device)
        hidden = []

        def capture(_head, inputs, hidden=hidden):
            if not hidden:
                hidden.append(inputs[0])

        started = perf_counter()
        with torch.no_grad(), model.lm_head.register_forward_pre_hook(capture):
            model(**args)
        h = torch.cat(
            [
                hidden[0][i, s : end - 1]
                for i, (s, end) in enumerate(zip(positions, lengths, strict=True))
            ]
        ).float()
        targets = torch.cat(
            [
                args["input_ids"][i, s + 1 : end]
                for i, (s, end) in enumerate(zip(positions, lengths, strict=True))
            ]
        )
        current = torch.nn.Parameter(original.float())
        opt = torch.optim.AdamW([current], lr=0.0005)
        losses = []
        for _ in range(8):
            loss = F.cross_entropy(F.linear(h, current), targets)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        with torch.no_grad():
            model.lm_head.weight.copy_(current)
        try:
            adapted = predict(model, [case], device, cap=cap)[case.id]
        finally:
            with torch.no_grad():
                model.lm_head.weight.copy_(original)
        rows[case.id] = {
            "baseline": baseline[case.id],
            "adapted": adapted,
            "losses": losses,
            "training_tokens": len(targets),
            "seconds": perf_counter() - started,
        }
        save_ledger(OUT / "arc-graft-donor-head-adapt.json", rows)


@torch.inference_mode()
def predict(model, cases, device, views=1, cap=192, batch=6, speculative="auto"):
    from common import END_PAIR_TOKEN_ID, tokens_to_grid
    from evaluate import (
        _build_inference_attempts,
        batched_greedy_generate,
        run_aaivr_on_results,
    )

    dataset = mdlarc_dataset(model, {c.id: c.task for c in cases})
    # The competition release uses a context-wide palette rather than per-grid recoloring.
    dataset.augmentation_sampling_mode = "context_palette"
    attempts = _build_inference_attempts(dataset, "test", None, None, views, views > 1)
    official_rows, counts = [], {}
    for offset in range(0, len(attempts), batch):
        group = attempts[offset : offset + batch]
        begin = perf_counter()
        sequences = batched_greedy_generate(
            model,
            [r.prompt for r in group],
            [r.task_embedding_ids for r in group],
            device,
            max_new_tokens=cap,
            cached_positions=[r.positions for r in group],
            dihedral_ids=[r.dihedral_index for r in group],
            pair_identity_ids=[r.pair_identity_ids for r in group],
            cuda_graphs=False,
            speculative=speculative,
        )
        sync(device)
        elapsed = (perf_counter() - begin) / len(group)
        for row, written in zip(group, sequences, strict=True):
            emitted = written[len(row.prompt) :]
            complete = END_PAIR_TOKEN_ID in emitted
            cut = emitted[: emitted.index(END_PAIR_TOKEN_ID)] if complete else []
            data = {
                "task_id": row.task_id,
                "pair_index": row.pair_index,
                "output_grid": tokens_to_grid(cut),
                "original_input": row.original_input,
                "dihedral_index": row.dihedral_index,
                "color_mapping": row.color_mapping,
                "source_colors": row.source_colors,
                "scale_factor": row.scale_factor,
            }
            official_rows.append(data)
            key = row.task_id.split("/")[-1]
            counts.setdefault(key, []).append(
                {
                    "complete": complete,
                    "tokens": len(emitted),
                    "seconds": elapsed,
                    "dihedral": row.dihedral_index,
                }
            )
        print(
            "donor",
            model.config.loop_iterations,
            views,
            min(offset + batch, len(attempts)),
            len(attempts),
            flush=True,
        )
    voted = {
        r.task_id.split("/")[-1]: r.selected_outputs
        for r in run_aaivr_on_results(
            official_rows,
            top_k=2,
            discard_input_copies=False,
            rng=random.Random(411721),
        )
    }
    return {
        case.id: {
            "panel": case.panel,
            "family": case.family,
            "top": voted.get(case.id, []),
            "top1": voted.get(case.id, [])[:1] == [gold(case)],
            "top2": gold(case) in voted.get(case.id, []),
            "attempts": counts[case.id],
        }
        for case in cases
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--cap", type=int, default=192)
    parser.add_argument("--views", type=int, default=3)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--head-adapt", action="store_true")
    parser.add_argument("--identity-only", action="store_true")
    args = parser.parse_args()
    if min(args.cap, args.views) < 1:
        parser.error("Use positive token and view limits")
    torch.set_num_threads(3)
    device = torch.device(args.device)
    fit, test = load()
    if args.pilot:
        fit, test = laptop_panel(fit, test)
    checkpoint = load_mdlarc_checkpoint()
    if args.head_adapt:
        small = [c for c in test if c.panel == "arc2-public-exposed"][:2]
        small += [c for c in test if c.panel == "arc-tgi-screened"][:2]
        model = load_mdlarc(checkpoint, 6, device)
        head_adaptation(model, small, device, args.cap)
        return
    path = OUT / "arc-graft-donor.json"
    report = (
        json.loads(path.read_text())
        if args.resume and path.exists()
        else {"panels": {}}
    )
    for name, panel in report["panels"].items():
        panel.setdefault("cap", report.get("cap"))
        panel.setdefault("views", report.get("views") if name == "six-voted" else 1)
    voting = (
        (
            [c for c in test if c.panel == "arc2-public-exposed"][:2]
            + [c for c in test if c.panel == "arc-tgi-screened"][:2]
        )
        if args.pilot
        else test
    )
    schedule = (
        ("six-identity", 6, 1, test),
        ("six-voted", 6, args.views, voting),
        ("one-identity", 1, 1, test),
        ("teacher-fit", 6, 1, fit),
    )
    if args.identity_only:
        schedule = schedule[:1]
    for name, depth, views, cohort in schedule:
        if name in report["panels"]:
            continue
        started = perf_counter()
        model = load_mdlarc(checkpoint, depth, device)
        report["panels"][name] = {
            "rows": predict(
                model,
                cohort,
                device,
                views,
                args.cap,
                speculative=False if args.identity_only else "auto",
            ),
            "seconds": perf_counter() - started,
            "cap": args.cap,
            "views": views,
        }
        save_ledger(path, report)
        del model
        if device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()

"""Reconstruct mdlARC's frozen readout from actual logical loop exits."""

import argparse
from collections import defaultdict
from unittest.mock import patch

import torch

from atlas.iteration3.donor_transfer import pack
from atlas.iteration3.donors import load_mdlarc, load_mdlarc_checkpoint, mdlarc_dataset

from .arc_graft import SLOTS
from .arc_graft_data import gold, laptop_panel, load, save_ledger
from .arc_representation import batches, native_answers, native_task
from .benchmark import OUT


@torch.no_grad()
def reconstruct(model, tasks, device):
    args, edges, lengths = pack(tasks, device)
    last = max(model._loop_iteration_end)
    processed, raw = {}, []
    kwargs_at_loop = {}
    apply_loop_output = model._loop_output

    def capture_processed(hidden, state, logical):
        output, state = apply_loop_output(hidden, state, logical)
        if logical in model._loop_iteration_end:
            processed[model._loop_iteration_end[logical]] = output
        return output, state

    def capture_args(_module, _args, kwargs):
        # Native coda receives the same attention, positions, residuals and conditioning
        # as the loop. Its value embedding is selected for its own physical layer.
        kwargs_at_loop.update(kwargs)

    def capture_raw(_module, _args, hidden):
        raw.append(hidden)

    block = model.blocks[model.config.loop_end_layer - 1]
    with (
        patch.object(model, "_loop_output", side_effect=capture_processed),
        block.register_forward_pre_hook(capture_args, with_kwargs=True),
        block.register_forward_hook(capture_raw),
    ):
        original = model(**args)["logits"]

    def apply_coda(hidden, omit=None):
        for physical in model.layer_schedule[last + 1 :]:
            if physical == omit:
                continue
            kwargs = {
                k: v
                for k, v in kwargs_at_loop.items()
                if k not in ("norm_gains", "skip_ff", "value_embed")
            }
            kwargs["value_embed"] = model._lookup_value_embedding(
                physical, args["example_ids"]
            )
            hidden = model.blocks[physical](hidden, **kwargs)
            hidden = hidden * args["attention_mask"].unsqueeze(-1)
        return hidden

    late = processed[model.config.loop_iterations]
    coda = apply_coda(late)
    logits = {
        "reference": original,
        "native-coda-norm-head": model.lm_head(model.norm(coda)),
        "head-without-final-norm": model.lm_head(coda),
        "no-coda": model.lm_head(model.norm(late)),
        "raw-hook-native-coda": model.lm_head(model.norm(apply_coda(raw[-1]))),
    }
    for physical in model.layer_schedule[last + 1 :]:
        logits[f"omit-coda-{physical}"] = model.lm_head(
            model.norm(apply_coda(late, omit=physical))
        )
    for depth in (1, 2, 4):
        logits[f"early-{depth}-native-coda"] = model.lm_head(
            model.norm(apply_coda(processed[depth]))
        )
    torch.testing.assert_close(
        logits["native-coda-norm-head"], original, atol=0, rtol=0
    )
    return logits, args["input_ids"], edges, lengths, model.layer_schedule[last + 1 :]


def rank_rows(cases, runs, ids, edges, lengths):
    result = defaultdict(list)
    for mode, logits in runs.items():
        for i, (c, edge, length) in enumerate(zip(cases, edges, lengths, strict=True)):
            reference = runs["reference"][i, edge:length].float()
            candidate = logits[i, edge:length].float()
            scores = candidate[:-1]
            labels = ids[i, edge + 1 : length]
            colors = labels < 10
            result[mode].append(
                {
                    "id": c.id,
                    "panel": c.panel,
                    "max_logit_delta": float((candidate - reference).abs().max()),
                    "boundary_next": int(candidate[0].argmax()),
                    "boundary_next_reference": int(reference[0].argmax()),
                    "next_argmax_agreement": int(
                        (candidate.argmax(-1) == reference.argmax(-1)).sum()
                    ),
                    "next_positions": len(candidate),
                    "cell_top1": int(
                        (scores[colors].argmax(-1) == labels[colors]).sum()
                    ),
                    "cells": int(colors.sum()),
                }
            )
    return result


class NativeCursor:
    """Step the original cached donor and expose the actual logical loop exits."""

    def __init__(self, model, attempts, device, cap, capture=True):
        from common import END_PAIR_TOKEN_ID
        from evaluate import BatchGridState, _prefill_prompts

        self.model = model
        self.device = device
        self.stop = END_PAIR_TOKEN_ID
        self.steps = 0
        self.capture = capture
        self.exits = {}
        self.prefill = self.observe(
            _prefill_prompts,
            model,
            [a.prompt for a in attempts],
            [a.task_embedding_ids for a in attempts],
            device,
            max_new_tokens=cap,
            cached_positions=[a.positions for a in attempts],
            dihedral_ids=[a.dihedral_index for a in attempts],
            pair_identity_ids=[a.pair_identity_ids for a in attempts],
        )
        self.position = torch.tensor([self.prefill.current_len], device=device)
        self.remaining = min(cap, self.prefill.max_model_len - self.prefill.current_len)
        self.grid = BatchGridState(self.prefill.initial_state)
        self.finished = self.prefill.finished
        self.logits = self.prefill.outputs["logits"][:, -1]

    def observe(self, forward, *args, **kwargs):
        if not self.capture:
            return forward(*args, **kwargs)
        emit = self.model._loop_output

        def tap(hidden, state, logical):
            hidden, state = emit(hidden, state, logical)
            step = self.model._loop_iteration_end.get(logical)
            if step in SLOTS:
                self.exits[step] = hidden[:, -1].clone()
            return hidden, state

        def read_coda(_module, args):
            self.post_coda = args[0][:, -1].clone()

        with (
            patch.object(self.model, "_loop_output", side_effect=tap),
            self.model.lm_head.register_forward_pre_hook(read_coda),
        ):
            return forward(*args, **kwargs)

    def advance(self, tokens):
        if self.steps >= self.remaining:
            raise ValueError("The native cursor has exhausted its token budget")
        if tokens.shape != self.finished.shape:
            raise ValueError("The cursor needs one token per puzzle")
        tokens = torch.where(self.finished, self.stop, tokens)
        p = self.prefill
        self.finished = self.finished | (tokens == self.stop)
        coordinates = self.grid.update(tokens).unsqueeze(1)
        p.attention_mask[:, self.position] = (~self.finished).unsqueeze(1)
        output = self.observe(
            self.model.forward_generate,
            input_ids=tokens.unsqueeze(1),
            example_ids=p.example_ids,
            dihedral_ids=p.dihedral_ids,
            past_key_values=tuple(p.past_key_values),
            positions_3d=coordinates,
            attention_mask=p.attention_mask,
            cache_position=self.position,
            conditioning_embeds=p.conditioning_embeds,
            value_embeds=p.value_embeds,
            **p.split_kwargs,
        )
        self.steps += 1
        self.position.add_(1)
        self.logits = output["logits"][:, -1]


@torch.inference_mode()
def cursor_check(model, cases, device):
    from evaluate import _build_inference_attempts, batched_greedy_generate

    dataset = mdlarc_dataset(model, {c.id: c.task for c in cases})
    dataset.augmentation_sampling_mode = "context_palette"
    attempts = _build_inference_attempts(dataset, "test", None, None, 1, False)
    cap = 24
    cursor = NativeCursor(model, attempts, device, cap)
    initial = cursor.exits[6].float()
    snapshots = {0: [0.0] * len(attempts)}
    tokens = []
    for i in range(cursor.remaining):
        next_tokens = torch.where(
            cursor.finished, cursor.stop, cursor.logits.argmax(-1)
        )
        tokens.append(next_tokens.tolist())
        cursor.advance(next_tokens)
        if i + 1 in (1, 2, 4, 8, 16, 24):
            snapshots[i + 1] = torch.linalg.vector_norm(
                cursor.exits[6].float() - initial, dim=-1
            ).tolist()
        if bool(cursor.finished.all()):
            break
    reference = batched_greedy_generate(
        model,
        [a.prompt for a in attempts],
        [a.task_embedding_ids for a in attempts],
        device,
        max_new_tokens=cap,
        cached_positions=[a.positions for a in attempts],
        dihedral_ids=[a.dihedral_index for a in attempts],
        pair_identity_ids=[a.pair_identity_ids for a in attempts],
        speculative=False,
        decode_cache="full",
        cuda_graphs=False,
    )
    rows = []
    for a, actual, ref in zip(
        attempts, zip(*tokens, strict=True), reference, strict=True
    ):
        trimmed = (
            actual[: actual.index(cursor.stop) + 1] if cursor.stop in actual else actual
        )
        expected = tuple(ref[len(a.prompt) :])
        if trimmed != expected:
            raise ValueError(
                f"Stepped donor changed the native token sequence for {a.task_id}"
            )
        rows.append(
            {"id": a.task_id, "tokens": trimmed, "terminated": cursor.stop in trimmed}
        )
    save_ledger(
        OUT / "arc-native-cursor.json",
        {"cap": cap, "rows": rows, "exit6_l2_from_prefill": snapshots},
    )
    print("native cursor parity", len(rows), "final step", cursor.steps, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--cursor", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(3)
    fit, cases = load()
    model = load_mdlarc(load_mdlarc_checkpoint(), 6, device).requires_grad_(False)
    if args.cursor:
        _, pilot = laptop_panel(fit, cases)
        cursor_check(model, pilot[:2] + pilot[4:6], device)
        return
    answers = native_answers()
    panels = {}
    for name, cohort in (
        ("prompt", cases),
        ("native-completion", [c for c in cases if c.id in answers]),
        ("gold-completion", cases),
    ):
        panel = defaultdict(list)
        for group in batches(cohort, 4):
            tasks = [
                native_task(
                    c,
                    answers[c.id]
                    if name == "native-completion"
                    else gold(c)
                    if name == "gold-completion"
                    else None,
                )
                for c in group
            ]
            logits, ids, edges, lengths, coda = reconstruct(model, tasks, device)
            for arm, rows in rank_rows(group, logits, ids, edges, lengths).items():
                panel[arm].extend(rows)
        panels[name] = panel
        print(name, len(cohort), list(coda), flush=True)
        save_ledger(
            OUT / "arc-native-head.json", {"coda_layers": list(coda), "panels": panels}
        )


if __name__ == "__main__":
    main()

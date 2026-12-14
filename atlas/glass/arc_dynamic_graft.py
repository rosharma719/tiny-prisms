"""Compare frozen ARC boundary readouts under a fixed, interactive token schedule."""

import argparse
import json
import random
from dataclasses import dataclass
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from atlas.iteration3.donor_transfer import pack
from atlas.iteration3.donors import load_mdlarc, load_mdlarc_checkpoint, sync

from .arc_graft import decoder_for
from .arc_graft_data import gold, grid_text, laptop_panel, load, question, save_ledger
from .arc_native_head import NativeCursor
from .arc_oracle_v2 import left_pad, single_id
from .arc_recurrence_phase import NativeCost, attempts_for
from .arc_representation import batches, native_answers, native_task
from .benchmark import OUT

SEED = 411759
REFRESH = 4
ARMS = (
    "frozen",
    "native",
    "tool",
    "recurrent-static",
    "post-coda-static",
    "recurrent-open",
    "post-coda-open",
    "recurrent-closed",
    "post-coda-closed",
    "recurrent-shuffled",
    "post-coda-shuffled",
    "logit-open",
    "logit-closed",
)
RECOVERY = (
    "frozen",
    "native",
    "post-coda-open",
    "recurrent-closed",
    "post-coda-closed",
    "post-coda-shuffled",
    "logit-closed",
)


def dynamic_panel(fit, test):
    fit, pilot = laptop_panel(fit, test)
    # Input-size ordering within each original pilot panel. The longer public
    # puzzles stay in the separate native recurrence replay.
    return random.Random(411723).sample(fit, len(fit))[:8], pilot[:2] + pilot[4:8]


def observed_shape(case):
    g = gold(case)
    return len(g), len(g[0])


def events(shape):
    h, w = shape
    return [
        slot for row in range(h) for slot in ([-1] * w + ([-2] if row < h - 1 else []))
    ]


def prompt_for(case, shape, suggestion=None):
    h, w = shape
    text = question(case, suggestion).removesuffix("Output:")
    return text + f"Output dimensions: {h} rows, {w} columns.\nOutput:"


def recipient_prompt(arm, case, shape, suggestion):
    """The recipient's prompt. Only the delegation arms see the native grid."""
    h, w = shape
    dims = f"Output dimensions: {h} rows, {w} columns.\n"
    if arm == "tool":
        return prompt_for(case, shape, suggestion)
    if arm == "tool-answer":
        # The solver's grid sits after the query, framed as this query's answer.
        text = question(case).removesuffix("Output:")
        return (
            text
            + f"A verified solver's output for this input is: {grid_text(suggestion)};\n"
            + "Copy that output exactly.\n"
            + dims
            + "Output:"
        )
    if arm == "copy":
        # The qualified copy contract, with no demonstrations.
        from .arc_oracle_v2 import copy_prompt

        return copy_prompt(suggestion).removesuffix("Output:") + dims + "Output:"
    return prompt_for(case, shape)


def refresh_indices(events_by_position):
    """Map each color position to the most recent scheduled readout position."""
    colors = 0
    indices = []
    latest = 0
    for i, item in enumerate(events_by_position):
        if item == -1:
            if colors % REFRESH == 0:
                latest = i
            indices.append(latest)
            colors += 1
    return indices


class ColorHead:
    def __init__(self, decoder):
        self.weight = (
            decoder.model.lm_head.weight[
                [single_id(decoder, str(x)) for x in range(10)]
            ]
            .detach()
            .float()
        )

    def __call__(self, hidden):
        return F.linear(hidden.float(), self.weight.to(hidden.device))


class OutputAdapter(nn.Module):
    def __init__(self, donor_width, recipient_width):
        super().__init__()
        self.map = nn.Sequential(
            nn.LayerNorm(donor_width),
            nn.Linear(donor_width, 128),
            nn.GELU(),
            nn.Linear(128, recipient_width),
        )
        nn.init.zeros_(self.map[-1].weight)
        nn.init.zeros_(self.map[-1].bias)

    def forward(self, states):
        return self.map(states.float())


@torch.no_grad()
def fitting_rows(donor, decoder, cases, device):
    result = {}
    for group in batches(cases, 4):
        native, boundaries, _ = pack([native_task(c, gold(c)) for c in group], device)
        block = donor.blocks[donor.config.loop_end_layer - 1]
        raw, coda = [], []

        def raw_hook(_module, _args, state, raw=raw):
            raw.append(state)

        def coda_hook(_module, args, coda=coda):
            coda.append(args[0])

        with (
            block.register_forward_hook(raw_hook),
            donor.lm_head.register_forward_pre_hook(coda_hook),
        ):
            donor(**native)
        grids = [gold(c) for c in group]
        hidden, labels = decoder._forward_full(
            [decoder.pre_ids(prompt_for(c, observed_shape(c))) for c in group],
            None,
            [decoder.answer_ids(grid_text(grid) + ";") for grid in grids],
        )
        digit_ids = torch.tensor(
            [single_id(decoder, str(x)) for x in range(10)], device=device
        )
        for j, (case, boundary, grid) in enumerate(
            zip(group, boundaries, grids, strict=True)
        ):
            shapes = events(observed_shape(case))
            colors = torch.tensor([x for row in grid for x in row], device=device)
            native_digits = native["input_ids"][
                j, boundary + 1 : boundary + 1 + len(shapes)
            ]
            native_mask = torch.tensor([x == -1 for x in shapes], device=device)
            text_mask = torch.isin(labels[j, 1:], digit_ids)
            if not torch.equal(native_digits[native_mask], colors) or not torch.equal(
                labels[j, 1:][text_mask], digit_ids[colors]
            ):
                raise ValueError(f"ARC and Qwen cell alignment disagrees on {case.id}")
            selected = torch.tensor(refresh_indices(shapes), device=device) + boundary
            result[case.id] = {
                "target": colors.cpu(),
                "qwen": hidden[j, :-1][text_mask].float().cpu(),
                "recurrent": raw[-1][j, selected].float().cpu(),
                "post-coda": coda[0][j, selected].float().cpu(),
            }
    return result


def fit_adapters(rows, cases, head, steps, device):
    modules = {}
    for boundary in ("recurrent", "post-coda"):
        first = rows[cases[0].id]
        for static in (False, True):
            torch.manual_seed(SEED)
            module = OutputAdapter(first[boundary].size(-1), first["qwen"].size(-1))
            opt = torch.optim.AdamW(module.parameters(), lr=0.001)
            for step in range(steps):
                row = rows[cases[step % len(cases)].id]
                states = (
                    row[boundary][:1].expand_as(row[boundary])
                    if static
                    else row[boundary]
                )
                loss = F.cross_entropy(
                    head(row["qwen"] + module(states)), row["target"]
                )
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    module.parameters(), 1, error_if_nonfinite=True
                )
                opt.step()
            key = boundary + ("-static" if static else "-dynamic")
            modules[key] = module.eval().to(device)
            print("fit", key, round(loss.item(), 4), flush=True)
    return modules


@dataclass
class DonorFrame:
    recurrent: torch.Tensor
    coda: torch.Tensor
    colors: torch.Tensor

    @classmethod
    def read(cls, cursor):
        return cls(cursor.exits[6], cursor.post_coda, cursor.logits[:, :10])

    def below(self, arm):
        return self.recurrent if arm.startswith("recurrent") else self.coda


class QwenCursor:
    def __init__(self, decoder, prompts):
        self.model = decoder.model.model
        # Match the LRT assistant opening used for teacher-forced fitting.
        sources = [decoder.pre_ids(p) + decoder.post_ids for p in prompts]
        ids, self.mask = left_pad(sources, decoder)
        self.lengths = [len(p) for p in sources]
        self.cache = None
        self.advance(ids, None)

    def advance(self, ids, active):
        if active is not None:
            self.mask = torch.cat((self.mask, active[:, None].long()), dim=1)
        positions = (self.mask.cumsum(-1) - 1).clamp_min(0)[:, -ids.size(1) :]
        result = self.model(
            input_ids=ids,
            attention_mask=self.mask,
            position_ids=positions,
            past_key_values=self.cache,
            use_cache=True,
        )
        self.cache = result.past_key_values
        self.hidden = result.last_hidden_state[:, -1]


class QwenCost:
    def __init__(self, decoder):
        self.dense = 2 * sum(
            m.weight.numel()
            for m in decoder.model.model.modules()
            if isinstance(m, nn.Linear)
        )
        config = decoder.model.config
        self.attention = (
            4 * config.num_hidden_layers * config.num_attention_heads * config.head_dim
        )
        self.head = 2 * 10 * decoder.hidden

    def prefill(self, n):
        return n * self.dense + self.attention * n * (n + 1) // 2

    def step(self, n):
        return self.dense + self.attention * n


def panel_schedule(shapes, device):
    seqs = [events(shape) for shape in shapes]
    return torch.tensor(
        [row + [-3] * (max(map(len, seqs)) - len(row)) for row in seqs],
        device=device,
    )


def refresh_schedule(shapes, count):
    signals = torch.zeros((len(shapes), count), dtype=torch.bool)
    for j, shape in enumerate(shapes):
        signals[j, list(set(refresh_indices(events(shape))))] = True
    return signals


def make_cursor(donor, ordered, device, cap):
    by_id = {a.task_id.split("/")[-1]: a for a in attempts_for(donor, ordered)}
    return NativeCursor(donor, [by_id[c.id] for c in ordered], device, cap)


def native_token(colors, slot):
    from common import END_PAIR_TOKEN_ID, NEXT_LINE_TOKEN_ID

    return torch.where(
        slot == -1,
        colors,
        torch.where(slot == -2, NEXT_LINE_TOKEN_ID, END_PAIR_TOKEN_ID),
    )


def grid_from_colors(colors, shape):
    h, w = shape
    return [colors[i * w : (i + 1) * w] for i in range(h)]


def unpack_colors(outputs, shapes):
    tokens = torch.stack(outputs).T.tolist()
    return [
        grid_from_colors(
            [color for slot, color in zip(events(shape), row) if slot == -1], shape
        )
        for row, shape in zip(tokens, shapes, strict=True)
    ]


@torch.inference_mode()
def open_trace(donor, cases, shapes, schedule, device):
    cursor = make_cursor(donor, cases, device, schedule.size(1))
    frames, outputs = [], []
    for i, slot in enumerate(schedule.T):
        frame = DonorFrame.read(cursor)
        frames.append(frame)
        colors = frame.colors.argmax(-1)
        outputs.append(colors)
        if i + 1 < schedule.size(1):
            cursor.advance(native_token(colors, slot))
    return frames, unpack_colors(outputs, shapes)


@torch.inference_mode()
def donor_order(arm, cases):
    return (
        [cases[1], cases[0]] + cases[3:] + cases[2:3]
        if arm.endswith("-shuffled")
        else cases
    )


@torch.inference_mode()
def rollout(
    arm,
    donor,
    decoder,
    modules,
    cases,
    shapes,
    schedule,
    refresh,
    open_frames,
    suggestions,
    head,
    recovery,
    device,
    donor_cases=None,
):
    logits_interface = arm.startswith("logit")
    closed = arm.endswith(("-closed", "-shuffled")) or arm == "native"
    shuffled = arm.endswith("-shuffled")
    static = arm.endswith("-static")
    native_only = arm == "native"
    # A caller that splits a panel passes each row's donor case explicitly.
    aliases = donor_cases if donor_cases is not None else donor_order(arm, cases)
    # The shuffled permutation stays within the exposed and screened panels.
    if shuffled and any(
        a.panel != b.panel or a.family == b.family
        for a, b in zip(cases, aliases, strict=True)
    ):
        raise ValueError("A dynamic shuffle must change only the donor family")
    cursor = make_cursor(donor, aliases, device, schedule.size(1)) if closed else None
    recipient = (
        None
        if native_only
        else QwenCursor(
            decoder,
            [
                recipient_prompt(arm, c, shape, suggestions[j])
                for j, (c, shape) in enumerate(zip(cases, shapes, strict=True))
            ],
        )
    )
    prior = open_frames[0]
    module = None
    if arm.startswith(("recurrent", "post-coda")):
        boundary = "recurrent" if arm.startswith("recurrent") else "post-coda"
        module = modules[boundary + ("-static" if static else "-dynamic")]
    digit_ids = torch.tensor(
        [single_id(decoder, str(i)) for i in range(10)], device=device
    )
    pipe, stop = single_id(decoder, "|"), single_id(decoder, ";")
    correction = torch.zeros((len(cases), 10), device=device)
    adapter_flops = 0
    outputs = []
    # This tensor is only used by the separate error-injection assay.
    first_error = (
        torch.tensor([(gold(c)[0][0] + 1) % 10 for c in cases], device=device)
        if recovery
        else None
    )
    for i, slot in enumerate(schedule.T):
        frame = DonorFrame.read(cursor) if closed else open_frames[i]
        event_column = refresh[:, i]
        refresh_rows = event_column.nonzero(as_tuple=True)[0].to(device)
        if native_only:
            scores = frame.colors
        else:
            if len(refresh_rows) and module is not None:
                if not static or i == 0:
                    correction[refresh_rows] = head(
                        module((prior if static else frame).below(arm)[refresh_rows])
                    )
                    adapter_flops += (
                        len(refresh_rows)
                        * 2
                        * (
                            sum(
                                m.weight.numel()
                                for m in module.modules()
                                if isinstance(m, nn.Linear)
                            )
                            + 10 * decoder.hidden
                        )
                    )
            elif len(refresh_rows) and logits_interface:
                correction[refresh_rows] = F.log_softmax(
                    frame.colors[refresh_rows].float(), dim=-1
                )
            scores = head(recipient.hidden) + correction
        colors = scores.argmax(-1)
        if first_error is not None and i == 0:
            colors = first_error
        outputs.append(colors)
        if i + 1 == schedule.size(1):
            break
        if closed:
            cursor.advance(native_token(colors, slot))
        if recipient is not None:
            ids = torch.where(
                slot == -1, digit_ids[colors], torch.where(slot == -2, pipe, stop)
            )
            recipient.advance(ids[:, None], slot != -3)
    return unpack_colors(outputs, shapes), adapter_flops


def scores_for(cases, grids, recovery):
    rows = []
    for case, grid in zip(cases, grids, strict=True):
        target = gold(case)
        h, w = len(target), len(target[0])
        exact_shape = len(grid) == h and all(len(row) == w for row in grid)
        flat = [x for row in grid for x in row]
        truth = [x for row in target for x in row]
        offset = int(recovery)
        rows.append(
            {
                "id": case.id,
                "panel": case.panel,
                "grid": grid,
                "shape_exact": exact_shape,
                "exact": exact_shape and flat[offset:] == truth[offset:],
                "cell_correct": sum(
                    a == b for a, b in zip(flat[offset:], truth[offset:])
                )
                if exact_shape
                else 0,
                "cells": len(truth) - offset,
                "first_error": flat[0] != truth[0],
            }
        )
    return rows


def ideal_cost(
    model, recipient, cases, shapes, arm, suggestions, adapter_flops, decoder
):
    native = NativeCost(model)
    rows = attempts_for(model, cases)
    context = {a.task_id.split("/")[-1]: len(a.prompt) for a in rows}
    d = sum(
        native.prefill(context[c.id])
        + sum(native.step(context[c.id] + j) for j in range(1, len(events(s))))
        for c, s in zip(donor_order(arm, cases), shapes, strict=True)
    )
    r = 0
    if arm != "native":
        for i, (c, shape) in enumerate(zip(cases, shapes, strict=True)):
            pre = len(
                decoder.pre_ids(
                    recipient_prompt(arm, c, shape, suggestions[i])
                )
            ) + len(decoder.post_ids)
            ev = events(shape)
            r += recipient.prefill(pre) + sum(
                recipient.step(pre + j) for j in range(1, len(ev))
            )
            r += sum(e == -1 for e in ev) * recipient.head
    return {
        "donor": d,
        "recipient": r,
        "adapter": adapter_flops,
        "total": d + r + adapter_flops,
    }


def predicted_shapes(cases):
    answers = native_answers()
    shapes = []
    for c in cases:
        grid = answers[c.id] if c.id in answers else c.task["test"][0]["input"]
        shapes.append((len(grid), len(grid[0])))
    return shapes


def shape_audit(cases):
    output = {}
    for panel in dict.fromkeys(c.panel for c in cases):
        group = [c for c in cases if c.panel == panel]
        guesses = predicted_shapes(group)
        output[panel] = {
            "total": len(group),
            "exact": sum(
                g == observed_shape(c) for c, g in zip(group, guesses, strict=True)
            ),
        }
    return output


def shape_predictor_cost(donor, cases):
    from .arc_representation import DONOR_LEDGER

    rows = json.loads(DONOR_LEDGER.read_text())["panels"]["six-identity"]["rows"]
    calculate = NativeCost(donor)
    cost = 0
    for a in attempts_for(donor, cases):
        row = rows[a.task_id.split("/")[-1]]
        prefix = len(a.prompt)
        native_steps = row["attempts"][0]["tokens"]
        cost += calculate.prefill(prefix)
        cost += sum(calculate.step(prefix + j) for j in range(1, native_steps))
    return cost


def make_report(args, fit, cases, shapes):
    report = {
        "steps": args.steps,
        "refresh_colors": REFRESH,
        "shape_source": "archived native prediction or input fallback"
        if args.predicted_shapes
        else "gold",
        "shapes": [list(s) for s in shapes],
        "fit_ids": [c.id for c in fit],
        "test_ids": [c.id for c in cases],
        "shape_exact": sum(
            s == observed_shape(c) for c, s in zip(cases, shapes, strict=True)
        ),
        "arms": {},
        "recovery": {},
    }
    path = OUT / (
        "arc-dynamic-predicted.json"
        if args.predicted_shapes
        else "arc-dynamic-graft.json"
    )
    if args.resume and path.exists():
        old = json.loads(path.read_text())
        if any(
            old.get(k) != v for k, v in report.items() if k not in ("arms", "recovery")
        ):
            raise ValueError("Resume requires the same shape source, fits and cases")
        report = old
    return path, report


def reuse_equivalent_shape_run(args, report, path, donor, cases):
    if not args.predicted_shapes:
        return False
    reference = OUT / "arc-dynamic-graft.json"
    if not reference.exists():
        return False
    old = json.loads(reference.read_text())
    if any(
        old[k] != report[k]
        for k in ("steps", "refresh_colors", "shapes", "fit_ids", "test_ids")
    ):
        return False
    if any(arm not in old["arms"] for arm in args.arms):
        return False
    shape_cost = shape_predictor_cost(donor, cases)
    for arm in args.arms:
        record = old["arms"][arm]
        cost = record["estimated_flops"]
        report["arms"][arm] = dict(
            record,
            reused_identical_shape_schedule=True,
            estimated_flops=dict(
                cost, shape_predictor=shape_cost, total=cost["total"] + shape_cost
            ),
        )
    save_ledger(path, report)
    print(
        "Archived native shapes give identical output schedules on all cases.",
        flush=True,
    )
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument(
        "--recovery-arms", nargs="*", choices=RECOVERY, default=RECOVERY
    )
    parser.add_argument("--predicted-shapes", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Use a positive update count")
    if args.predicted_shapes:
        args.recovery_arms = ()
    torch.set_num_threads(3)
    device = torch.device(args.device)
    source_fit, test = load()
    fit, cases = dynamic_panel(source_fit, test)
    shapes = (
        predicted_shapes(cases)
        if args.predicted_shapes
        else [observed_shape(c) for c in cases]
    )
    path, report = make_report(args, fit, cases, shapes)
    if args.predicted_shapes:
        report["shape_audit"] = shape_audit(test)
    if all(m in report["arms"] for m in args.arms) and all(
        m in report["recovery"] for m in args.recovery_arms
    ):
        return
    checkpoint = load_mdlarc_checkpoint()
    donor = load_mdlarc(checkpoint, 6, device).requires_grad_(False)
    if reuse_equivalent_shape_run(args, report, path, donor, cases):
        return
    shape_cost = shape_predictor_cost(donor, cases) if args.predicted_shapes else 0
    decoder = decoder_for(device, float32=False)
    head = ColorHead(decoder)
    reader_source = OUT / "arc-dynamic-fit-states.pt"
    if reader_source.exists():
        fit_rows = torch.load(reader_source, map_location="cpu", weights_only=True)
        if list(fit_rows) != [c.id for c in fit]:
            raise ValueError("Cached fittings have different cases")
    else:
        fit_rows = fitting_rows(donor, decoder, fit, device)
        torch.save(fit_rows, reader_source)
    modules = fit_adapters(fit_rows, fit, head, args.steps, device)
    schedule = panel_schedule(shapes, device)
    refresh = refresh_schedule(shapes, schedule.size(1))
    head_cost = QwenCost(decoder)
    open_frames, suggestions = open_trace(donor, cases, shapes, schedule, device)
    for panel, arms in (("arms", args.arms), ("recovery", args.recovery_arms)):
        recovery = panel == "recovery"
        for arm in arms:
            if arm in report[panel]:
                continue
            started = perf_counter()
            if arm == "native" and not recovery:
                grids, adapter_flops = suggestions, 0
            else:
                grids, adapter_flops = rollout(
                    arm,
                    donor,
                    decoder,
                    modules,
                    cases,
                    shapes,
                    schedule,
                    refresh,
                    open_frames,
                    suggestions,
                    head,
                    recovery,
                    device,
                )
            sync(device)
            rows = scores_for(cases, grids, recovery)
            cost = ideal_cost(
                donor,
                head_cost,
                cases,
                shapes,
                arm,
                suggestions,
                adapter_flops,
                decoder,
            )
            cost["shape_predictor"] = shape_cost
            cost["total"] += shape_cost
            report[panel][arm] = {
                "rows": rows,
                "seconds": perf_counter() - started,
                "estimated_flops": cost,
            }
            save_ledger(path, report)
            print(
                panel,
                arm,
                sum(r["exact"] for r in rows),
                sum(r["cell_correct"] for r in rows),
                flush=True,
            )


if __name__ == "__main__":
    main()

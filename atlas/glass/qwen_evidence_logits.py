"""Measure answer likelihoods and boundary erasure on the original Qwen H3 cases."""

import argparse
import json
from contextlib import ExitStack
from time import perf_counter

import torch

from .arithmetic import load, render
from .arithmetic_transfer import LAYER, gain, norm_match, normalize, prepare, states
from .benchmark import OUT


def evidence_masks(model, tokenizer, encoded, pos, rendered, part="all"):
    width = encoded.input_ids.size(1)
    indices = torch.arange(width, device=pos.device)
    padding = width - encoded.attention_mask.sum(-1)
    headers = [pre.splitlines(keepends=True) for pre, _, _ in rendered]
    boundaries = []
    for n in (1, 2):
        lengths = [
            len(tokenizer.encode("".join(h[:n]), add_special_tokens=False))
            for h in headers
        ]
        boundaries.append(padding + torch.tensor(lengths, device=pos.device))
    begins, middle = boundaries
    key, query = indices[None, None, :], indices[None, :, None]
    after = query >= pos[:, None, None]
    demonstration = (key >= begins[:, None, None]) & (key < pos[:, None, None])
    visible = demonstration
    if part == "first":
        visible = visible & (key < middle[:, None, None])
    elif part == "second":
        visible = visible & (key >= middle[:, None, None])
    causal = (key <= query) & (key >= padding[:, None, None])

    def additive(mask):
        return torch.zeros_like(mask, dtype=model.dtype)[:, None].masked_fill(
            ~mask[:, None], torch.finfo(model.dtype).min
        )

    blocked = additive(causal & ~(after & demonstration))
    restored = additive(causal & ~(after & demonstration & ~visible))
    return blocked, restored, (indices[None, :] - padding[:, None]).clamp_min(0)


@torch.inference_mode()
def score(
    model,
    tokenizer,
    prompts,
    candidates,
    shifts,
    block,
    device,
    *,
    block_evidence=False,
    replace=False,
    pathway=None,
):
    out = []
    for start in range(0, len(prompts), 8):
        panel = prompts[start : start + 8]
        pairs = candidates[start : start + 8]
        continuation = [
            tokenizer.encode(str(x) + "\n", add_special_tokens=False)
            for pair in pairs
            for x in pair
        ]
        rendered = [
            (pre, tail + str(answer) + "\n", gold)
            for (pre, tail, gold), pair in zip(panel, pairs, strict=True)
            for answer in pair
        ]
        encoded, pos = prepare(tokenizer, rendered, device)
        rows = torch.arange(len(rendered), device=device)
        delta = shifts[start : start + 8].repeat_interleave(2, dim=0).to(device)

        visible_mask = None
        if block_evidence:
            part = "all" if pathway is None else pathway[2]
            blocked, visible_mask, positions = evidence_masks(
                model, tokenizer, encoded, pos, rendered, part
            )
            encoded["attention_mask"] = blocked
            encoded["position_ids"] = positions

        def patch(_module, _args, value, rows=rows, pos=pos, delta=delta):
            z = value.clone()
            z[rows, pos] = (delta if replace else z[rows, pos].float() + delta).to(z)
            return z

        with ExitStack() as stack:
            if block is not None:
                stack.enter_context(block.register_forward_hook(patch))
            if pathway is not None:
                layers, heads, _part = pathway
                if heads is None:
                    mask = visible_mask
                else:
                    head_selection = torch.tensor(
                        [h in heads for h in range(model.config.num_attention_heads)],
                        device=device,
                    )
                    mask = torch.where(
                        head_selection[None, :, None, None],
                        visible_mask,
                        encoded["attention_mask"],
                    )

                def permit(_module, args, kwargs, mask=mask):
                    return args, dict(kwargs, attention_mask=mask)

                for layer in layers:
                    stack.enter_context(
                        model.model.layers[layer].self_attn.register_forward_pre_hook(
                            permit, with_kwargs=True
                        )
                    )
            hidden = model.model(**encoded, use_cache=False).last_hidden_state
        pieces = []
        for row, half in enumerate(continuation):
            if encoded.input_ids[row, -len(half) :].tolist() != half:
                raise RuntimeError("Retokenized answer")
            pieces.append(hidden[row, -len(half) - 1 : -1])
        logits = model.lm_head(torch.cat(pieces)).float()
        totals, first = [], []
        for part, truth in zip(
            logits.split(list(map(len, continuation))), continuation, strict=True
        ):
            lp = part.log_softmax(-1)
            totals.append(
                lp[
                    torch.arange(len(truth), device=device),
                    torch.tensor(truth, device=device),
                ]
                .sum()
                .item()
            )
            first.append(part[0].cpu())
        for i in range(0, len(totals), 2):
            out.append((totals[i], totals[i + 1], first[i]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--block-evidence", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    start = perf_counter()
    original = json.loads((OUT / "arithmetic-transfer-math-unary.json").read_text())
    target, donor = original["target"], original["donors"]
    device = torch.device(args.device)
    model, tokenizer = load("math", device)
    block = model.model.layers[LAYER]

    def trace(rows, count, **kwargs):
        return states(
            model, tokenizer, [render(r, count, **kwargs) for r in rows], block, device
        )

    canonical, alternate = [
        trace(donor, 1, style=style) - trace(donor, 0, irrelevant=True, style=style)
        for style in ("default", "reordered")
    ]
    paired = (normalize(canonical) + normalize(alternate)) / 2
    axes = gain(paired)
    rng = torch.Generator().manual_seed(128016)
    signs = (
        torch.arange(len(donor))[torch.randperm(len(donor), generator=rng)] % 2
    ) * 2 - 1
    shuffled = gain(paired * signs[:, None])
    single = gain(canonical)
    random = normalize(torch.randn(axes.size(), generator=rng))
    donor_by_id = {row["id"]: i for i, row in enumerate(donor)}
    opposite = paired[[donor_by_id[key] for key in original["opposite_donors"]]]
    empty = trace(target, 0)
    candidates = [
        (r["query"][2][r["rule"]], r["query"][2][1 - r["rule"]]) for r in target
    ]
    report = {"layer": LAYER, "panels": {}}
    counts = (2,) if args.block_evidence else (1, 2, 4, "irrelevant")
    for count in counts:
        n = 0 if count == "irrelevant" else count
        kwargs = {"irrelevant": count == "irrelevant"}
        intact = trace(target, n, **kwargs)
        own = intact - empty
        projected = (own @ axes)[:, None] * axes
        control = norm_match((own @ random)[:, None] * random, projected)
        shifts = {
            "clean": torch.zeros_like(own),
            "matched": projected,
            "single": norm_match((own @ single)[:, None] * single, projected),
            "random": control,
            "sign-shuffled": norm_match(
                (own @ shuffled)[:, None] * shuffled, projected
            ),
            "opposite-donor": norm_match((opposite @ axes)[:, None] * axes, projected),
            "remove-direction": -projected,
            "erase-boundary": -own,
            "restore-direction": -own + projected,
            "restore-random": -own + control,
        }
        prompts = [render(r, n, **kwargs) for r in target]
        reference = score(
            model, tokenizer, prompts, candidates, shifts["clean"], block, device
        )
        panel = {
            "clean": [
                {
                    "id": row["id"],
                    "gold_logp": gold,
                    "alternate_logp": alt,
                    "margin": gold - alt,
                    "first_logit_rms": 0.0,
                }
                for row, (gold, alt, _) in zip(target, reference, strict=True)
            ]
        }
        if args.block_evidence:
            shifts = {
                "masked": torch.zeros_like(own),
                "masked+donor": projected,
                "masked+random": control,
                "masked+full-recipient-delta": own,
                "masked+full-recipient-state": intact,
            }
        for name, shift in shifts.items():
            estimates = (
                reference
                if name == "clean"
                else score(
                    model,
                    tokenizer,
                    prompts,
                    candidates,
                    shift,
                    block,
                    device,
                    block_evidence=args.block_evidence,
                    replace=name == "masked+full-recipient-state",
                )
            )
            panel[name] = [
                {
                    "id": row["id"],
                    "gold_logp": gold,
                    "alternate_logp": alt,
                    "margin": gold - alt,
                    "first_logit_rms": (logits - base).square().mean().sqrt().item(),
                }
                for row, (gold, alt, logits), (_, _, base) in zip(
                    target, estimates, reference, strict=True
                )
            ]
        report["panels"][count] = panel
        report["seconds"] = perf_counter() - start
        suffix = "-masked" if args.block_evidence else ""
        (OUT / f"qwen-evidence-logits{suffix}.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(
            count,
            {
                k: round(sum(r["margin"] for r in v) / len(v), 3)
                for k, v in panel.items()
            },
            flush=True,
        )


if __name__ == "__main__":
    main()

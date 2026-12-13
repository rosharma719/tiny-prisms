"""Fit LRT decoder interfaces to frozen Looped mdlARC prefixes."""

import argparse
import hashlib
import json
import random
import sys
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from atlas.iteration3.assets import ROOT
from atlas.iteration3.donor_transfer import pack, random_donor, score_batch
from atlas.iteration3.donors import load_mdlarc, load_mdlarc_checkpoint, sync

from .arc_graft_data import (
    gold,
    grid_text,
    laptop_panel,
    load,
    parse_grid,
    question,
    save_ledger,
)
from .benchmark import OUT

LRT = OUT / "upstream/latent-recurrent-thoughts"
QWEN = OUT / "upstream/qwen3-0.6b"
SHA = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
SLOTS = (1, 2, 4, 6)
ARMS = (
    "frozen",
    "graft",
    "random-core",
    "lrt-scratch",
    "lora",
    "aligned-graft",
    "tool",
    "distill",
    "trace-distill",
)


def lrt_config():
    import yaml

    config = yaml.safe_load((LRT / "configs/base.yaml").read_text())["model"]
    config.update(d_prime=96, K_train=4, K_infer=4)
    config["proposer"].update(blocks=1, mlp_hidden=192)
    config["refiner"].update(S=2, H=1, T=2, mlp_hidden=192)
    return config


def decoder_for(device, float32=False):
    sys.path.insert(0, str(LRT.resolve()))
    from lrt import decoder as upstream
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # The pinned LRT release spells this cache argument cache_kwargs. Recent
    # Transformers sends kwargs instead. The read-only concatenation is unchanged.
    class ReadOnlyLayer(upstream._ReadOnlyLayer):
        def update(self, key_states, value_states, cache_kwargs=None, **_kwargs):
            return super().update(key_states, value_states, cache_kwargs)

    upstream._ReadOnlyLayer = ReadOnlyLayer
    with (QWEN / "model.safetensors").open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != SHA:
            raise RuntimeError("Unexpected Qwen3 weights")
    tokenizer = AutoTokenizer.from_pretrained(QWEN, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        QWEN,
        local_files_only=True,
        dtype=torch.bfloat16 if device.type == "mps" and not float32 else torch.float32,
        attn_implementation="sdpa",
    ).to(device)
    return upstream.FrozenDecoder(model, tokenizer)


@torch.no_grad()
def prefix_states(model, cases, device):
    # The query outputs are deliberately discarded before native tokenization.
    tasks = [
        {"train": c.task["train"], "test": [{"input": c.task["test"][0]["input"]}]}
        for c in cases
    ]
    args, separators, lengths = pack(tasks, device)
    if any(sep + 1 != end for sep, end in zip(separators, lengths, strict=True)):
        raise RuntimeError("Unexpected answer suffix in donor prefix")
    from common import encode_context

    _, query_offsets = zip(
        *(encode_context([], case["test"][0]) for case in tasks), strict=True
    )
    positions = torch.tensor(separators, device=device)
    start = positions - torch.tensor(query_offsets, device=device)
    batches = torch.arange(len(cases), device=device)
    key = torch.arange(args["input_ids"].size(1), device=device).expand(len(cases), -1)
    span = (key >= start[:, None]) & (key <= positions[:, None])
    features = []
    visit = 0

    def capture(_module, _args, value):
        nonlocal visit
        visit += 1
        if visit in SLOTS:
            mean = (value.float() * span[..., None]).sum(1) / span.sum(1)[:, None]
            features.append(0.5 * (value[batches, positions].float() + mean))

    block = model.blocks[model.config.loop_end_layer - 1]
    with block.register_forward_hook(capture):
        model(**args)
    if len(features) != len(SLOTS):
        raise RuntimeError("Native loop schedule differs from the adapter schedule")
    return torch.stack(features, dim=1)


@torch.no_grad()
def cache_features(device, cases):
    started = perf_counter()
    checkpoint = load_mdlarc_checkpoint()
    donor = load_mdlarc(checkpoint, 6, device).requires_grad_(False)
    result = {}
    for arm in ("graft", "random-core"):
        if arm == "random-core":
            random_model = random_donor(checkpoint, device)
            a, b = donor.config.loop_start_layer, donor.config.loop_end_layer
            donor.blocks[a:b].load_state_dict(random_model.blocks[a:b].state_dict())
            del random_model
        result[arm] = {}
        for i in range(0, len(cases), 6):
            subset = cases[i : i + 6]
            f = prefix_states(donor, subset, device).cpu()
            result[arm].update({c.id: row for c, row in zip(subset, f, strict=True)})
            print("prefix", arm, min(i + 6, len(cases)), len(cases), flush=True)
        print("cached", arm, len(cases), flush=True)
    sync(device)
    result["seconds"] = perf_counter() - started
    return result


class Projector(nn.Module):
    def __init__(self, width, target, shell):
        super().__init__()
        self.projection = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 192),
            nn.GELU(),
            nn.Linear(192, target),
        )
        self.shell = shell

    def forward(self, x):
        return self.shell * F.normalize(self.projection(x), dim=-1)


class LRTModule(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        from lrt.modules import Proposer, Refiner

        config = lrt_config()
        self.proposer = Proposer(config, decoder.hidden, decoder.shell)
        self.refiner = Refiner(config, decoder.hidden, decoder.shell)

    def forward(self, x, mask):
        refined, _ = self.refiner(self.proposer(x, mask))
        return refined


def embed_questions(decoder, prompts):
    ids = [
        torch.tensor(
            decoder.tok.encode(p, add_special_tokens=False), device=decoder.device
        )
        for p in prompts
    ]
    positions = torch.tensor([len(row) for row in ids], device=decoder.device)
    padded = pad_sequence(ids, batch_first=True, padding_value=decoder.pad_id)
    mask = (
        torch.arange(padded.shape[-1], device=decoder.device)[None] < positions[:, None]
    )
    return decoder.embed(padded), mask


def generate(decoder, prompts, latents, cap):
    return generate_prefixes(decoder, decoder.prefix_embeds(prompts, latents), cap)


def generate_prefixes(decoder, prefixes, cap):
    width = max(len(p) for p in prefixes)
    padded = []
    for prefix in prefixes:
        padding = decoder.embed(
            torch.full((width - len(prefix),), decoder.pad_id, device=decoder.device)
        )
        padded.append(torch.cat((padding, prefix)))
    padding = torch.tensor([width - len(p) for p in prefixes], device=decoder.device)
    mask = torch.arange(width, device=decoder.device)[None] >= padding[:, None]
    terminator = decoder.tok.encode(";", add_special_tokens=False)
    stops = [
        decoder.eos_id,
        decoder.tok.convert_tokens_to_ids("<|endoftext|>"),
        *terminator,
    ]
    if len(terminator) != 1:
        raise RuntimeError("The decoder terminator needs one token")
    with torch.no_grad():
        generated = decoder.model.generate(
            inputs_embeds=torch.stack(padded),
            attention_mask=mask.long(),
            max_new_tokens=cap,
            do_sample=False,
            eos_token_id=stops,
            pad_token_id=decoder.pad_id,
            temperature=None,
            top_p=None,
            top_k=None,
        )
    outputs = []
    for tokens in generated.tolist():
        end = next((i for i, t in enumerate(tokens) if t in stops), len(tokens))
        text = decoder.tok.decode(tokens[:end], skip_special_tokens=True)
        outputs.append(
            {
                "generated": text,
                "grid": parse_grid(text) if end < len(tokens) else None,
                "complete": end < len(tokens),
                "output_tokens": min(end + 1, len(tokens)),
            }
        )
    return outputs


def features_for(mode, module, cases, prompts, decoder, states):
    if mode in ("graft", "random-core", "aligned-graft"):
        source = "graft" if mode.startswith("aligned") else mode
        return module(
            torch.stack([states[source][case.id] for case in cases]).to(decoder.device)
        )
    if mode == "lrt-scratch":
        return module(*embed_questions(decoder, prompts))
    return None


@torch.no_grad()
def align_decoder(projector, decoder, rows, states):
    # Use paired ARC/English contexts, with the decoder embeddings as a frozen readout space.
    x = torch.cat(
        [
            projector.projection[:-1](states["graft"][r.id].to(decoder.device))
            for r in rows
        ]
    ).cpu()
    targets = []
    for row in rows:
        text = question(row)
        ids = torch.tensor(
            decoder.tok.encode(text, add_special_tokens=False), device=decoder.device
        )
        states_text = (
            decoder.model.model(input_ids=ids[None], use_cache=False)
            .last_hidden_state[0]
            .float()
        )
        indices = torch.linspace(0.5, 1.0, len(SLOTS), device=decoder.device) * (
            len(ids) - 1
        )
        targets.append(F.normalize(states_text[indices.long()], dim=-1).cpu())
    y = torch.cat(targets)
    x = F.pad(x, (0, 1), value=1)
    w = torch.linalg.solve(x.T @ x + 0.5 * torch.eye(x.size(-1)), x.T @ y)
    projector.projection[-1].weight.copy_(w[:-1].T)
    projector.projection[-1].bias.copy_(w[-1])


def wiki_loss(decoder):
    import pyarrow.parquet as pq

    source = ROOT / "assets/wikitext/wikitext2-raw-test.parquet"
    text = "\n".join(pq.read_table(source, columns=["text"])["text"].to_pylist()[:32])
    ids = torch.tensor(
        decoder.tok.encode(text, add_special_tokens=False)[:256], device=decoder.device
    )
    with torch.no_grad():
        hidden = decoder.model.model(
            input_ids=ids[None], use_cache=False
        ).last_hidden_state
        return F.cross_entropy(
            decoder.model.lm_head(hidden[0, :-1]).float(), ids[1:]
        ).item()


def trace_fit(decoder, prompts, target, trace):
    hidden, labels = decoder._forward_full(
        [decoder.pre_ids(prompts[0])], None, [decoder.answer_ids(target)]
    )
    result = decoder._ce_from_hidden(hidden, labels)
    digit_ids = torch.tensor(
        [decoder.tok.encode(str(i), add_special_tokens=False)[0] for i in range(10)],
        device=decoder.device,
    )
    selected = torch.isin(labels[0, 1:], digit_ids)
    traced = trace.to(decoder.device)
    if int(selected.sum()) != len(traced):
        raise RuntimeError("Native and text answer-cell token counts differ")
    predicted = F.linear(
        hidden[0, :-1][selected], decoder.model.lm_head.weight[digit_ids]
    ).float()
    result["loss"] = result["loss"] + 0.35 * F.kl_div(
        predicted.log_softmax(-1), traced, reduction="batchmean", log_target=True
    )
    return result


def prepare_teacher_traces(cases, device, path):
    source = load_mdlarc(load_mdlarc_checkpoint(), 6, device)
    traces = {}
    for i in range(0, len(cases), 6):
        subset = cases[i : i + 6]
        rows = score_batch(source, [case.task for case in subset], device)
        for case, row in zip(subset, rows, strict=True):
            target = row["target"]
            digit = (target >= 0) & (target < 10)
            if target[digit].tolist() != [v for line in gold(case) for v in line]:
                raise RuntimeError("Native trace tokenization disagrees with the grid")
            traces[case.id] = row["output_logits"][digit, :10].log_softmax(-1)
    torch.save(traces, path)


def evaluate(decoder, cases, mode, module, states, tools, cap, greedy_ids):
    scores = []
    with torch.no_grad():
        for i in range(0, len(cases), 6):
            group = cases[i : i + 6]
            prompts = [
                question(c, tools.get(c.id) if mode == "tool" else None) for c in group
            ]
            support = features_for(mode, module, group, prompts, decoder, states)
            ce = decoder.ce(
                prompts,
                support,
                [grid_text(gold(c)) + ";" for c in group],
                use_prefix_cache=False,
            )
            selected = [j for j, c in enumerate(group) if c.id in greedy_ids]
            positions = (
                {
                    idx: row
                    for idx, row in zip(
                        selected,
                        generate(
                            decoder,
                            [prompts[j] for j in selected],
                            None if support is None else support[selected],
                            cap,
                        ),
                        strict=True,
                    )
                }
                if selected
                else {}
            )
            for j, c in enumerate(group):
                row = {
                    "id": c.id,
                    "family": c.family,
                    "panel": c.panel,
                    "nll": ce["nll_per_example"][j].item(),
                    "teacher_forced_exact": bool(ce["em_per_example"][j]),
                    "target_tokens": len(decoder.answer_ids(grid_text(gold(c)) + ";")),
                }
                if j in positions:
                    row.update(positions[j])
                    row["exact"] = row["grid"] == gold(c)
                scores.append(row)
    return scores


def run_arm(mode, decoder, fit, test, states, teacher, tools, args, greedy_ids):
    from peft import LoraConfig, get_peft_model

    started = perf_counter()
    torch.manual_seed(411722)
    module, adapter = None, None
    if mode in ("graft", "random-core", "aligned-graft"):
        width = next(iter(states["graft"].values())).shape[-1]
        module = Projector(width, decoder.hidden, decoder.shell).to(decoder.device)
    elif mode == "lrt-scratch":
        module = LRTModule(decoder).to(decoder.device)
    elif mode in ("lora", "distill", "trace-distill"):
        adapter = get_peft_model(
            decoder.model,
            LoraConfig(r=4, lora_alpha=8, target_modules=("q_proj", "v_proj")),
        )
    alignment_seconds = 0.0
    if mode == "aligned-graft":
        t0 = perf_counter()
        align_decoder(module, decoder, fit[: args.steps], states)
        alignment_seconds = perf_counter() - t0
    params = (
        list(module.parameters())
        if module is not None
        else [p for p in decoder.model.parameters() if p.requires_grad]
    )
    adapter_rows = []
    if params:
        optimizer = torch.optim.AdamW(params, lr=0.001)
        for i in range(args.steps):
            case = fit[i % len(fit)]
            prompts = [question(case)]
            support = features_for(mode, module, [case], prompts, decoder, states)
            chosen = teacher.get(case.id) if mode == "distill" else None
            target = grid_text(chosen or gold(case)) + ";"
            if mode == "trace-distill":
                result = trace_fit(
                    decoder, prompts, target, states["teacher-traces"][case.id]
                )
            else:
                result = decoder.ce(
                    prompts,
                    support,
                    [target],
                    use_prefix_cache=args.fit_cache and module is not None,
                )
            optimizer.zero_grad()
            loss = result["loss"]
            loss.backward()
            try:
                nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"{mode} gradient clipping failed at step {i + 1} on {case.id} "
                    f"with loss {loss.item():.6f}"
                ) from exc
            optimizer.step()
            adapter_rows.append(
                {
                    "id": case.id,
                    "loss": loss.item(),
                    "answer_tokens": result["n_tokens"].item(),
                    "teacher_target": chosen is not None,
                    "prompt_tokens": len(decoder.pre_ids(prompts[0])),
                }
            )
            if (i + 1) % 4 == 0:
                print(mode, i + 1, round(loss.item(), 3), flush=True)
        if module is not None:
            torch.save(module.state_dict(), checkpoint_path(mode, args.float32))
        if adapter is not None:
            adapter.save_pretrained(checkpoint_path(mode, args.float32))
    sync(decoder.device)
    train_seconds = perf_counter() - started
    scores = evaluate(decoder, test, mode, module, states, tools, args.cap, greedy_ids)
    wiki = wiki_loss(decoder)
    counts = sum(x.get("exact", False) for x in scores)
    if adapter is not None:
        adapter.unload()
        decoder.model.requires_grad_(False).eval()
    return {
        "rows": scores,
        "fit": adapter_rows,
        "trainable": sum(p.numel() for p in params),
        "align_seconds": alignment_seconds,
        "train_seconds": train_seconds,
        "total_seconds": perf_counter() - started,
        "wikitext_nll": wiki,
        "greedy_exact": counts,
    }


class ArcGraftPipeline(nn.Module):
    def __init__(self, donor, projection, decoder):
        super().__init__()
        self.donor, self.projection, self.decoder = donor, projection, decoder

    def forward(self, cases):
        features = prefix_states(self.donor, cases, self.decoder.device)
        return self.decoder.prefix_embeds(
            [question(c) for c in cases], self.projection(features)
        )


def checkpoint_path(mode, float32):
    tag = "-float32" if float32 else ""
    ending = "-adapter" if mode in ("lora", "distill", "trace-distill") else ".pt"
    return OUT / f"arc-graft-{mode}{tag}{ending}"


@torch.no_grad()
def live_check(decoder, cases, states, cap, float32):
    checkpoint = load_mdlarc_checkpoint()
    donor = load_mdlarc(checkpoint, 6, decoder.device).requires_grad_(False)
    # Reuse the cache's first evaluation batch shape, then decode two probes.
    cases = cases[:6]
    x = torch.stack([states["graft"][case.id] for case in cases]).to(decoder.device)
    module = Projector(x.size(-1), decoder.hidden, decoder.shell).to(decoder.device)
    module.load_state_dict(
        torch.load(
            checkpoint_path("graft", float32),
            map_location=decoder.device,
            weights_only=True,
        )
    )
    pipeline = ArcGraftPipeline(donor, module, decoder).eval()
    expected = decoder.prefix_embeds([question(c) for c in cases], module(x))
    live = pipeline(cases)
    errors = [
        float((a.float() - b.float()).abs().max())
        for a, b in zip(live, expected, strict=True)
    ]
    # Different batch sizes can marginally change BF16 donor arithmetic.
    results = decoder.generate_greedy(live[:2], cap)
    rows = [
        {"id": c.id, "output": result, "max_prefix_difference": error}
        for c, result, error in zip(cases[:2], results, errors[:2], strict=True)
    ]
    save_ledger(OUT / "arc-graft-live.json", rows)
    print("live", rows, flush=True)


@torch.no_grad()
def extend_budget(decoder, cases, states, tools, source_path, cap, args):
    from peft import PeftModel

    original = json.loads(source_path.read_text())
    if cap <= original["cap"]:
        raise ValueError("Extended cap must exceed the recorded cap")
    case_by_id = {c.id: c for c in cases}
    extended = {"original_cap": original["cap"], "cap": cap, "arms": {}}
    extended_path = source_path.with_name(
        source_path.name.replace("recipient", "extended")
    )
    if args.resume and extended_path.exists():
        previous = json.loads(extended_path.read_text())
        if any(previous[k] != extended[k] for k in ("original_cap", "cap")):
            raise RuntimeError("Resume requires the same output budgets")
        extended["arms"] = previous["arms"]
    frozen_plans = []
    for mode, record in original["arms"].items():
        if mode in extended["arms"]:
            continue
        all_rows = {row["id"]: dict(row) for row in record["rows"]}
        subset = [
            case_by_id[key]
            for key, row in all_rows.items()
            if row.get("complete") is False
        ]
        extended["arms"][mode] = {
            "replayed": [c.id for c in subset],
            "rows": list(all_rows.values()),
        }
        if not subset:
            continue
        if mode == "tool" and not tools:
            raise RuntimeError("Tool cap replay requires the original donor ledger")
        module, adapter = None, None
        if mode in ("graft", "random-core", "aligned-graft", "lrt-scratch"):
            if mode == "lrt-scratch":
                module = LRTModule(decoder)
            else:
                width = next(iter(states["graft"].values())).shape[-1]
                module = Projector(width, decoder.hidden, decoder.shell)
            path = checkpoint_path(mode, args.float32)
            module.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)
            )
            module.to(decoder.device).eval()
        if mode in ("lora", "distill", "trace-distill"):
            adapter = PeftModel.from_pretrained(
                decoder.model, checkpoint_path(mode, args.float32)
            )
        prompts = [
            question(c, tools.get(c.id) if mode == "tool" else None) for c in subset
        ]
        support = features_for(mode, module, subset, prompts, decoder, states)
        plans = [
            (c, all_rows[c.id], prefix)
            for c, prefix in zip(
                subset, decoder.prefix_embeds(prompts, support), strict=True
            )
        ]
        if adapter is None:
            frozen_plans.extend(plans)
        else:
            replay(decoder, plans, cap)
            adapter.unload()
            decoder.model.requires_grad_(False).eval()
            print("extended", mode, len(subset), flush=True)
    replay(decoder, frozen_plans, cap)
    save_ledger(extended_path, extended)
    print("extended frozen decoder plans", len(frozen_plans), flush=True)


def replay(decoder, plans, cap):
    for index in range(0, len(plans), 12):
        group = plans[index : index + 12]
        outputs = generate_prefixes(decoder, [prefix for _, _, prefix in group], cap)
        for (case, row, _), output in zip(group, outputs, strict=True):
            row.update(output)
            row["exact"] = row["grid"] == gold(case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument(
        "--float32", action="store_true", help="Use float32 Qwen weights on MPS"
    )
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--cap", type=int, default=96)
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=ARMS,
        help="Defaults to all arms except answer distillation on bfloat16 MPS",
    )
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--trace-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--live-check", action="store_true")
    parser.add_argument("--extend-cap", type=int)
    parser.add_argument("--fit-cache", action="store_true")
    parser.add_argument("--greedy-per-panel", type=int, default=6)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    args.float32 = args.float32 or args.device == "cpu"
    if args.arms is None:
        args.arms = [mode for mode in ARMS if args.float32 or mode != "distill"]
    if min(args.steps, args.cap, args.greedy_per_panel) < 1:
        parser.error("Use positive counts")
    torch.set_num_threads(3)
    device = torch.device(args.device)
    fit, test = load()
    if args.pilot:
        fit, test = laptop_panel(fit, test)
    fit = random.Random(411723).sample(fit, len(fit))
    suffix = "-pilot" if args.pilot else ""
    traces_path = OUT / f"arc-graft-teacher-traces{suffix}.pt"
    if args.trace_only:
        prepare_teacher_traces(fit[: args.steps], device, traces_path)
        return
    cache = OUT / f"arc-graft-features{suffix}.pt"
    if not cache.exists() or args.cache_only:
        torch.save(cache_features(device, fit + test), cache)
    if args.cache_only:
        return
    states = torch.load(cache, map_location="cpu", weights_only=True)
    fitting = not (args.live_check or args.extend_cap)
    if fitting and "trace-distill" in args.arms:
        traces = (
            torch.load(traces_path, map_location="cpu", weights_only=True)
            if traces_path.exists()
            else {}
        )
        if any(c.id not in traces for c in fit[: args.steps]):
            prepare_teacher_traces(fit[: args.steps], device, traces_path)
        states["teacher-traces"] = torch.load(
            traces_path, map_location="cpu", weights_only=True
        )
    donor_path = OUT / "arc-graft-donor.json"
    predictions = (
        json.loads(donor_path.read_text())["panels"] if donor_path.exists() else {}
    )
    teacher = {
        key: row["top"][0]
        for key, row in predictions.get("teacher-fit", {}).get("rows", {}).items()
        if row["top"]
    }
    tools = {
        key: row["top"][0]
        for key, row in predictions.get("six-identity", {}).get("rows", {}).items()
        if row["top"]
    }
    if fitting and (
        ("distill" in args.arms and not teacher) or ("tool" in args.arms and not tools)
    ):
        raise RuntimeError(
            "The requested output baselines require a completed donor ledger"
        )
    decoder = decoder_for(device, args.float32)
    # Select generation cases by input size only. Keep teacher-forced rows for the entire test panel.
    greedy_ids = set()
    for panel in sorted({row.panel for row in test}):
        pool = [c for c in test if c.panel == panel]
        greedy_ids.update(c.id for c in pool[: args.greedy_per_panel])
    report = {
        "feature_seconds": states["seconds"],
        "greedy_ids": sorted(greedy_ids),
        "cap": args.cap,
        "steps": args.steps,
        "fit_cache": args.fit_cache,
        "arms": {},
    }
    precision_tag = "-float32" if args.float32 else ""
    result_path = OUT / f"arc-graft-recipient{suffix}{precision_tag}.json"
    if args.extend_cap:
        extend_budget(decoder, test, states, tools, result_path, args.extend_cap, args)
        return
    if args.live_check:
        live_check(decoder, test, states, args.cap, args.float32)
        return
    if args.resume and result_path.exists():
        previous = json.loads(result_path.read_text())
        if any(
            previous[k] != report[k]
            for k in ("cap", "steps", "fit_cache", "greedy_ids")
        ):
            raise RuntimeError("Resume requires the same recipient budgets and cases")
        report["arms"] = previous["arms"]
    for mode in args.arms:
        if mode in report["arms"]:
            continue
        result = run_arm(
            mode, decoder, fit, test, states, teacher, tools, args, greedy_ids
        )
        report["arms"][mode] = result
        save_ledger(result_path, report)
        print(
            mode, result["greedy_exact"], round(result["wikitext_nll"], 3), flush=True
        )


if __name__ == "__main__":
    main()

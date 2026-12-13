"""Frozen ARC donor inference using official model classes and grid interfaces."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
import os
import resource
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

from .assets import MANIFEST, ROOT, verify
from .provenance import rearc_cohort, smoke_cohort


def load_trm(device):
    sys.path.insert(0, str(ROOT / "upstream/trm"))
    from models.recursive_reasoning.trm import TinyRecursiveReasoningModel_ACTV1

    repo = MANIFEST["assets"]["arcprize/trm_arc_prize_verification"]
    record = repo["files"][0]
    checkpoint = ROOT / "assets" / record["local"]
    verify(checkpoint, record)
    raw = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    state = {key.removeprefix("_orig_mod.model."): value for key, value in raw.items()}
    # Upstream load_checkpoint uses the table mean when no matching puzzle IDs exist.
    state["inner.puzzle_emb.weights"] = state["inner.puzzle_emb.weights"].mean(dim=0, keepdim=True)
    model = TinyRecursiveReasoningModel_ACTV1(dict(
        batch_size=1, seq_len=900, vocab_size=12, num_puzzle_identifiers=1, puzzle_emb_ndim=512,
        H_cycles=3, L_cycles=4, H_layers=0, L_layers=2, hidden_size=512, expansion=4,
        num_heads=8, pos_encodings="rope", halt_max_steps=16, halt_exploration_prob=0,
        puzzle_emb_len=16, forward_dtype="bfloat16",
    ))
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def load_mdlarc_checkpoint():
    repo = MANIFEST["assets"]["mvakde/mdlARC"]
    record = next(f for f in repo["files"] if f["name"].endswith(".pt"))
    path = ROOT / "assets" / record["local"]
    verify(path, record)
    # The release stores NumPy RNG arrays alongside tensor weights.
    with torch.serialization.safe_globals([
        np._core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType,
    ]):
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def load_mdlarc(checkpoint, loops, device):
    sys.path.insert(0, str(ROOT / "upstream/mdlarc/src"))
    from build import build_checkpoint_config, _configure_eval_loop_iterations
    from tinytransformer import TinyTransformer

    config = build_checkpoint_config(checkpoint)
    if loops == 1:
        # One pass has no restart, so the scale is structurally unused.
        config = replace(config, loop_iterations=1, loop_exit_iterations=None, loop_exit_weight=0)
        state = {key: v for key, v in checkpoint["model_state"].items() if key != "loop_input_scale"}
    else:
        config = _configure_eval_loop_iterations(config, loops)
        state = checkpoint["model_state"]
    model = TinyTransformer(config)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device=device, dtype=torch.bfloat16)


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def run_trm(model, tasks, depths, device):
    from dataset.build_arc_dataset import arc_grid_to_np, np_grid_to_seq_translational_augment
    from evaluators.arc import _crop

    rows = []
    for key, task in tasks.items():
        for index, pair in enumerate(task["test"]):
            grid = arc_grid_to_np(pair["input"])
            tokens, _ = np_grid_to_seq_translational_augment(grid, grid, False)
            batch = {"inputs": torch.tensor(tokens, device=device)[None, :],
                     "puzzle_identifiers": torch.zeros(1, dtype=torch.int32, device=device)}
            carry = model.initial_carry(batch)
            carry.inner_carry.z_H = carry.inner_carry.z_H.to(device)
            carry.inner_carry.z_L = carry.inner_carry.z_L.to(device)
            carry.halted = carry.halted.to(device)
            carry.steps = carry.steps.to(device)
            started = perf_counter()
            for depth in range(1, max(depths) + 1):
                carry, result = model(carry, batch)
                if depth in depths:
                    sync(device)
                    prediction = _crop(result["logits"][0].argmax(dim=-1).cpu().numpy()).tolist()
                    rows.append(dict(task=key, pair=index, depth=depth, prediction=prediction,
                                     exact=prediction == pair["output"], seconds=perf_counter() - started))
    return rows


@torch.inference_mode()
def mdlarc_dataset(model, tasks):
    from common import ARCExampleDataset

    challenge_path = ROOT / f"mdlarc-challenges-{os.getpid()}.json"
    challenges = {key: {"train": task["train"],
                  "test": [{"input": p["input"]} for p in task["test"]]}
                  for key, task in tasks.items()}
    challenge_path.write_text(json.dumps(challenges))
    try:
        dataset = ARCExampleDataset(challenge_path, splits=("test",), include_outputs=False,
                                    attention_pattern=model.config.attention_pattern)
    finally:
        challenge_path.unlink()
    return dataset


@torch.inference_mode()
def mdlarc_prefix_evaluator(model, tasks, device):
    """Score probability distributions for the first output on unpadded native prompts."""
    from evaluate import _build_inference_attempts, _prefill_prompts

    dataset = mdlarc_dataset(model, tasks)
    attempts = _build_inference_attempts(dataset, "test", None, None, 1, False)

    def evaluate():
        rows = []
        for item in attempts:
            key = item.task_id.split("/")[-1]
            prefill = _prefill_prompts(model, [item.prompt], [item.task_embedding_ids], device,
                                       max_new_tokens=1, cached_positions=[item.positions],
                                       dihedral_ids=[item.dihedral_index], full_cache=False)
            logits = prefill.outputs["logits"][0, -1].float().cpu()
            first_color = tasks[key]["test"][item.pair_index]["output"][0][0]
            rows.append(dict(task=key, pair=item.pair_index, prediction=int(logits.argmax()),
                             exact=int(logits.argmax()) == first_color,
                             log_probabilities=logits.log_softmax(dim=-1).tolist()))
        return rows

    return evaluate


@torch.inference_mode()
def run_mdlarc(model, tasks, device, max_tokens, hook_path=None):
    from common import END_PAIR_TOKEN_ID, tokens_to_grid
    from evaluate import _build_inference_attempts, batched_greedy_generate

    dataset = mdlarc_dataset(model, tasks)
    rows, traces = [], []
    for item in _build_inference_attempts(dataset, "test", None, None, 1, False):
        trace = []
        with ExitStack() as stack:
            if hook_path is not None:
                for i in range(model.config.loop_start_layer, model.config.loop_end_layer):
                    block = model.blocks[i]

                    def capture(*args, forward=block.forward_with_cache, index=i, **kwargs):
                        output = forward(*args, **kwargs)
                        hidden = output[0]
                        if hidden.shape[-2] > 1:
                            trace.append((index, hidden[0, -1, :].detach()))
                        return output

                    # Cached decoding calls this method directly, bypassing module forward hooks.
                    stack.enter_context(patch.object(block, "forward_with_cache", capture))
            started = perf_counter()
            (sequence,) = batched_greedy_generate(
                model, [item.prompt], [item.task_embedding_ids], device,
                max_new_tokens=max_tokens, cached_positions=[item.positions],
                dihedral_ids=[item.dihedral_index], pair_identity_ids=[item.pair_identity_ids],
                cuda_graphs=False,
            )
            sync(device)
            elapsed = perf_counter() - started
        key, index = item.task_id.split("/")[-1], item.pair_index
        emitted = sequence[len(item.prompt):]
        complete = END_PAIR_TOKEN_ID in emitted
        prediction = tokens_to_grid(emitted[:-1] if complete else emitted)
        row = dict(task=key, pair=index, depth=model.config.loop_iterations, prediction=prediction,
                   exact=complete and prediction == tasks[key]["test"][index]["output"],
                   complete=complete, generated_tokens=len(emitted), seconds=elapsed)
        rows.append(row)
        if hook_path is not None:
            if len(trace) != (model.config.loop_end_layer - model.config.loop_start_layer) * model.config.loop_iterations:
                raise RuntimeError("Expected one cached prefill trace per recurrent block application")
            vectors = torch.stack([state for _, state in trace])
            logits = model.lm_head(model.norm(vectors)).float()
            traces.append(dict(task=key, pair=index, blocks=[i for i, _ in trace],
                               states=vectors.float().cpu(), readout=logits.cpu()))
        print(f"{key}:{index} depth {row['depth']} | {len(emitted)} tokens | "
              f"exact {row['exact']} | {elapsed:.2f}s", flush=True)
    if hook_path is not None:
        torch.save(traces, hook_path)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("donor", choices=["trm", "mdlarc"])
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--cohort", choices=["public", "rearc"], default="public")
    parser.add_argument("--depths", type=int, nargs="+")
    parser.add_argument("--max-tokens", type=int, default=96)
    args = parser.parse_args()
    if args.count < 1 or args.max_tokens < 1 or any(d < 1 for d in (args.depths or [])):
        parser.error("count, depth and max-tokens must be positive")
    if args.donor == "trm" and any(d > 16 for d in (args.depths or [])):
        parser.error("TRM uses at most 16 outer steps per query")
    torch.set_num_threads(3)
    device = torch.device(args.device)
    tasks, provenance = (rearc_cohort(args.count) if args.cohort == "rearc"
                         else (smoke_cohort(args.count), {}))
    depths = args.depths or ([1, 4] if args.donor == "trm" else [1, 2, 3, 6, 12])
    started = perf_counter()
    rows = []
    cohort_suffix = "-rearc" if args.cohort == "rearc" else ""
    loading = 0
    device_memory = []
    cap_suffix = f"-cap{args.max_tokens}" if args.donor == "mdlarc" and args.max_tokens != 96 else ""
    path = ROOT / f"{args.donor}-{args.device}{cohort_suffix}-count{args.count}{cap_suffix}.json"

    def record():
        report = dict(device=args.device, tasks=list(tasks), load_seconds=loading,
                      wall_seconds=perf_counter() - started,
                      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      provenance=provenance, rows=rows)
        if args.donor == "mdlarc":
            report["max_output_tokens"] = args.max_tokens
        if device_memory:
            report["mps_driver_bytes_post_inference"] = max(device_memory)
        path.write_text(json.dumps(report, indent=2) + "\n")

    if args.donor == "trm":
        model = load_trm(device)
        sync(device)
        loading = perf_counter() - started
        rows = run_trm(model, tasks, depths, device)
        if device.type == "mps":
            device_memory.append(torch.mps.driver_allocated_memory())
    else:
        checkpoint = load_mdlarc_checkpoint()
        loading = perf_counter() - started
        for depth in depths:
            init = perf_counter()
            model = load_mdlarc(checkpoint, depth, device)
            sync(device)
            loading += perf_counter() - init
            trace_name = f"mdlarc-states-{args.device}{cohort_suffix}-count{args.count}{cap_suffix}-depth{depth}.pt"
            rows += run_mdlarc(model, tasks, device, args.max_tokens, ROOT / trace_name)
            if device.type == "mps":
                device_memory.append(torch.mps.driver_allocated_memory())
            record()
            del model
    record()
    for depth in depths:
        subset = [r for r in rows if r["depth"] == depth]
        print(f"{args.donor} {args.device} depth {depth}: {sum(r['exact'] for r in subset)}/{len(subset)}")


if __name__ == "__main__":
    main()

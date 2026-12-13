"""Batch frozen mdlARC scoring and cache transfer targets from the released donor."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from time import perf_counter, process_time

import torch
from torch.nn.utils.rnn import pad_sequence

from .assets import ROOT
from .donors import load_mdlarc, load_mdlarc_checkpoint, run_mdlarc, sync
from .provenance import smoke_cohort
from .transfer_data import OUT, digest, write_json

TARGET_PROTOCOL = "native_context_v1"

def pack(tasks, device):
    from common import compute_positions_3d, encode_context

    sequences, separators = [], []
    for task in tasks:
        (query,) = task["test"]
        tokens, separator = encode_context(task["train"], query)
        separators.append(separator)
        sequences.append(tokens)
    padded = pad_sequence(sequences, batch_first=True)
    if device.type == "mps":
        # Reuse compiled Metal shapes across variable-length ARC prompts.
        padded = torch.nn.functional.pad(padded, (0, -padded.size(1) % 64))
    lengths = torch.tensor([len(tokens) for tokens in sequences])
    mask = torch.arange(padded.shape[1])[None] < lengths[:, None]
    sep = torch.tensor(separators, dtype=torch.int32)
    positions = compute_positions_3d(padded, mask)
    args = dict(input_ids=padded.to(device), example_ids=torch.zeros(len(tasks), device=device, dtype=torch.int32),
                attention_mask=mask.to(device), sep_indices=sep.to(device), positions_3d=positions.to(device),
                compute_mtp_loss=False, compute_next_latent_loss=False)
    return args, separators, lengths.tolist()


class LoopReadout:
    """Read or replace query-boundary state after the last physical block in a loop."""

    def __init__(self, model, separators, patch_at=None, value=None):
        self.block = model.blocks[model.config.loop_end_layer - 1]
        self.separators = separators
        self.patch_at = patch_at
        self.value = value
        self.states = []

    def __enter__(self):
        self.handle = self.block.register_forward_hook(self.intervene)
        return self

    def __exit__(self, *_exc):
        self.handle.remove()

    def intervene(self, _module, _args, hidden):
        batch = torch.arange(len(self.separators), device=hidden.device)
        positions = torch.tensor(self.separators, device=hidden.device)
        self.states.append(hidden[batch, positions].detach())
        if len(self.states) == self.patch_at:
            hidden = hidden.clone()
            hidden[batch, positions] = self.value.to(hidden)
            return hidden
        return None


@torch.inference_mode()
def score_batch(model, tasks, device, trace=False, patch_at=None, value=None):
    args, separators, lengths = pack(tasks, device)
    reader = LoopReadout(model, separators, patch_at, value) if trace or patch_at else nullcontext()
    with reader:
        result = model(**args)
    logits = result["logits"].float().cpu()
    ids = args["input_ids"].cpu()
    rows = []
    for i, (boundary, end) in enumerate(zip(separators, lengths, strict=True)):
        target = ids[i, boundary + 1:end]
        scores = logits[i, boundary:end - 1]
        predicted = scores.argmax(-1)
        loss = torch.nn.functional.cross_entropy(scores, target).item()
        row = dict(exact=bool(predicted.eq(target).all()), nll=loss,
                   token_accuracy=predicted.eq(target).float().mean().item(),
                   target_tokens=len(target), sequence_tokens=end,
                   first_color_logits=scores[0, :10].tolist(), output_logits=scores, target=target)
        if trace or patch_at:
            row["states"] = torch.stack([x[i].float().cpu() for x in reader.states])
        rows.append(row)
    return rows


def random_donor(checkpoint, device):
    from build import build_checkpoint_config
    from tinytransformer import TinyTransformer

    torch.manual_seed(41803)
    return TinyTransformer(build_checkpoint_config(checkpoint)).eval().to(device=device, dtype=torch.bfloat16)


def iter_scores(model, tasks, batch, device, trace=False, max_tokens=2400):
    keys = sorted(tasks, key=lambda k: sum(len(g) * len(g[0]) for p in
                  tasks[k]["train"] + tasks[k]["test"] for g in p.values()))
    cursor = 0
    while cursor < len(keys):
        group = []
        while cursor < len(keys) and len(group) < batch:
            key = keys[cursor]
            estimated = sum(len(g) * (len(g[0]) + 1) for p in
                            tasks[key]["train"] + tasks[key]["test"] for g in p.values())
            if group and (len(group) + 1) * estimated > max_tokens:
                break
            group.append(key)
            cursor += 1
        started = perf_counter()
        rows = score_batch(model, [tasks[k] for k in group], device, trace)
        sync(device)
        elapsed = perf_counter() - started
        for key, row in zip(group, rows, strict=True):
            yield key, dict(family=tasks[key]["family"], seconds=elapsed / len(group), **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["targets", "benchmark", "validate"])
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 3, 6])
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--source", default="arc-mini.json")
    args = parser.parse_args()
    torch.set_num_threads(3)
    started = perf_counter()
    cpu_started = process_time()
    device = torch.device(args.device)
    checkpoint = load_mdlarc_checkpoint()
    if args.mode == "validate":
        model = load_mdlarc(checkpoint, 6, device)
        cohort = smoke_cohort(2)
        queries = [dict(train=task["train"], test=[pair])
                   for task in cohort.values() for pair in task["test"]]
        batched = [row["exact"] for row in score_batch(model, queries, device)]
        generated = sorted(run_mdlarc(model, cohort, device, 96), key=lambda row: (row["task"], row["pair"]))
        if batched != [row["exact"] for row in generated]:
            raise ValueError("Teacher-forced correctness disagrees with native generation on the fixture")
        print("Native generation cross-check", batched, flush=True)
        return
    data_name = "adaptation.json" if args.mode == "targets" else args.source
    all_tasks = json.loads((OUT / data_name).read_text())
    tasks = dict(list(all_tasks.items())[:args.limit])
    if args.mode == "targets":
        targets = {}
        for label in ("trained", "random"):
            model = load_mdlarc(checkpoint, 6, device) if label == "trained" else random_donor(checkpoint, device)
            targets[label] = dict(iter_scores(model, tasks, args.batch, device, True))
            print(label, "teacher targets", len(targets[label]), f"in {perf_counter()-started:.1f}s", flush=True)
            del model
        path = OUT / "donor-targets.pt"
        torch.save(dict(tasks_sha256=digest(tasks), protocol=TARGET_PROTOCOL, targets=targets,
                        seconds=perf_counter()-started, core_seconds=process_time()-cpu_started), path)
    else:
        for depth in args.depths:
            model = load_mdlarc(checkpoint, depth, device)
            rows = []
            for key, scored in iter_scores(model, tasks, args.batch, device):
                scored.pop("output_logits")
                scored.pop("target")
                rows.append(dict(task=key, cell=tasks[key].get("cell", "source_screened"), **scored))
            print(depth, "exact", sum(r["exact"] for r in rows), len(rows), f"in {perf_counter()-started:.1f}s", flush=True)
            write_json(f"donor-{Path(data_name).stem}-depth{depth}.json", dict(
                depth=depth, tasks_sha256=digest(tasks), mode="teacher_forced_all_tokens", rows=rows,
                cumulative_seconds=perf_counter()-started, cumulative_core_seconds=process_time()-cpu_started))
            del model


if __name__ == "__main__":
    main()

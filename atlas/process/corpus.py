"""Export comparable CLRS trajectories and neural binding observations as JSONL."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

CLRS_METHODS = ("binary_search", "insertion_sort", "bubble_sort", "bfs", "dfs",
                "bellman_ford", "lcs_length")


def input_id(inputs):
    encoded = json.dumps(inputs, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode()).hexdigest()


def observation(source, method, split, inputs, outputs, trace, **evidence):
    return {
        "schema_version": 1, "source": source, "method": method, "split": split,
        "input_id": input_id(inputs), "inputs": inputs, "outputs": outputs, "trace": trace,
        "interventions": [], "implementations": [], **evidence,
    }


def signals(points, selection):
    return {point.name: {"location": point.location, "type": point.type_,
                         "data": point.data[selection].tolist()} for point in points}


def selection_trace(keys):
    array = list(keys)
    trace = []
    for i in range(len(array) - 1):
        smallest = i
        for j in range(i, len(array)):
            if array[j] < array[smallest]:
                smallest = j
            trace.append({"array": array.copy(), "position": i, "scan": j, "minimum": smallest})
        array[i], array[smallest] = array[smallest], array[i]
    return array, trace


def array_view(keys, predecessors):
    """Turn a CLRS predecessor chain into the ordered values it represents."""
    links = [int(index) for index in predecessors]
    heads = [index for index, previous in enumerate(links) if index == previous]
    successors = {previous: index for index, previous in enumerate(links) if index != previous}
    if len(heads) != 1 or len(successors) != len(keys) - 1:
        raise ValueError("Expected a single CLRS predecessor chain")
    order = heads
    for _ in range(len(keys) - 1):
        if order[-1] not in successors:
            raise ValueError("CLRS predecessor chain ended before visiting every cell")
        order.append(successors[order[-1]])
    if len(set(order)) != len(keys):
        raise ValueError("CLRS predecessor chain contains a cycle")
    return [keys[index] for index in order]


def clrs_records(args):
    import clrs

    plans = (("train", args.size, args.seed), ("test", args.test_size, args.seed + 1))
    for split, length, seed in plans:
        paired_keys = {}
        for method in CLRS_METHODS:
            sampler, _ = clrs.build_sampler(method, seed=seed, num_samples=args.cases, length=length)
            sampled = sampler.next()
            for i, steps in enumerate(sampled.features.lengths):
                inputs = signals(sampled.features.inputs, i)
                outputs = signals(sampled.outputs, i)
                trace = signals(sampled.features.hints, (slice(0, int(steps)), i))
                record = observation(f"dm-clrs@{clrs.__version__}", method, split, inputs,
                                     outputs, trace, trace_length=int(steps))
                if method in ("insertion_sort", "bubble_sort"):
                    keys = inputs["key"]["data"]
                    result = array_view(keys, outputs["pred"]["data"])
                    if result != sorted(keys):
                        raise ValueError(f"{method} predecessor chain disagrees with the sorted keys")
                    record["task_group"] = "sorting"
                    record["canonical_output"] = result
                    record["array_trace"] = [array_view(keys, step) for step in trace["pred_h"]["data"]]
                    if method == "insertion_sort":
                        paired_keys[i] = record["input_id"]
                    elif record["input_id"] != paired_keys[i]:
                        raise ValueError("CLRS sorting samplers did not produce paired inputs")
                yield record

                if method == "insertion_sort":
                    result, local_trace = selection_trace(keys)
                    yield observation("tiny-prisms", "selection_sort", split, inputs,
                                      {"sorted_values": result}, local_trace,
                                      task_group="sorting", canonical_output=result,
                                      array_trace=[step["array"] for step in local_trace],
                                      trace_length=len(local_trace))


def binding_records(args):
    from os.path import relpath

    import numpy as np
    import torch

    from atlas.mechanisms import (
        counterfactuals, input_controls, mlp_interventions, transformer_interventions,
    )
    from atlas.stage2.common import ARCHITECTURES, atlas_config, specialist, state

    torch.set_num_threads(1)
    config, _ = atlas_config(args.binding_run)
    seed = config["seeds"][0]
    models = {}
    for arch in ARCHITECTURES:
        path = (args.binding_run / "checkpoints" / arch / f"seed-{seed}"
                / f"step-{config['steps']:06d}.safetensors")
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        metadata = {
            "architecture": arch, "seed": seed, "width": config["width"],
            "checkpoint": relpath(path.resolve(), args.out.parent.resolve()), "sha256": digest,
        }
        models[arch] = (specialist(args.binding_run, config, arch, seed), metadata)
    for split, length in (("train", max(config["train_lengths"])),
                          ("test", max(config["ood_lengths"]))):
        cases = counterfactuals(np.random.default_rng([args.seed, length]), args.cases, length)
        with torch.no_grad():
            evidence = []
            for arch, (model, metadata) in models.items():
                controls = list(input_controls(model, cases))
                logits = controls[0].logits
                if arch == "set_mlp":
                    edits = mlp_interventions(model, cases)
                else:
                    edits = transformer_interventions(model, cases, logits)
                evidence.append((metadata, state(model, cases.original), logits, list(edits)))
        changed = (
            ("change_query", cases.changed_query, cases.alternate_target),
            ("change_queried_value", cases.changed_binding, cases.replacement_target),
            ("change_distractor_value", cases.changed_distractors, cases.target),
        )
        targets = {"original": cases.target, "alternate": cases.alternate_target,
                   "replacement": cases.replacement_target}
        for i, sequence in enumerate(cases.original.tolist()):
            interventions = [
                {"name": name, "inputs": inputs[i].tolist(), "expected": int(target[i]),
                 "trace": {"matched_index": int(match[i]), "value": int(target[i])}}
                for (name, inputs, target), match in zip(
                    changed, (cases.alternate, cases.match, cases.match), strict=True
                )
            ]
            implementations = [
                {**meta, "readout_activation": activation[i].tolist(), "logits": logits[i].tolist(),
                 "interventions": [{"name": edit.condition, "target": edit.target,
                                    "expected": int(targets[edit.target][i]),
                                    "logits": edit.logits[i].tolist()} for edit in edits]}
                for meta, activation, logits, edits in evidence
            ]
            yield observation("tiny-prisms", "associative_recall", split, {"tokens": sequence},
                              {"value": int(cases.target[i])}, {"matched_index": int(cases.match[i])},
                              interventions=interventions, implementations=implementations,
                              split_basis="sequence_length")


def export(records, path):
    counts = Counter()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        pending = Path(folder) / path.name
        with pending.open("w") as stream:
            for record in records:
                counts[record["method"], record["split"]] += 1
                stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
        pending.replace(path)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("clrs", "binding"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--size", type=int, default=8)
    parser.add_argument("--test-size", type=int, default=16)
    parser.add_argument("--binding-run", type=Path, default=Path("runs/binding"))
    args = parser.parse_args()
    if args.cases < 1 or not 0 <= args.seed < 2**32 - 1 or not 3 <= args.size < args.test_size:
        parser.error("use a positive case count, a valid RNG seed, and 3 <= size < test-size")
    records = clrs_records(args) if args.source == "clrs" else binding_records(args)
    counts = export(records, args.out)
    print(f"Wrote {sum(counts.values())} records to {args.out}")
    for (method, split), count in sorted(counts.items()):
        print(f"  {method} {split} {count}")


if __name__ == "__main__":
    main()

"""Export native state trajectories for a direct Cold Attention recipient ceiling."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .clrs_capture import EDIT_AT, SOURCE, TASKS, ZOO, edit_pair_row, features, save, upstream

TRAIN_LOOPS = 8
TRAIN_SEED = 94657
EDIT_SEED = 12731


def runner(model, cfg, output, training):
    import jax
    import jax.numpy as jnp

    @jax.jit
    def trace(params, inputs, rows):
        initial, state = model.start(params, cfg, inputs)

        def step(current, _):
            after = model.step(params, cfg, inputs, initial, current)
            return after, after

        def read(current):
            return model.decide(model.read_all(params, cfg, inputs, initial, current,
                                                [(output, "node")])[output], "node")

        middle, prefix = jax.lax.scan(step, state, None, length=EDIT_AT)
        edited = edit_pair_row(middle, rows)
        if not training:
            return initial, edited, read(edited)
        _, suffix = jax.lax.scan(step, middle, None, length=TRAIN_LOOPS - EDIT_AT)
        _, after = jax.lax.scan(step, edited, None, length=TRAIN_LOOPS - EDIT_AT)
        natural = jnp.concatenate((prefix, suffix))
        continuation = jnp.concatenate((edited[None], after))
        return initial, natural, continuation, jax.vmap(read)(natural), jax.vmap(read)(continuation)

    return trace


def capture(api, params, cfg, output, dataset, training, batch):
    import jax.numpy as jnp

    data, _, _, model, _ = api
    record = runner(model, cfg, output, training)
    fields = ("initial", "native", "edited", "trace", "resume") if training else (
        "initial", "edited", "resume"
    )
    buffers = {name: [] for name in fields}
    rng = np.random.default_rng(EDIT_SEED)
    for first in range(0, len(dataset["n"]), batch):
        ix = np.arange(first, min(first + batch, len(dataset["n"])))
        x = {key: jnp.asarray(value) for key, value in data.model_inputs(cfg, dataset, ix).items()}
        rows = rng.integers(x["m"].shape[1], size=len(ix))
        outputs = record(params, x, jnp.asarray(rows))
        for name, value in zip(fields, outputs, strict=True):
            if name == "initial" or (not training and name == "edited"):
                output_value = np.asarray(value, dtype=np.float16)
            elif not training:
                output_value = np.asarray(value, dtype=np.int16)
            else:
                dtype = np.float16 if name in ("native", "edited") else np.int16
                output_value = np.asarray(value, dtype=dtype).swapaxes(0, 1)
            buffers[name].append(output_value)
    nodes, pairs = features(dataset)
    return {"nodes": nodes, "pairs": pairs, "target": dataset[output],
            **{name: np.concatenate(value) for name, value in buffers.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--zoo", type=Path, default=ZOO)
    parser.add_argument("--reference", type=Path, default=Path("runs/process/clrs-capture"))
    parser.add_argument("--out", type=Path, default=Path("runs/process/clrs-memory-data"))
    parser.add_argument("--teachers", choices=TASKS, nargs="+", default=["bellman_ford", "bfs"])
    parser.add_argument("--train-count", type=int, default=160)
    parser.add_argument("--test-cases", type=int, default=32)
    parser.add_argument("--val-only", action="store_true")
    args = parser.parse_args()
    if args.train_count < 1 or not 1 <= args.test_cases <= 32:
        parser.error("use a positive training count and 1–32 test cases")
    api = upstream(args.source)
    _, _, generate, _, weights = api
    for task in args.teachers:
        params, cfg = weights.load(args.zoo / "census" / task / "seed2")
        output = cfg["outputs"][0]["name"]
        splits = {}
        if not args.val_only:
            splits["train"] = generate.pack(generate.sample(task, args.train_count, 16, TRAIN_SEED), 16)
        for split in ("val", "test"):
            if args.val_only and split != "val":
                continue
            subset = args.test_cases if split == "test" else 32
            splits[split] = {name: values[:subset] for name, values in generate.make(task, split)[0].items()}
        for split, dataset in splits.items():
            start = perf_counter()
            native = capture(api, params, cfg["model"], output, dataset, split != "test",
                             batch=2 if split == "test" else 8)
            path = args.out / f"{task}-{split}.npz"
            if split != "train":
                with np.load(args.reference / f"{task}-seed2-{split}.npz") as reference:
                    count = len(native["nodes"])
                    edit_read = native["resume"][:, 0] if split == "val" else native["resume"]
                    np.testing.assert_array_equal(edit_read, reference["edit"][:count])
                    np.testing.assert_array_equal(native["target"], reference["target"][:count])
                    for key in ("trace", "edit", "continuation"):
                        native[key] = reference[key][:count]
            save(path, native)
            print(json.dumps({"task": task, "split": split, "cases": len(native["nodes"]),
                              "nodes": native["nodes"].shape[1], "dtype": "float16",
                              "seconds": perf_counter() - start}), flush=True)


if __name__ == "__main__":
    main()

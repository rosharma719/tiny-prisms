"""Expose native CLRS activations on support cases, without symbolic labels."""

import argparse
from pathlib import Path
import json

import numpy as np

from .clrs_capture import EDIT_AT, SEEDS, SOURCE, TASKS, ZOO, edit_pair_row, save, upstream

NATURAL = 8
RESUMED = 4


def activation_runner(model, cfg, output):
    import jax
    import jax.numpy as jnp

    @jax.jit
    def run(params, x, offsets):
        initial, state = model.start(params, cfg, x)

        def step(current, unused):
            after = model.step(params, cfg, x, initial, current)
            return after, after

        middle, first = jax.lax.scan(step, state, None, length=EDIT_AT)
        _, last = jax.lax.scan(step, middle, None, length=NATURAL - EDIT_AT)
        changed = edit_pair_row(middle, offsets)
        _, after = jax.lax.scan(step, changed, None, length=RESUMED)
        native = jnp.concatenate((first, last), axis=0)
        resumed = jnp.concatenate((changed[None], after), axis=0)

        def read(stacked):
            def pointer(s):
                return model.decide(model.read_all(params, cfg, x, initial, s, [(output, "node")])[output],
                                    "node")
            return jax.vmap(pointer)(stacked)

        return native, resumed, read(native), read(resumed)

    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--zoo", type=Path, default=ZOO)
    parser.add_argument("--capture", type=Path, default=Path("runs/process/clrs-capture"))
    parser.add_argument("--out", type=Path, default=Path("runs/process/clrs-activations"))
    parser.add_argument("--train-count", type=int, default=32)
    parser.add_argument("--shots", type=int, default=12)
    args = parser.parse_args()
    if not 16 <= args.train_count <= 48 or not 1 <= args.shots < 32:
        parser.error("use 16–48 training trajectories and 1–31 evaluation support cases")
    import jax.numpy as jnp

    data, _, generate, model, weights = upstream(args.source)
    for task in TASKS:
        output = "pred" if task == "insertion_sort" else "pi"
        training = generate.pack(generate.sample(task, 48, 16, 74212), 16)
        validation = generate.make(task, "val")[0]
        for seed in SEEDS:
            split = "val" if seed == 2 else "train"
            dataset, count = (validation, args.shots) if seed == 2 else (training, args.train_count)
            params, cfg = weights.load(args.zoo / "census" / task / f"seed{seed}")
            capture = activation_runner(model, cfg["model"], output)
            rng = np.random.default_rng(12731)
            buffers = [[], [], [], []]
            for start in range(0, count, 4):
                indices = np.arange(start, min(start + 4, count))
                x = {name: jnp.asarray(value) for name, value in
                     data.model_inputs(cfg["model"], dataset, indices).items()}
                offsets = rng.integers(16, size=len(indices))
                output_arrays = capture(params, x, jnp.asarray(offsets))
                for buf, values in zip(buffers, output_arrays, strict=True):
                    buf.append(np.asarray(values).swapaxes(0, 1))
            natural, edited, pointer, continuation = (np.concatenate(b) for b in buffers)
            name = f"{task}-seed{seed}-{split}"
            with np.load(args.capture / f"{name}.npz") as reference:
                np.testing.assert_array_equal(pointer, reference["trace"][:count, :NATURAL])
                np.testing.assert_array_equal(continuation[:, 0], reference["edit"][:count])
                np.testing.assert_array_equal(continuation[:, 1:], reference["continuation"][:count, :RESUMED])
            path = args.out / f"{name}.npz"
            save(path, {"natural": natural, "edited": edited})
            print(json.dumps({"teacher": name, "probes": count, "natural": list(natural.shape),
                              "edited": list(edited.shape)}), flush=True)


if __name__ == "__main__":
    main()

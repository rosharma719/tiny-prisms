"""Capture released Cold Attention CLRS loop predictions and controlled state edits."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

REVISION = "ba996bb14430b330ed9d40fafc1f00f084b2d1ec"
ZOO_REVISION = "96c91192b7069b630257559a69b9b4660ab2a0d7"
ZOO = Path("runs/census/cold-attention")
SOURCE = Path("runs/iteration6/upstream/cold-attention")
TASKS = ("bfs", "bellman_ford", "insertion_sort")
SEEDS = (0, 1, 2)
LOOPS = 16
EDIT_AT = 4


def upstream(source):
    import sys

    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"],
                                       text=True).strip()
    if revision != REVISION:
        raise ValueError(f"expected Cold Attention source {REVISION}, got {revision}")
    sys.path.insert(0, str(source.resolve()))
    from witness_clrs import data, evaluate, generate, model, weights

    return data, evaluate, generate, model, weights


def features(dataset):
    n = int(dataset["n"][0])
    shape = (len(dataset["n"]), n)
    source = np.zeros(shape, dtype=np.float32)
    if 's' in dataset:
        source[np.arange(shape[0]), dataset["s"]] = 1.0
    inputs = np.stack((dataset.get("pos", dataset.get("x_pos")), source,
                       dataset.get("x_key", np.zeros(shape))), axis=-1).astype("float32")
    pair_shape = (*shape, n)
    pairs = np.stack([dataset.get(k, np.zeros(pair_shape)) for k in ("adj", "A")], axis=-1)
    return inputs, pairs.astype("float32")


def edit_pair_row(state, offsets):
    import jax.numpy as jnp

    size = state.shape[-1]
    rows = jnp.arange(size)[None, None, :, None]
    shift = ((jnp.arange(size)[None, None, :] + 1) % size)[:, :, None, :]
    return jnp.where(rows == offsets[:, None, None, None],
                     jnp.take_along_axis(state, shift, axis=-1), state)


def runners(model, cfg, output, loops):
    import jax
    import jax.numpy as jnp

    @jax.jit
    def capture(params, x, offsets):
        e, state = model.start(params, cfg, x)
        def read(state):
            return model.decide(model.read_all(params, cfg, x, e, state, [(output, "node")])[output],
                                "node")

        def step(state, unused):
            after = model.step(params, cfg, x, e, state)
            return after, read(after)

        interim, first = jax.lax.scan(step, state, None, length=EDIT_AT)
        _, last = jax.lax.scan(step, interim, None, length=loops - EDIT_AT)
        # Edit the donor's pair state, then keep all original inputs and resumes fixed.
        edited = edit_pair_row(interim, offsets)
        _, resumed = jax.lax.scan(step, edited, None, length=loops - EDIT_AT)
        return jnp.concatenate((first, last)), read(edited), resumed

    return capture


def capture_panel(api, params, cfg, output, dataset, batch, seed):
    from jax import numpy as jnp

    data, _, _, model, _ = api
    capture = runners(model, cfg, output, LOOPS)
    generator = np.random.default_rng(seed)
    buffers = [[], [], []]
    for begin in range(0, len(dataset["n"]), batch):
        indices = np.arange(begin, min(begin + batch, len(dataset["n"])))
        x = {key: jnp.asarray(value) for key, value in data.model_inputs(cfg, dataset, indices).items()}
        offsets = generator.integers(x["m"].shape[1], size=len(indices))
        native, starts, resumed = capture(params, x, jnp.asarray(offsets))
        for group, values in zip(buffers, (native, starts, resumed), strict=True):
            # Scan order is [loops, batch, nodes]. Keep [batch, loops, nodes] on disk.
            group.append(np.asarray(values.swapaxes(0, 1) if values.ndim == 3 else values,
                                    dtype=np.int16))
    nodes, pairs = features(dataset)
    return dict(nodes=nodes, pairs=pairs, target=dataset[output],
                trace=np.concatenate(buffers[0]), edit=np.concatenate(buffers[1]),
                continuation=np.concatenate(buffers[2]))


def save(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        np.savez_compressed(pending, **arrays)
        pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--zoo", type=Path, default=ZOO)
    parser.add_argument("--out", type=Path, default=Path("runs/process/clrs-capture"))
    parser.add_argument("--train-count", type=int, default=48)
    parser.add_argument("--eval-seed", type=int, nargs="+", default=[2])
    parser.add_argument("--large-batch", type=int, default=2)
    parser.add_argument("--replacement-weights", "--theta-weights", dest="theta_weights", type=Path,
                        help="use alternate native weights on the registered evaluation panels")
    args = parser.parse_args()
    api = upstream(args.source)
    _, _, generate, _, weights = api
    for task in TASKS:
        native = args.zoo / "census" / task
        output = "pred" if task == "insertion_sort" else "pi"
        panels = {name: generate.make(task, name)[0] for name in ("val", "test")}
        if args.theta_weights is None:
            panels["train"] = generate.pack(generate.sample(task, args.train_count, 16, 74212), 16)
        filenames = list(SEEDS) if args.theta_weights is None else args.eval_seed
        for index in filenames:
            folder = native / f"seed{index}"
            params, cfg = weights.load(folder)
            with np.load(folder / "reference_predictions.npz") as reference:
                for name, dataset in panels.items():
                    if args.theta_weights is not None:
                        from safetensors.numpy import load_file

                        decoded = load_file(args.theta_weights / f"{task}-seed{index}.safetensors")
                        params = weights.unflatten(decoded)
                    elif index not in args.eval_seed and name != "train":
                        continue
                    if name == "train" and index in args.eval_seed:
                        continue
                    start = perf_counter()
                    inputs = capture_panel(api, params, cfg["model"], output, dataset,
                                           args.large_batch if name == "test" else 8, 12731)
                    if name in ("val", "test"):
                        original = reference[f"{name}/read/{output}"]
                        inputs["reference"] = original
                    path = args.out / f"{task}-seed{index}-{name}.npz"
                    save(path, inputs)
                    read = inputs["trace"][:, int(cfg["read"]["loops"]) - 1]
                    row = {"teacher": cfg["name"], "split": name, "upstream_revision": REVISION,
                           "seconds": perf_counter() - start,
                           "gold": float((read == inputs["target"]).mean())}
                    if "reference" in inputs:
                        row["released_agreement"] = float((read == inputs["reference"]).mean())
                    path.with_suffix(".json").write_text(json.dumps(row, indent=2) + "\n")
                    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()

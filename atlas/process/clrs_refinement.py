"""Functionally tune native Theta-decoded CLRS weights on the shared behavior probes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .clrs_capture import EDIT_AT, SOURCE, TASKS, ZOO, edit_pair_row, upstream


def updater(model, cfg, output, rate):
    import jax
    import jax.numpy as jnp
    import optax

    optimizer = optax.adam(rate)

    def objective(params, x, offsets, target, edited):
        e, state = model.start(params, cfg, x)

        def advance(current, unused):
            updated = model.step(params, cfg, x, e, current)
            logits = model.read_all(params, cfg, x, e, updated, [(output, "node")])[output]
            return updated, logits

        middle, prefix = jax.lax.scan(advance, state, None, length=EDIT_AT)
        _, suffix = jax.lax.scan(advance, middle, None, length=8 - EDIT_AT)
        _, changed = jax.lax.scan(advance, edit_pair_row(middle, offsets), None, length=8 - EDIT_AT)
        natural = optax.softmax_cross_entropy_with_integer_labels(
            jnp.concatenate((prefix, suffix)), target
        ).mean()
        intervention = optax.softmax_cross_entropy_with_integer_labels(changed, edited).mean()
        return natural + intervention

    @jax.jit
    def update(params, state, inputs):
        value, gradient = jax.value_and_grad(objective)(params, *inputs)
        changes, state = optimizer.update(gradient, state, params)
        return optax.apply_updates(params, changes), state, value

    return optimizer.init, update, jax.jit(objective)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--zoo", type=Path, default=ZOO)
    parser.add_argument("--initial", type=Path, default=Path("runs/process/clrs-theta-weights"))
    parser.add_argument("--cache", type=Path, default=Path("runs/process/clrs-capture"))
    parser.add_argument("--out", type=Path, default=Path("runs/process/clrs-theta-refined"))
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--shots", type=int, default=12)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--rate", type=float, default=0.0003)
    parser.add_argument("--scratch-seed", type=int, help="initialize the native architecture without teacher weights")
    args = parser.parse_args()
    if min(args.steps, args.shots, args.batch) < 1 or args.shots > 12 or args.shots % args.batch:
        parser.error("use at most 12 support cases, divisible into nonempty batches")
    import jax
    import jax.numpy as jnp
    from safetensors.numpy import load_file, save_file

    data, _, generate, model, weights = upstream(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        stem = f"{task}-seed2"
        output = "pred" if task == "insertion_sort" else "pi"
        _, cfg = weights.load(args.zoo / "census" / task / "seed2")
        if args.scratch_seed is None:
            initial = load_file(args.initial / f"{stem}.safetensors")
            params = weights.unflatten(initial)
        else:
            params = model.init_params(jax.random.PRNGKey(args.scratch_seed), cfg["model"],
                                       [(output, "node")], cfg["features"])
            initial = weights.flatten(params)
        inputs = generate.make(task, "val")[0]
        offsets = np.random.default_rng(12731).integers(16, size=args.shots)
        batches = []
        with np.load(args.cache / f"{stem}-val.npz") as capture:
            for start in range(0, args.shots, args.batch):
                ix = np.arange(start, start + args.batch)
                x = {key: jnp.asarray(value) for key, value in data.model_inputs(cfg["model"], inputs, ix).items()}
                natural = jnp.asarray(capture["trace"][ix, :8].swapaxes(0, 1))
                edited = jnp.asarray(capture["continuation"][ix, :4].swapaxes(0, 1))
                batches.append((x, jnp.asarray(offsets[ix]), natural, edited))
        start = perf_counter()
        init, fit, objective = updater(model, cfg["model"], output, args.rate)
        state = init(params)
        first = float(np.mean([objective(params, *batch) for batch in batches]))
        best, best_loss = params, first
        for i in range(args.steps):
            params, state, _ = fit(params, state, batches[i % len(batches)])
            if (i + 1) % len(batches) == 0 or i + 1 == args.steps:
                value = float(np.mean([objective(params, *batch) for batch in batches]))
                if value < best_loss:
                    best, best_loss = params, value
        target = weights.flatten(best)
        relative = sum(np.square(target[key] - value).sum() for key, value in initial.items())
        total = sum(np.square(value).sum() for value in initial.values())
        save_file(target, args.out / f"{stem}.safetensors")
        row = {"task": task, "updates": args.steps, "shots": args.shots, "support_before": first,
               "support_after": best_loss, "weight_relative_change": float(np.sqrt(relative / total)),
               "scratch_seed": args.scratch_seed, "seconds": perf_counter() - start}
        (args.out / f"{stem}.json").write_text(json.dumps(row, indent=2) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()

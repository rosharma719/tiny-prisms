"""Measure causal binding interventions on saved atlas checkpoints."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from safetensors.torch import load_model
import torch

from .binding import MODELS, VOCABULARY
from .mechanisms import counterfactuals, input_controls, mlp_interventions, transformer_interventions


def measurements(intervention, cases, baseline_correct):
    targets = {"original": cases.target, "alternate": cases.alternate_target, "replacement": cases.replacement_target}
    expected, foil = targets[intervention.target], targets[intervention.foil]
    logits = intervention.logits
    prediction = logits.argmax(dim=1)
    correct = prediction.eq(expected)
    rows = torch.arange(len(expected))
    baseline_count = baseline_correct.sum().item()
    conditional_count = (correct & baseline_correct).sum().item()
    matched_attention = intervention.matched_attention
    return {
        "condition": intervention.condition,
        "expected_target": intervention.target,
        "foil_target": intervention.foil,
        "examples": len(expected),
        "correct": correct.sum().item(),
        "accuracy": correct.float().mean().item(),
        "foil_predictions": prediction.eq(foil).sum().item(),
        "baseline_correct": baseline_count,
        "correct_on_baseline_correct": conditional_count,
        "accuracy_on_baseline_correct": conditional_count / baseline_count if baseline_count else None,
        "mean_expected_minus_foil_logit": (logits[rows, expected] - logits[rows, foil]).mean().item(),
        "mean_original_attention_to_match": None if matched_attention is None else matched_attention.mean().item(),
    }


@torch.inference_mode()
def analyze(run, model_name, seed, step, width, probe_seed, batches):
    checkpoint = run / "checkpoints" / model_name / f"seed-{seed}" / f"step-{step:06d}.safetensors"
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    model = MODELS[model_name](width).eval()
    load_model(model, checkpoint)
    for length, cases in batches.items():
        controls = list(input_controls(model, cases))
        baseline = controls[0].logits
        baseline_correct = baseline.argmax(dim=1).eq(cases.target)
        if model_name == "set_mlp":
            interventions = mlp_interventions(model, cases)
        else:
            interventions = transformer_interventions(model, cases, baseline)
        for intervention in (*controls, *interventions):
            yield {"model": model_name, "seed": seed, "step": step, "length": length,
                   "probe_seed": probe_seed, "checkpoint_sha256": digest,
                   **measurements(intervention, cases, baseline_correct)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/binding"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--probe-seed", type=int, default=9191)
    parser.add_argument("--examples", type=int, default=1024, help="Cases per sequence length")
    parser.add_argument("--steps", type=int, nargs="+", help="Defaults to the first and final training checkpoints")
    args = parser.parse_args()
    if args.examples < 1 or args.probe_seed < 0:
        parser.error("Use a positive example count and a nonnegative probe seed")
    database_path = args.run / "atlas.sqlite3"
    if not database_path.is_file():
        parser.error(f"Missing atlas database at {database_path}. Run python -m atlas first.")
    with closing(sqlite3.connect(database_path.resolve().as_uri() + "?mode=ro", uri=True)) as database:
        settings = json.loads(database.execute("SELECT value FROM metadata WHERE key = 'settings'").fetchone()[0])
        checkpoint_rows = set(database.execute("SELECT DISTINCT model, seed, step FROM metrics"))
    config = settings["config"]
    if args.probe_seed in (*config["seeds"], config["evaluation_seed"]):
        parser.error("Use a probe seed independent of the training and atlas evaluation seeds")
    if max(config["ood_lengths"]) > VOCABULARY:
        parser.error("Probe inputs must leave at least one unused value for matched and distractor edits")
    models = [model for model in config["models"] if model in ("set_mlp", "transformer")]
    if not models:
        parser.error("This probe requires a Set MLP or transformer checkpoint")
    steps = sorted(set(args.steps or (min(config["checkpoint_every"], config["steps"]), config["steps"])))
    trials = [(model, seed, step) for model in models for seed in config["seeds"] for step in steps]
    missing = set(trials) - checkpoint_rows
    if missing:
        model, seed, step = sorted(missing)[0]
        parser.error(f"Missing recorded checkpoint for {model} seed {seed} at step {step}")

    torch.set_num_threads(1)
    batches = {
        length: counterfactuals(np.random.default_rng([args.probe_seed, length]), args.examples, length)
        for length in (max(config["train_lengths"]), max(config["ood_lengths"]))
    }
    rows = [row for model, seed, step in trials
            for row in analyze(args.run, model, seed, step, config["width"], args.probe_seed, batches)]
    output = args.output or args.run / "mechanisms.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        completed = Path(temporary) / "mechanisms.parquet"
        pq.write_table(pa.Table.from_pylist(rows), completed)
        completed.replace(output)
    print(f"Wrote {len(rows)} intervention summaries for {len(trials)} checkpoints to {output}")


if __name__ == "__main__":
    main()

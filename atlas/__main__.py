"""Run a reproducible, resumable architecture comparison on associative recall."""

import argparse
from contextlib import closing
from dataclasses import dataclass
import fcntl
import json
from pathlib import Path
import sqlite3
from time import perf_counter, process_time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from safetensors.torch import load_model, save_model
import torch
from torch.nn import functional as F
import yaml

from .binding import MODELS, VOCABULARY, binding_batch, binding_signatures, training_batch


@dataclass(frozen=True)
class Config:
    models: list[str]
    seeds: list[int]
    evaluation_seed: int
    width: int
    steps: int
    checkpoint_every: int
    batch_size: int
    eval_examples: int
    learning_rate: float
    train_lengths: list[int]
    ood_lengths: list[int]

    def __post_init__(self):
        if not self.models or len(set(self.models)) != len(self.models) or set(self.models) - MODELS.keys():
            raise ValueError(f"Select distinct architectures from {', '.join(MODELS)}")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or min(self.seeds) < 0:
            raise ValueError("Training seeds must be distinct nonnegative integers")
        if self.evaluation_seed < 0 or self.evaluation_seed in self.seeds:
            raise ValueError("Use a separate nonnegative evaluation seed")
        if self.width < 2 or self.width % 2:
            raise ValueError("Width must be a positive multiple of two")
        if min(self.steps, self.checkpoint_every, self.batch_size, self.eval_examples, self.learning_rate) <= 0:
            raise ValueError("Steps, checkpoint interval, batch sizes and learning rate must be positive")
        lengths = self.train_lengths + self.ood_lengths
        if (not self.train_lengths or not self.ood_lengths or len(set(lengths)) != len(lengths)
                or min(lengths) < 4 or max(lengths) > VOCABULARY + 1
                or min(self.ood_lengths) <= max(self.train_lengths)):
            raise ValueError("Use distinct in-distribution lengths and strictly longer OOD lengths within the vocabulary")


def setup_database(database, settings):
    database.row_factory = sqlite3.Row
    database.executescript("""
        CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS metrics (
            model TEXT, seed INTEGER, step INTEGER, split TEXT, length INTEGER,
            correct INTEGER, evaluation_examples INTEGER, accuracy REAL, loss REAL,
            parameters INTEGER, train_examples INTEGER, train_tokens INTEGER,
            train_wall_seconds REAL, train_cpu_seconds REAL,
            PRIMARY KEY (model, seed, step, split, length)
        );
    """)
    previous = database.execute("SELECT value FROM metadata WHERE key = 'settings'").fetchone()
    if previous is not None and previous["value"] != settings:
        raise ValueError("The run directory already contains an experiment with different settings")
    with database:
        database.execute("INSERT OR IGNORE INTO metadata VALUES ('settings', ?)", (settings,))


def evaluation_batches(config):
    for split, lengths in (("iid", config.train_lengths), ("length_ood", config.ood_lengths)):
        for length in lengths:
            rng = np.random.default_rng([config.evaluation_seed, length])
            yield split, length, *binding_batch(rng, config.eval_examples, length)


@torch.inference_mode()
def evaluate(model, batches, device, batch_size):
    model.eval()
    for split, length, inputs, targets in batches:
        correct, total_loss = 0, 0.0
        for inputs_chunk, targets_chunk in zip(inputs.split(batch_size), targets.split(batch_size)):
            targets_chunk = targets_chunk.to(device)
            logits = model(inputs_chunk.to(device))
            correct += (logits.argmax(dim=-1) == targets_chunk).sum().item()
            total_loss += F.cross_entropy(logits, targets_chunk, reduction="sum").item()
        yield split, length, correct, len(targets), correct / len(targets), total_loss / len(targets)


def save_checkpoint(folder, step, model, optimizer):
    weights, state = checkpoint_paths(folder, step)
    weights_temp, state_temp = weights.with_suffix(".tmp"), state.with_suffix(".tmp")
    save_model(model, weights_temp)
    torch.save(optimizer.state_dict(), state_temp)
    weights_temp.replace(weights)
    state_temp.replace(state)


def checkpoint_paths(folder, step):
    return folder / f"step-{step:06d}.safetensors", folder / f"step-{step:06d}.optimizer.pt"


def run_trial(database, output, config, name, seed, batches, held_out, device, stop):
    folder = output / "checkpoints" / name / f"seed-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = MODELS[name](config.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    latest = database.execute(
        "SELECT * FROM metrics WHERE model = ? AND seed = ? ORDER BY step DESC LIMIT 1", (name, seed)
    ).fetchone()
    start, tokens, wall, cpu = 0, 0, 0.0, 0.0
    if latest is not None:
        start, tokens, wall, cpu = (latest[key] for key in ("step", "train_tokens", "train_wall_seconds", "train_cpu_seconds"))
        if start >= stop:
            return
        weights, state = checkpoint_paths(folder, start)
        load_model(model, weights, device="cpu")
        optimizer.load_state_dict(torch.load(state, map_location="cpu", weights_only=True))

    model.train()
    for step in range(start + 1, stop + 1):
        wall_start, cpu_start = perf_counter(), process_time()
        rng = np.random.default_rng([seed, step])
        length = int(rng.choice(config.train_lengths))
        inputs, targets = training_batch(rng, config.batch_size, length, held_out[length])
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(inputs.to(device)), targets.to(device))
        loss.backward()
        optimizer.step()
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize(device)
        wall += perf_counter() - wall_start
        cpu += process_time() - cpu_start
        tokens += config.batch_size * length
        if step % config.checkpoint_every and step != stop:
            continue

        results = list(evaluate(model, batches, device, config.batch_size))
        save_checkpoint(folder, step, model, optimizer)
        with database:
            database.executemany("INSERT INTO metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", [
                (name, seed, step, *result, parameters, step * config.batch_size, tokens, wall, cpu)
                for result in results
            ])
        scores = " ".join(f"{length}:{accuracy:.3f}" for _, length, _, _, accuracy, _ in results)
        print(f"{name} seed={seed} step={step} parameters={parameters} wall={wall:.2f}s accuracy {scores}", flush=True)
        model.train()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/binding.yaml"))
    parser.add_argument("--output", type=Path, default=Path("runs/binding"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--until-step", type=int)
    args = parser.parse_args()
    with args.config.open() as file:
        raw_config = yaml.safe_load(file)
    config = Config(**raw_config)
    stop = config.steps if args.until_step is None else args.until_step
    if not 1 <= stop <= config.steps or (stop != config.steps and stop % config.checkpoint_every):
        parser.error("--until-step must be a scheduled checkpoint or the final step")

    device = torch.device(args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable on this PyTorch installation")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable on this PyTorch installation")
    torch.set_num_threads(1)
    settings = json.dumps({"config": raw_config, "device": args.device, "numpy": np.__version__,
                           "torch": torch.__version__, "task": "binding-v2"}, sort_keys=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".atlas.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another atlas process is using this output directory")
        with closing(sqlite3.connect(args.output / "atlas.sqlite3")) as database:
            setup_database(database, settings)
            batches = list(evaluation_batches(config))
            held_out = {length: binding_signatures(inputs) for split, length, inputs, _ in batches if split == "iid"}
            for name in config.models:
                for seed in config.seeds:
                    run_trial(database, args.output, config, name, seed, batches, held_out, device, stop)
            rows = database.execute("SELECT * FROM metrics ORDER BY model, seed, step, split, length")
            table = pa.Table.from_pylist([dict(row) for row in rows])
            temporary = args.output / "metrics.parquet.tmp"
            pq.write_table(table, temporary)
            temporary.replace(args.output / "metrics.parquet")


if __name__ == "__main__":
    main()

import json
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from safetensors.torch import load_model
import torch

from ..binding import MODELS, TOKEN_WIDTH, VOCABULARY, features


ARCHITECTURES = ("set_mlp", "transformer")
DIRECTIONS = (ARCHITECTURES, ARCHITECTURES[::-1])
DEFAULT_RUN = Path("runs/binding")
DEFAULT_OUTPUT = Path("runs/stage2")


def atlas_config(run):
    database = (run / "atlas.sqlite3").resolve()
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
        config = json.loads(connection.execute("SELECT value FROM metadata WHERE key='settings'").fetchone()[0])["config"]
        specialists = connection.execute(
            "SELECT model, seed, sum(train_wall_seconds) / count(*) FROM metrics "
            "WHERE step=? AND model IN ('set_mlp', 'transformer') GROUP BY model, seed",
            (config["steps"],),
        ).fetchall()
    costs = {(model, seed): seconds for model, seed, seconds in specialists}
    if any((model, seed) not in costs for model in ARCHITECTURES for seed in config["seeds"]):
        raise ValueError("The atlas run must contain final Set MLP and transformer checkpoints for each seed")
    return config, costs


def specialist(run, config, model, seed):
    instance = MODELS[model](config["width"])
    checkpoint = run / "checkpoints" / model / f"seed-{seed}" / f"step-{config['steps']:06d}.safetensors"
    load_model(instance, checkpoint)
    return instance.eval().requires_grad_(False)


def write_results(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        pq.write_table(pa.Table.from_pylist(rows), temporary)
        temporary.replace(path)


def state(model, sequence):
    return model.represent(features(sequence))


def matrix_flops(model, width, length):
    """Forward FLOPs for linear layers and attention matmuls per example, without readout."""
    if model == "set_mlp":
        return 2 * (length - 1) * ((TOKEN_WIDTH + VOCABULARY) * width + width**2)
    if model == "transformer":
        linear = length * (TOKEN_WIDTH * width + 8 * width**2)
        attention = 2 * length**2 * width
        return 2 * (linear + attention)
    raise ValueError(f"Unknown architecture {model}")


def readout_flops(width):
    return 2 * width * VOCABULARY


def specialist_flops(config, model, seed):
    """Replay the atlas training lengths to account for the cost of the source."""
    width = config["width"]
    lengths = (int(np.random.default_rng([seed, step]).choice(config["train_lengths"]))
               for step in range(1, config["steps"] + 1))
    return 3 * config["batch_size"] * sum(matrix_flops(model, width, length) + readout_flops(width)
                                         for length in lengths)


def cpu_setup():
    torch.set_num_threads(1)

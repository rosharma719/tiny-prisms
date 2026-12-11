from pathlib import Path
import sqlite3
import subprocess
import sys

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
import yaml

from atlas.binding import VOCABULARY, binding_batch, binding_signatures, training_batch


@pytest.mark.parametrize("length", (4, 8, 16))
def test_binding_has_exact_unambiguous_labels(length):
    inputs, targets = binding_batch(np.random.default_rng(7), 32, length)
    pairs, query = inputs[:, :-1], inputs[:, -1]
    matches = pairs[..., 0] == query[:, 0, None]
    assert matches.sum(dim=1).eq(1).all()
    assert query[:, 1].eq(VOCABULARY).all()
    assert torch.equal(pairs[..., 1][matches], targets)


def test_training_excludes_permuted_evaluation_bindings():
    evaluation, _ = binding_batch(np.random.default_rng(7), 32, 4)
    held_out = binding_signatures(evaluation[:, [2, 1, 0, 3]])
    assert np.array_equal(held_out, binding_signatures(evaluation))
    inputs, _ = training_batch(np.random.default_rng(7), 32, 4, held_out)
    assert not np.isin(binding_signatures(inputs), held_out).any()


def test_resume_matches_an_uninterrupted_run(tmp_path):
    config = yaml.safe_load(Path("configs/binding.yaml").read_text())
    config.update(models=["transformer"], seeds=[0], steps=4, checkpoint_every=2, batch_size=8, eval_examples=8)
    config_file = tmp_path / "test.yaml"
    config_file.write_text(yaml.safe_dump(config))
    command = [sys.executable, "-m", "atlas", "--config", str(config_file), "--output"]
    resumed, uninterrupted = tmp_path / "resumed", tmp_path / "uninterrupted"
    subprocess.run([*command, str(resumed), "--until-step", "2"], check=True)
    subprocess.run([*command, str(resumed)], check=True)
    subprocess.run([*command, str(uninterrupted)], check=True)

    final = Path("checkpoints/transformer/seed-0/step-000004.safetensors")
    assert (resumed / final).read_bytes() == (uninterrupted / final).read_bytes()
    query = "SELECT step, split, length, correct, loss, train_tokens FROM metrics ORDER BY step, split, length"
    with sqlite3.connect(resumed / "atlas.sqlite3") as saved, sqlite3.connect(uninterrupted / "atlas.sqlite3") as fresh:
        expected = fresh.execute(query).fetchall()
        assert saved.execute(query).fetchall() == expected
    assert pq.read_table(resumed / "metrics.parquet").num_rows == len(expected)

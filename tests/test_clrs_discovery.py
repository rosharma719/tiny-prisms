import numpy as np
import torch

from atlas.process.clrs_multimodal import Probes, checkpoint, reorder
from atlas.process.clrs_recipient import BACKENDS, PARAMETERS, Panel, rollout
from atlas.process.clrs_theta import Layout
from atlas.process.clrs_views import permute_feedforward


def test_native_checkpoint_mapping_round_trips_non_square_layers():
    source = {
        "C": np.arange(10, dtype=np.float32).reshape(2, 5),
        "blk/f1": np.arange(15, dtype=np.float32).reshape(3, 5),
        "blk/bf1": np.arange(5, dtype=np.float32),
    }
    model = Layout(source)
    result = model.native(model.state_dict())
    assert model.state_dict()["block.f1.weight"].shape == (5, 3)
    for name in source:
        np.testing.assert_array_equal(source[name], result[name])


@torch.no_grad()
def test_recipient_backends_support_consistent_node_relabeling():
    generator = torch.Generator().manual_seed(29)
    weights = torch.randn(PARAMETERS, generator=generator) * 0.1
    nodes = torch.randn(2, 5, 3, generator=generator)
    pairs = torch.randn(2, 5, 5, 2, generator=generator)
    target = torch.randint(5, (2, 5), generator=generator)
    panel = Panel(nodes, pairs, target, target[:, None], target, target[:, None])
    permutation = torch.tensor([3, 1, 4, 0, 2])
    for backend in BACKENDS:
        expected = rollout(weights, panel, backend, 3)
        permuted = rollout(weights, reorder(panel, permutation), backend, 3)
        torch.testing.assert_close(permuted, expected[..., permutation, :][..., permutation],
                                   atol=1e-6, rtol=1e-5)


def test_symmetry_view_pools_identical_values_under_row_and_column_permutations(tmp_path):
    from atlas.process.clrs_multimodal import Encoder
    from safetensors.numpy import save_file

    matrix = np.random.default_rng(12).normal(size=(9, 13)).astype(np.float32)
    first, second = tmp_path / "first.safetensors", tmp_path / "second.safetensors"
    save_file({"blk/a": matrix}, first)
    save_file({"blk/a": matrix[::-1, ::-1].copy()}, second)
    baseline, permuted = checkpoint(first), checkpoint(second)
    model = Encoder()
    pointer = torch.zeros((1, 3), dtype=torch.long)
    panel = Panel(torch.zeros(1, 3, 3), torch.zeros(1, 3, 3, 2), pointer,
                  pointer[:, None].expand(-1, 8, -1), pointer, pointer[:, None].expand(-1, 7, -1))
    probes = Probes(panel, torch.zeros(1, 8, 128, 3, 3), torch.zeros(1, 5, 128, 3, 3))
    torch.testing.assert_close(model(baseline, probes, "symmetry"), model(permuted, probes, "symmetry"))


def test_feedforward_view_moves_incoming_bias_and_outgoing_coordinates_together():
    rng = np.random.default_rng(6)
    state = {
        "blk/f1": rng.normal(size=(3, 7)),
        "blk/bf1": rng.normal(size=7),
        "blk/f2": rng.normal(size=(7, 3)),
    }
    moved = permute_feedforward(state, rng.permutation(7))
    x = rng.normal(size=(8, 3))

    def block(weights):
        pre = x @ weights["blk/f1"] + weights["blk/bf1"]
        return np.maximum(pre, 0) @ weights["blk/f2"]

    np.testing.assert_allclose(block(state), block(moved), atol=1e-12)

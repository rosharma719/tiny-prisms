import numpy as np
import torch
from torch import nn

from atlas.binding import SetMLP
from atlas.stage2.alignment import affine_fit, apply_delta
from atlas.stage2.chains import HELD_OUT_PATTERN, SUBSTITUTE, TRAIN_PATTERNS, ChainHost, chain_batch
from atlas.stage2.conversion import loss_and_flops, replacement_probabilities


def test_affine_alignment_transports_changes_without_overwriting_recipient_baseline():
    generator = torch.Generator().manual_seed(12)
    donor = torch.randn(128, 4, generator=generator)
    matrix = torch.arange(16, dtype=torch.float32).reshape(4, 4) / 4
    recipient = donor @ matrix + 9
    adapter = affine_fit(donor, recipient)
    changed = donor[:4] + 1
    baseline = recipient[:4] + 13
    np.testing.assert_allclose(apply_delta(baseline, donor[:4], changed, adapter).numpy(),
                               (baseline + (changed - donor[:4]) @ matrix).numpy(), atol=0.02)
    assert torch.equal(apply_delta(baseline, donor[:4], donor[:4], adapter), baseline)


def test_progressive_conversion_finishes_as_the_recipient_only():
    assert replacement_probabilities(0) == (0.25, 0)
    assert replacement_probabilities(1 / 3) == (1, 0)
    assert replacement_probabilities(1) == (1, 1)
    student = SetMLP(16)
    guide = nn.Module()  # Has neither a retrieval block nor a readout.
    inputs = torch.tensor([[[0, 3], [0, 16]], [[1, 4], [1, 16]]])
    labels = torch.tensor([3, 4])
    rng = np.random.default_rng(12)
    scratch, scratch_work = loss_and_flops(student, guide, inputs, labels, "scratch", 1, "set_mlp", "transformer", 16, rng)
    converted, converted_work = loss_and_flops(student, guide, inputs, labels, "progressive_not", 1,
                                               "set_mlp", "transformer", 16, rng)
    torch.testing.assert_close(scratch, converted)
    assert scratch_work == converted_work


def test_chain_labels_follow_the_raw_lookup_and_substitution_records():
    assert set(HELD_OUT_PATTERN).isdisjoint(TRAIN_PATTERNS)
    rng = np.random.default_rng(12)
    batch = chain_batch(rng, 64, 7, (*TRAIN_PATTERNS, *HELD_OUT_PATTERN))
    query = batch.start
    for step in range(batch.operations.shape[1]):
        reversed_record = batch.operations[:, step] == SUBSTITUTE
        raw = batch.tables[:, step]
        directed = torch.where(reversed_record[:, None, None], raw.flip(-1), raw)
        match = directed[..., 0] == query[:, None]
        assert match.sum(dim=1).eq(1).all()
        query = directed[..., 1][match]
        assert torch.equal(query, batch.answers[:, step])


def test_frozen_expert_still_backpropagates_to_trainable_interfaces():
    batch = chain_batch(np.random.default_rng(12), 4, 5, HELD_OUT_PATTERN)
    expert = SetMLP(16).requires_grad_(False)
    host = ChainHost(16, expert)
    prediction = host(batch.start, batch.tables, batch.operations)
    torch.testing.assert_close(prediction.sum(dim=1), torch.ones(4))
    loss = -prediction[torch.arange(4), batch.answers[:, -1]].log().mean()
    loss.backward()
    assert host.expert_query.weight.grad.abs().sum() > 0
    assert host.expert_output.weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in expert.parameters())

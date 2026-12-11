import numpy as np
import pytest
import torch

from atlas.stage4.experiment import local_examples, metrics, with_rehearsal
from atlas.stage4.models import ConceptHead, Encoder, adapt, logits_with, metarates, weights
from atlas.stage4.tasks import FORMATS, acquisition_trial, rule_candidates, symbolic_rule


@pytest.mark.parametrize("representation", FORMATS)
def test_one_demo_identifies_a_fixed_point_rule_and_rejects_short_path_rules(representation):
    for slot in (0, 1):
        support, query = acquisition_trial([17, slot], representation, slot, "equivalence", 8, 6, 12)
        assert not rule_candidates(support.prefix(1), ("direct", "bounded"))
        candidates = rule_candidates(support.prefix(1), ("fixed_point",))
        assert candidates and all(recipe[0] == slot for recipe in candidates)
        for recipe in candidates:
            np.testing.assert_array_equal(symbolic_rule(query.raw, *recipe), query.labels.numpy())
        assert support.inputs.shape[-1] == 19
        assert support.raw.shape[1] == 5  # The derived tag matches are audit-only.


def test_quotient_is_asymmetric_and_replay_keeps_the_support_budget():
    old, _ = acquisition_trial([19, 0], "graph", 0, "equivalence", 8, 4, 12)
    new, test = acquisition_trial([20, 0], "graph", 0, "quotient", 8, 4, 12)
    assert (test.labels != test.labels.transpose(-2, -1)).any()
    assert rule_candidates(new.prefix(1), ("quotient",)) == [(0, "direct", "quotient")]
    replay = with_rehearsal(new, old, 8)
    assert len(replay.inputs) == 8
    assert torch.equal(replay.inputs[:6], new.inputs[:6])
    assert torch.equal(replay.labels[-2:], old.labels[:2])
    control = local_examples(old, 0, "graph")
    assert torch.equal(old.inputs, control.inputs)
    assert (old.labels != control.labels).any()


def test_relational_encoder_is_equivariant_to_renumbering_entities():
    data, _ = acquisition_trial(22, "graph", 0, "equivalence", 2, 2, 8)
    model = Encoder().eval()
    permutation = torch.randperm(8)
    with torch.no_grad():
        original = model(data.inputs)
        permuted = model(data.inputs[:, permutation][:, :, permutation])
    torch.testing.assert_close(permuted, original[:, permutation][:, :, permutation], atol=1e-5, rtol=1e-5)


def test_weight_adaptation_updates_are_learnable_and_keeps_base_head_unchanged():
    data, _ = acquisition_trial(23, "graph", 1, "equivalence", 2, 2, 8)
    head = ConceptHead()
    initial = {name: value.detach().clone() for name, value in head.named_parameters()}
    rate = metarates(head)
    features = torch.randn(2, 8, 8, 24)
    adapted = adapt(head, weights(head), features, data.labels, steps=2, log_rates=rate)
    logits_with(head, adapted, features).square().mean().backward()
    assert any(parameter.grad.abs().sum() > 0 for parameter in rate.parameters())
    assert all(torch.equal(initial[name], value) for name, value in head.named_parameters())


def test_partition_metrics_penalize_a_non_transitive_graph():
    _, test = acquisition_trial(25, "graph", 0, "equivalence", 1, 2, 8)
    result = metrics(test.labels, test.labels)
    assert result["balanced_accuracy"] == 1
    assert result["exact"] == result["valid_partitions"] == len(test.labels)
    prediction = test.labels.clone()
    row, column = torch.nonzero(prediction[0] & ~torch.eye(8, dtype=torch.bool))[0]
    prediction[0, row, column] = False
    prediction[0, column, row] = False
    assert metrics(prediction, test.labels)["valid_partitions"] < len(test.labels)

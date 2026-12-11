import numpy as np
import torch

from atlas.binding import BindingTransformer, SetMLP
from atlas.mechanisms import (
    counterfactuals,
    mix_values,
    mlp_interventions,
    query_attention,
    query_logits,
    transplant_routing,
    transplant_value,
)


def test_counterfactuals_use_the_same_absent_value_in_both_edits():
    cases = counterfactuals(np.random.default_rng(42), 32, 16)
    rows = torch.arange(len(cases.target))
    assert (cases.match != cases.alternate).all()
    assert (cases.original[:, :-1, 1] != cases.replacement_target[:, None]).all()
    assert torch.equal(cases.changed_binding[rows, cases.match, 1], cases.replacement_target)
    assert torch.equal(cases.changed_distractors[rows, cases.alternate, 1], cases.replacement_target)
    assert torch.equal(cases.changed_distractors[rows, cases.match, 1], cases.target)
    assert torch.equal(cases.changed_query[:, :-1], cases.original[:, :-1])
    assert torch.equal(cases.changed_query[:, -1, 0], cases.original[rows, cases.alternate, 0])
    for edited in (cases.changed_query, cases.changed_binding, cases.changed_distractors):
        assert (edited != cases.original).sum(dim=(1, 2)).eq(1).all()


@torch.inference_mode()
def test_value_patches_equal_single_token_mlp_edits():
    cases = counterfactuals(np.random.default_rng(42), 4, 8)
    model = SetMLP(16).eval()
    results = {result.condition: result.logits for result in mlp_interventions(model, cases)}
    torch.testing.assert_close(results["patch_match_value"], model(cases.changed_binding))
    torch.testing.assert_close(results["patch_distractor_value"], model(cases.changed_distractors))
    assert not model.pair._forward_hooks


@torch.inference_mode()
def test_transformer_readout_and_routing_patch_preserve_recipient_self_weight():
    cases = counterfactuals(np.random.default_rng(42), 4, 8)
    model = BindingTransformer(16).eval()
    residual, weights, values = query_attention(model, cases.original)
    _, donor_weights, _ = query_attention(model, cases.changed_query)
    torch.testing.assert_close(query_logits(model, residual, mix_values(weights, values)), model(cases.original))
    routed = transplant_routing(weights, donor_weights)
    torch.testing.assert_close(routed[:, :, -1], weights[:, :, -1])
    torch.testing.assert_close(routed.sum(dim=-1), weights.sum(dim=-1))
    donor_pairs = donor_weights[:, :, :-1]
    routed_pairs = routed[:, :, :-1]
    torch.testing.assert_close(routed_pairs / routed_pairs.sum(dim=-1, keepdim=True),
                               donor_pairs / donor_pairs.sum(dim=-1, keepdim=True))

    _, _, donor_values = query_attention(model, cases.changed_binding)
    patched = transplant_value(values, donor_values, cases.match)
    torch.testing.assert_close(patched, donor_values)

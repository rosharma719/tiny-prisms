"""Causal interventions on the binding specialists from the CPU atlas."""

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .binding import VOCABULARY, BindingTransformer, SetMLP, binding_batch, features


@dataclass(frozen=True)
class Counterfactuals:
    original: Tensor
    changed_query: Tensor
    changed_binding: Tensor
    changed_distractors: Tensor
    target: Tensor
    alternate_target: Tensor
    replacement_target: Tensor
    match: Tensor
    alternate: Tensor


def counterfactuals(rng: np.random.Generator, count: int, length: int) -> Counterfactuals:
    if not 3 <= length <= VOCABULARY:
        raise ValueError("Counterfactuals require two or more bindings and an unused vocabulary value")
    original, target = binding_batch(rng, count, length)
    rows = torch.arange(count)
    match = (original[:, :-1, 0] == original[:, -1:, 0]).long().argmax(dim=1)
    offsets = torch.from_numpy(rng.integers(1, length - 1, size=count))
    alternate = (match + offsets) % (length - 1)
    alternate_target = original[rows, alternate, 1]
    # Use the same unused value for the matched edit and the distractor control.
    candidates = rng.random((count, VOCABULARY))
    candidates[rows[:, None].numpy(), original[:, :-1, 1].numpy()] = -1
    replacement_target = torch.from_numpy(candidates.argmax(axis=1))

    changed_query = original.clone()
    changed_query[:, -1, 0] = original[rows, alternate, 0]
    changed_binding = original.clone()
    changed_binding[rows, match, 1] = replacement_target
    changed_distractors = original.clone()
    changed_distractors[rows, alternate, 1] = replacement_target
    return Counterfactuals(original, changed_query, changed_binding, changed_distractors,
                           target, alternate_target, replacement_target, match, alternate)


@dataclass(frozen=True)
class Intervention:
    condition: str
    target: str
    logits: Tensor
    matched_attention: Tensor | None = None
    foil: str = "alternate"


def input_controls(model, cases: Counterfactuals) -> Iterator[Intervention]:
    yield Intervention("baseline", "original", model(cases.original))
    yield Intervention("change_query", "alternate", model(cases.changed_query), foil="original")
    yield Intervention("change_queried_value", "replacement", model(cases.changed_binding), foil="original")
    yield Intervention("change_distractor_value", "original", model(cases.changed_distractors), foil="replacement")


def mlp_interventions(model: SetMLP, cases: Counterfactuals) -> Iterator[Intervention]:
    rows = torch.arange(len(cases.target))

    def capture(inputs):
        activations = []
        with model.pair.register_forward_hook(lambda module, args, output: activations.append(output)):
            model(inputs)
        return activations[0]

    query = capture(cases.changed_query)
    binding = capture(cases.changed_binding)
    distractors = capture(cases.changed_distractors)

    def intervene(positions, donor):
        def replace(module, args, output):
            patched = output.clone()
            for position in positions:
                patched[rows, position] = 0 if donor is None else donor[rows, position]
            return patched

        with model.pair.register_forward_hook(replace):
            return model(cases.original)

    yield Intervention("ablate_match", "original", intervene((cases.match,), None))
    yield Intervention("ablate_distractor", "original", intervene((cases.alternate,), None))
    yield Intervention("patch_match_value", "replacement", intervene((cases.match,), binding), foil="original")
    yield Intervention("patch_distractor_value", "original", intervene((cases.alternate,), distractors), foil="replacement")
    yield Intervention("patch_query_old_match", "alternate", intervene((cases.match,), query), foil="original")
    yield Intervention("patch_query_new_match", "alternate", intervene((cases.alternate,), query), foil="original")
    yield Intervention("patch_query_both_matches", "alternate", intervene((cases.match, cases.alternate), query), foil="original")


def query_attention(model: BindingTransformer, inputs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Recover the query residual, routing probabilities and per-head value vectors."""
    embedded = model.input(features(inputs))
    attention = model.attention.self_attn
    batch, length, _ = embedded.shape
    projected = F.linear(embedded, attention.in_proj_weight, attention.in_proj_bias)
    query, keys, values = (
        tensor.reshape(batch, length, attention.num_heads, attention.head_dim).transpose(1, 2)
        for tensor in projected.chunk(3, dim=-1)
    )
    scores = (query[:, :, -1:, :] @ keys.transpose(-2, -1)).squeeze(-2)
    return embedded[:, -1], (scores * attention.head_dim ** -0.5).softmax(dim=-1), values


def query_logits(model: BindingTransformer, residual: Tensor, head_outputs: Tensor) -> Tensor:
    """Read out the single post-norm encoder layer at the query position in eval mode."""
    layer = model.attention
    projected = layer.self_attn.out_proj(head_outputs.flatten(start_dim=1))
    hidden = layer.norm1(residual + projected)
    feed_forward = layer.linear2(layer.activation(layer.linear1(hidden)))
    return model.output(layer.norm2(hidden + feed_forward))


def mix_values(weights: Tensor, values: Tensor) -> Tensor:
    return (weights.unsqueeze(-1) * values).sum(dim=2)


def transplant_routing(weights: Tensor, donor: Tensor) -> Tensor:
    """Change relative weights over memory pairs, preserving query self-weight."""
    pair_mass = weights[:, :, :-1].sum(dim=-1, keepdim=True)
    donor_pairs = donor[:, :, :-1]
    donor_mass = donor_pairs.sum(dim=-1, keepdim=True)
    relative = donor_pairs / donor_mass.clamp_min(torch.finfo(donor.dtype).tiny)
    # If donor pair probabilities underflow, retain the recipient distribution.
    transplanted = torch.where(donor_mass > 0, relative * pair_mass, weights[:, :, :-1])
    return torch.cat((transplanted, weights[:, :, -1:]), dim=-1)


def transplant_value(values: Tensor, donor: Tensor, positions: Tensor) -> Tensor:
    rows = torch.arange(len(positions))
    patched = values.clone()
    patched[rows, :, positions] = donor[rows, :, positions]
    return patched


def transformer_interventions(model: BindingTransformer, cases: Counterfactuals,
                              baseline: Tensor) -> Iterator[Intervention]:
    residual, weights, values = query_attention(model, cases.original)
    heads = mix_values(weights, values)
    torch.testing.assert_close(query_logits(model, residual, heads), baseline, atol=1e-5, rtol=1e-5)

    _, changed_routes, _ = query_attention(model, cases.changed_query)
    _, _, changed_values = query_attention(model, cases.changed_binding)
    _, _, changed_distractors = query_attention(model, cases.changed_distractors)
    rerouted_heads = mix_values(transplant_routing(weights, changed_routes), values)
    match = cases.match[:, None, None].expand(-1, weights.shape[1], -1)
    matched_attention = weights.gather(2, match).squeeze(-1)

    for head in range(weights.shape[1]):
        ablated = heads.clone()
        ablated[:, head] = 0
        yield Intervention(f"ablate_head_{head}", "original", query_logits(model, residual, ablated),
                           matched_attention[:, head])
        rerouted = heads.clone()
        rerouted[:, head] = rerouted_heads[:, head]
        yield Intervention(f"patch_routing_head_{head}", "alternate", query_logits(model, residual, rerouted), foil="original")

    yield Intervention("ablate_all_heads", "original", query_logits(model, residual, torch.zeros_like(heads)))
    yield Intervention("patch_routing_all_heads", "alternate", query_logits(model, residual, rerouted_heads), foil="original")
    patched = transplant_value(values, changed_values, cases.match)
    yield Intervention("patch_match_value", "replacement", query_logits(model, residual, mix_values(weights, patched)), foil="original")
    patched = transplant_value(values, changed_distractors, cases.alternate)
    yield Intervention("patch_distractor_value", "original", query_logits(model, residual, mix_values(weights, patched)), foil="replacement")

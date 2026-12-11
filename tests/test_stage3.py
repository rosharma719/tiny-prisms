import numpy as np
import torch
from torch.nn import functional as F

from atlas.stage3.experiment import symbolic_predict
from atlas.stage3.models import DemonstrationRouter
from atlas.stage3.tasks import (
    ENTITIES, FIELDS, HELD_OUT, MAX_DEPTH, NOVEL, OPERATIONS, SPATIAL_MAPS,
    episodes, grammar, patterns, scenes, solutions,
)


def test_card_features_encode_exact_heterogeneous_transitions():
    cards, exact = scenes(np.random.default_rng(20), 16)
    rows = np.arange(len(cards))[:, None]
    np.testing.assert_array_equal(cards[..., FIELDS["binding"]].argmax(-1), exact[:, 0])
    np.testing.assert_array_equal(cards[..., FIELDS["left_tag"]], cards[rows, exact[:, 1], FIELDS["right_tag"]])
    scores = cards[..., FIELDS["scores"]]
    first, second = np.split(cards[..., FIELDS["choices"]], 2, axis=-1)
    np.testing.assert_array_equal(np.where(scores[..., 0] > scores[..., 1], first.argmax(-1), second.argmax(-1)), exact[:, 2])
    assignments = cards[rows, exact[:, 3], FIELDS["assignment"]]
    x, y = (part.argmax(-1) for part in np.split(assignments, 2, axis=-1))
    fixed_x, parity = (part.argmax(-1) for part in np.split(cards[..., FIELDS["requirements"]], 2, axis=-1))
    np.testing.assert_array_equal(x, fixed_x)
    np.testing.assert_array_equal((x + y) % 3, parity)
    np.testing.assert_array_equal(SPATIAL_MAPS[cards[:, 0, FIELDS["symmetry"]].argmax(-1)], exact[:, 4])


def test_novel_primitive_is_outside_the_entire_known_candidate_grammar():
    data = episodes(np.random.default_rng(21), 32, "novel")
    assert all(rule == (NOVEL,) for rule in data.rules)
    assert (symbolic_predict(data) == -1).all()
    assert torch.equal(symbolic_predict(data, extended=True), data.target)


def test_symbolic_and_soft_induction_agree_when_all_consistent_rules_predict_the_same_answer():
    data = episodes(np.random.default_rng(22), 24, "composition")
    assert set(data.rules) <= set(HELD_OUT)
    assert set(patterns("train")).isdisjoint(data.rules)
    outcomes = solutions(data.exact.numpy(), data.starts.numpy(), grammar(MAX_DEPTH))
    valid = (outcomes[:, :-1] == data.demonstrated.numpy()[..., None]).all(axis=1)
    unambiguous = ((outcomes[:, -1] == data.target.numpy()[:, None]) | ~valid).all(axis=1)
    assert unambiguous.any()
    matrices = F.one_hot(data.exact[:, :, :len(OPERATIONS)], ENTITIES).float()
    posterior = DemonstrationRouter()(matrices, data.starts, data.demonstrated, MAX_DEPTH)
    torch.testing.assert_close(posterior.sum(-1), torch.ones(len(data.target)))
    assert torch.equal(posterior.argmax(-1)[unambiguous], data.target[unambiguous])
    assert all(len(rule) == 3 for rule in patterns("depth"))
    assert all(len(rule) == 4 for rule in patterns("constructible"))

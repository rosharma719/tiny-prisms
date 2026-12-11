import numpy as np
import pytest
import torch

from atlas.stage5.algebra import INVERSE, apply
from atlas.stage9.tasks import PRIME, NODES, algebra_grid, paired_proofs, route, verified_facts


@pytest.mark.parametrize("intervention", ("algebra", "logic"))
def test_paired_proofs_preserve_union_and_change_only_the_target_evidence(intervention):
    data = paired_proofs(np.random.default_rng(123), 24, 5, intervention)
    assert torch.equal(data.edges[::2], data.edges[1::2])
    assert torch.equal(data.source[::2], data.source[1::2])
    assert torch.equal(data.goal[::2], data.goal[1::2])
    rows = torch.arange(len(data.goal))
    assert data.proof[rows, data.goal].any(-1).tolist() == [True, False] * 24
    union = route(data.edges.numpy(), data.present.numpy(), data.source.numpy(),
                  np.ones((*data.present.shape, 1), dtype=bool), data.depth)
    assert union[rows.numpy(), data.goal.numpy(), 0].all()
    if intervention == "algebra":
        assert torch.equal(data.present[::2], data.present[1::2])
        assert ((data.equations[::2] != data.equations[1::2]).sum(dim=(1, 2)) == 1).all()
    else:
        assert torch.equal(data.equations[::2], data.equations[1::2])
        assert ((data.present[::2] != data.present[1::2]).sum(dim=1) == 1).all()


def test_verified_facts_are_the_selected_witness_slice_of_guarded_deduction():
    data = paired_proofs(np.random.default_rng(42), 12, 4, "logic")
    enabled, reached = verified_facts(data)
    actual = route(data.edges.numpy(), data.present.numpy(), data.source.numpy(), enabled.numpy()[..., None], data.depth)
    assert torch.equal(torch.from_numpy(actual).squeeze(-1), reached)
    assert reached.shape == (len(data.goal), NODES)


def test_affine_grid_covers_the_field_with_nonzero_variables_coefficients():
    guards, witness = algebra_grid()
    assert len(guards) == (PRIME - 1) * PRIME**2
    a, b, y = guards.numpy().T
    assert np.all(a != 0)
    np.testing.assert_array_equal((a * witness.numpy() + b) % PRIME, y)
    np.testing.assert_array_equal(apply(INVERSE, a, b, y, PRIME), witness.numpy())


def test_extended_schedules_and_local_algebra():
    from atlas.stage9.extended import checkpoint_steps, eval_steps, local_algebra
    from atlas.stage9.model import Reasoner
    from atlas.stage9.train import suite

    saves = checkpoint_steps(50_000)
    assert saves[0] == 1 and saves[-1] == 50_000 and len(saves) <= 33
    assert set(saves) <= set(eval_steps(50_000))
    assert eval_steps(1_100)[-1] == 1_100
    value = local_algebra(Reasoner(8), suite(7, 4, depths=(4,)))
    assert 0.0 <= value <= 1.0

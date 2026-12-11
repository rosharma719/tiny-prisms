from copy import deepcopy

import pytest
import torch

from atlas.stage5.algebra import INVERSE, TEST_DOMAINS, transition_grid
from atlas.stage5.models import AlgebraHost
from atlas.stage6.models import expand, integrate, scaffold
from atlas.stage7.alignment import activations, assignment, permute, weight_alignment
from atlas.stage7.costs import cost_to_gate
from atlas.stage7.data import TransportCase, passed


def test_assignment_maximizes_score_jointly():
    matrix = torch.tensor([[9., 8., 1.], [8., 1., 1.], [0., 5., 9.]])
    assert assignment(matrix).tolist() == [1, 0, 2]


@torch.no_grad()
def test_matching_recovers_a_portable_update_after_an_exact_gauge_change():
    origin = scaffold(AlgebraHost(), 42)
    donor = deepcopy(origin)
    donor.encoder.self_attn.in_proj_bias.add_(torch.arange(96) / 100)
    donor.encoder.linear2.weight.add_(0.05)
    donor.readouts[INVERSE].bias.add_(torch.arange(11) / 30)
    host = expand(origin, 42)
    units = torch.randperm(host.encoder.linear1.out_features, generator=torch.Generator().manual_seed(7))
    host.load_state_dict(permute(host.state_dict(), units, torch.tensor([1, 0])))
    case = TransportCase(TEST_DOMAINS[0], 0, INVERSE, host, origin, donor, 120, 0, 0, 0)
    x = transition_grid(case.domain, INVERSE).inputs
    torch.testing.assert_close(origin(x, INVERSE), host(x, INVERSE), atol=1e-5, rtol=1e-5)
    delta, _ = weight_alignment(case)
    torch.testing.assert_close(integrate(host, delta)(x, INVERSE), donor(x, INVERSE), atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_activation_capture_reconstructs_the_native_prefix():
    model = scaffold(AlgebraHost(), 42)
    inputs = transition_grid(TEST_DOMAINS[0], INVERSE).inputs
    _, _, prefix = activations(model, inputs)
    torch.testing.assert_close(prefix.reshape(len(inputs), 4, -1)[:, 2], model.represent(inputs), atol=1e-5, rtol=1e-5)


def test_cost_ledger_charges_failed_attempts_and_prior_work_to_successes():
    failed = {"donor_flops": 10, "integration_flops": 2, "controller_flops": 0, "gate": False, "step": 12}
    later = {**failed, "donor_flops": 30, "integration_flops": 3, "step": 36}
    total = cost_to_gate((20, 80, 40), [failed, later], share=2)
    assert not total["passed"]
    assert total["cold_capped_total"] == 100
    assert total["cold_with_fallback"] == 95
    successful = {**later, "gate": True, "controller_flops": 30}
    total = cost_to_gate((20, 80, 40), [failed, successful], share=2)
    assert total["first_step"] == 36
    assert total["cold_with_fallback"] == 85
    assert total["amortized_with_fallback"] == 70


@pytest.mark.parametrize("residual,expected", [(95, True), (94, False)])
def test_success_gate_requires_each_native_task_to_be_retained(residual, expected):
    before = {"retain_forward": (100, 100), "retain_residual": (100, 100)}
    after = {"retain_forward": (100, 100), "retain_residual": (residual, 100), "solve_deep": (96, 100)}
    assert passed(after, before) is expected

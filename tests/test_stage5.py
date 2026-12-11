from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from atlas.stage5.algebra import (INVERSE, SOURCE_DOMAINS, SPLITS, TEST_DOMAINS, VOCABULARY, apply, episode,
                                  transition_grid)
from atlas.stage5.controller import head_parameters, permute_donor, write_delta
from atlas.stage5.experiment import integrate_conversion, new_host
from atlas.stage5.models import AlgebraSpecialist, evaluate_equation


@pytest.mark.parametrize("domain", TEST_DOMAINS)
def test_exact_atomic_tables_solve_all_expression_splits(domain):
    prime = domain.prime
    for split in SPLITS:
        cases = episode(np.random.default_rng(29), domain, 28, split)
        tables = {}
        for mode in set(cases.modes):
            data = transition_grid(domain, mode)
            a, b, x, _ = data.inputs.T
            table = torch.zeros((prime,) * 4)
            table[a, b, x] = F.one_hot(data.target, prime).float()
            tables[mode] = table
        assert torch.equal(evaluate_equation(tables, cases, prime).argmax(-1), cases.target)


def test_an_affine_inverse_recovers_the_original_unknown():
    x = np.arange(7)
    outcomes = apply(0, 3, 4, x, 7)
    np.testing.assert_array_equal(apply(INVERSE, 3, 4, outcomes, 7), x)
    assert not ({(d.prime, d.code) for d in SOURCE_DOMAINS} & {(d.prime, d.code) for d in TEST_DOMAINS})
    assert TEST_DOMAINS[-1].prime not in {d.prime for d in SOURCE_DOMAINS}


@torch.no_grad()
def test_wrong_symbol_donor_is_the_original_solver_in_a_different_basis():
    donor = AlgebraSpecialist().eval()
    scrambled = permute_donor(donor, 7, 34)
    rng = torch.Generator().manual_seed(34)
    permutation = torch.randperm(7, generator=rng)
    symbols = torch.cat((permutation, torch.arange(7, VOCABULARY)))
    inputs = transition_grid(TEST_DOMAINS[0], INVERSE).inputs
    transformed = inputs.clone()
    transformed[:, :3] = symbols[inputs[:, :3]]
    torch.testing.assert_close(scrambled(transformed)[:, symbols], donor(inputs))


def test_weight_only_transfer_writes_the_native_solver_readout_without_replacing_other_weights():
    host = new_host(1)
    before = {name: value.clone() for name, value in host.state_dict().items()}
    delta = torch.full_like(head_parameters(host), 0.5)
    write_delta(host, delta)
    for name, parameter in host.state_dict().items():
        expected = before[name] + 0.5 if name.startswith(f"readouts.{INVERSE}.") else before[name]
        torch.testing.assert_close(parameter, expected)


def test_conversion_merge_adds_task_delta_from_common_initialization():
    initial = new_host(1)
    converted, recipient = deepcopy(initial), deepcopy(initial)
    write_delta(converted, torch.ones_like(head_parameters(converted)))
    with torch.no_grad():
        recipient.readouts[0].bias.fill_(7)
    merged = integrate_conversion(recipient, converted, initial)
    torch.testing.assert_close(head_parameters(merged), head_parameters(recipient) + 1)
    torch.testing.assert_close(merged.readouts[0].bias, recipient.readouts[0].bias)

from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from atlas.stage5.algebra import INVERSE, TEST_DOMAINS, transition_grid
from atlas.stage5.models import AlgebraHost, evaluate_equation
from atlas.stage6.controller import Pair, describe
from atlas.stage6.models import LOGIC, QUADRATIC, expand, integrate, recode, scaffold, weight_delta
from atlas.stage6.tasks import apply, chain, grid


@torch.no_grad()
def test_a_shared_delta_has_the_donors_behavior_in_the_identity_expanded_host():
    ancestor = scaffold(AlgebraHost(), 1)
    host = expand(ancestor, 1)
    donor = deepcopy(ancestor)
    donor.encoder.linear1.bias.add_(0.12)
    donor.readouts[INVERSE].bias.add_(torch.arange(11) / 11)
    query = transition_grid(TEST_DOMAINS[0], INVERSE).inputs
    torch.testing.assert_close(ancestor(query, INVERSE), host(query, INVERSE))
    transplanted = integrate(host, weight_delta(donor, ancestor))
    torch.testing.assert_close(donor(query, INVERSE), transplanted(query, INVERSE))
    for native, replacement in zip(host.extension.parameters(), transplanted.extension.parameters()):
        torch.testing.assert_close(native, replacement)


@torch.no_grad()
def test_recoded_donor_implements_the_same_algebra_in_a_different_symbol_system():
    model = scaffold(AlgebraHost(), 2)
    scrambled = recode(model, 7, 17)
    rng = torch.Generator().manual_seed(17)
    permutation = torch.randperm(7, generator=rng)
    assert not torch.equal(permutation, torch.arange(7))
    symbols = torch.cat((permutation, torch.arange(7, 11)))
    original = transition_grid(TEST_DOMAINS[0], INVERSE).inputs
    transformed = original.clone()
    transformed[:, :3] = symbols[original[:, :3]]
    torch.testing.assert_close(scrambled(transformed, INVERSE)[:, symbols], model(original, INVERSE))


def test_endpoint_features_do_not_read_the_donors_ancestor():
    domain = TEST_DOMAINS[0]
    ancestor = scaffold(AlgebraHost(), 0)
    independent = scaffold(AlgebraHost(), 1)
    host, donor = expand(ancestor, 0), deepcopy(ancestor)
    first = Pair(domain, 0, 360, host, donor, ancestor, ancestor)
    second = Pair(domain, 0, 360, host, donor, independent, ancestor)
    da, fa, _ = describe(first, "endpoint_weights", None)
    db, fb, _ = describe(second, "endpoint_weights", None)
    assert all(torch.equal(da[name], db[name]) for name in da)
    torch.testing.assert_close(fa, fb)
    altered, _, _ = describe(second, "task_delta", None)
    assert any(not torch.equal(da[name], altered[name]) for name in da)


def test_logic_and_quadratic_chains_match_their_exact_atomic_rules():
    domain = TEST_DOMAINS[1]
    decode = np.argsort(domain.code)
    for mode in (LOGIC, QUADRATIC):
        inputs = grid(domain, mode)
        a, b, x, _ = inputs.numpy().T
        labels = domain.encode(apply(mode, decode[a], decode[b], decode[x], domain.prime))
        table = torch.zeros((domain.prime,) * 4)
        table[a, b, x] = F.one_hot(torch.from_numpy(labels), domain.prime).float()
        cases = chain(np.random.default_rng(20), domain, 64, mode)
        assert torch.equal(evaluate_equation({mode: table}, cases, domain.prime).argmax(-1), cases.target)

import torch
from torch.nn import functional as F

from atlas.stage5.algebra import INVERSE, TEST_DOMAINS, transition_grid
from atlas.stage6.models import CompatibleHost
from atlas.stage8.model import FULL_WIDTH, NestedHost, forward_flops, selected_logits
from atlas.stage8.train import gate, training_batch, width_at


def update(model, optimizer, width, inputs, expected):
    optimizer.zero_grad(set_to_none=True)
    prediction = selected_logits(model.backbone, model.represent(inputs, width), inputs)
    F.cross_entropy(prediction[:, :7], expected).backward()
    optimizer.step()


def test_growth_preserves_function_and_optimizer_state_and_exports_a_dense_host():
    model = NestedHost(CompatibleHost(expanded=True), seed=0, ratio=8)
    narrow = model.widths[8]
    examples = transition_grid(TEST_DOMAINS[0], INVERSE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    update(model, optimizer, narrow, examples.inputs, examples.target)
    parameter = model.chunks[0].down
    prior_state = optimizer.state[parameter]["exp_avg"].clone()
    model.eval()
    with torch.no_grad():
        before = model(examples.inputs, INVERSE)
        added = model.grow(FULL_WIDTH)
        optimizer.add_param_group({"params": added})
        current = model(examples.inputs, INVERSE)
        exported = model.export()
        torch.testing.assert_close(current, before)
        torch.testing.assert_close(exported(examples.inputs, INVERSE), current)
    assert torch.equal(optimizer.state[parameter]["exp_avg"], prior_state)
    assert sum(p.numel() for p in exported.parameters()) == model.active_parameters(FULL_WIDTH)


def test_small_step_leaves_previously_active_tail_and_its_adam_state_untouched():
    model = NestedHost(CompatibleHost(expanded=True), seed=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    examples = transition_grid(TEST_DOMAINS[0], INVERSE)
    update(model, optimizer, FULL_WIDTH, examples.inputs, examples.target)
    tail = model.chunks[-1].down
    before = tail.detach().clone()
    state = optimizer.state[tail]["exp_avg"].clone()
    update(model, optimizer, model.widths[8], examples.inputs, examples.target)
    assert tail.grad is None
    assert torch.equal(tail, before)
    assert torch.equal(optimizer.state[tail]["exp_avg"], state)


def test_width_ratios_and_consolidation_steps_match_the_declared_design():
    model = NestedHost(CompatibleHost(expanded=True), seed=0)
    total = model.active_parameters(FULL_WIDTH)
    for ratio, width in model.widths.items():
        assert abs(model.active_parameters(width) / total - 1 / ratio) < 0.001
        assert forward_flops(width) < forward_flops(FULL_WIDTH)
        assert width_at("B_grow", width, 12, 12, 8) == width
        assert width_at("B_grow", width, 13, 12, 8) == FULL_WIDTH
        assert width_at("D_consolidate", width, 8, 12, 8) == FULL_WIDTH
        assert width_at("E_consistency", width, 8, 12, 8) == FULL_WIDTH
        assert width_at("E_consistency", width, 7, 12, 8) == width


def test_training_examples_are_paired_and_final_gate_requires_all_earlier_abilities():
    args = (TEST_DOMAINS[0], 1, 2, 17, 48, 48)
    a, b = training_batch(*args), training_batch(*args)
    assert a[0].shape == (96, 4)
    assert all(torch.equal(left, right) for left, right in zip(a, b))
    baseline = {"retain_forward": (100, 100), "retain_residual": (100, 100)}
    scores = {**baseline, "solve_deep": (95, 100), "solve_alternating": (95, 100),
              "solve_substitute": (95, 100), "logic_chain": (95, 100), "quadratic_chain": (95, 100)}
    assert gate(scores, baseline, 2)
    assert not gate({**scores, "solve_deep": (94, 100)}, baseline, 2)
    assert not gate({**scores, "retain_residual": (94, 100)}, baseline, 2)

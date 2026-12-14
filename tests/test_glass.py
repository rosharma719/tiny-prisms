from copy import deepcopy

import numpy as np

from atlas.glass import benchmark
from atlas.glass.qualify import decode, encode, symbolic
from atlas.stage3 import tasks


def test_matched_views_preserve_the_stage3_transitions():
    cards, original = tasks.scenes(np.random.default_rng(86), 3)
    for scene, expected in zip(cards, original, strict=True):
        relation = benchmark.unpack(scene)
        for view in benchmark.VIEWS:
            rendered = benchmark.render(relation, 4, "IBCDFEGHA", view)
            restored, start, aliases = benchmark.parse(rendered, view)
            assert start == 4
            assert aliases == "IBCDFEGHA"
            assert np.array_equal(benchmark.transitions(restored), expected)


def test_verifier_distinguishes_ambiguity_and_novelty():
    rng = np.random.default_rng(41)
    novel = benchmark.builtin(rng, "new-operation", 2)
    for item in novel:
        scenes, starts, labels, aliases = decode(item, "grid")
        assert item["verifier"]["status"] == "outside"
        assert symbolic(scenes, starts, labels, aliases, benchmark.KNOWN) is None
        assert (
            symbolic(
                scenes, starts, labels, aliases, (*benchmark.KNOWN, (tasks.NOVEL,))
            )
            == item["answer"]
        )
    ambiguous = benchmark.builtin(rng, "ambiguous", 2)
    assert all(len(item["verifier"]["possible_answers"]) > 1 for item in ambiguous)


def test_factorial_separates_rule_answer_and_scene():
    for pair in benchmark.factorial(np.random.default_rng(19), 5):
        source, alternate, donors = (
            pair[name] for name in ("recipient", "counterfactual", "donors")
        )
        assert len(set(pair["answers"].values())) == 3
        assert source["scene_hashes"] == alternate["scene_hashes"]
        assert (
            source["views"]["english"]["query"]
            == alternate["views"]["english"]["query"]
        )
        used = set(source["scene_hashes"])
        for label, donor in donors.items():
            assert not used.intersection(donor["scene_hashes"])
            used.update(donor["scene_hashes"])
            assert (donor["program"] != source["program"]) == (label[0] == "1")
            assert (donor["answer"] != source["answer"]) == (label[1] == "1")


def test_language_prompt_excludes_evaluator_labels():
    class LiteralTokenizer:
        def encode(self, text, add_special_tokens):
            assert not add_special_tokens
            return text

    (row,) = benchmark.builtin(np.random.default_rng(21), "fresh", 1)
    changed = deepcopy(row)
    changed.update(answer="evaluator-only", program=("hidden-rule",))
    assert encode(LiteralTokenizer(), row, "english") == encode(
        LiteralTokenizer(), changed, "english"
    )


def test_controlled_factorial_uses_recipient_execution_and_a_distinct_donor_answer():
    from atlas.glass.views import factorial, population

    data = population(701934, 2)
    source, donor, target_rule, answer, donor_answer = factorial(data)["11"].T
    assert (source != donor).all()
    assert (target_rule != data[-2][source]).all()
    assert (target_rule == data[-2][donor]).all()
    assert (donor_answer == data[-1][donor]).all()
    assert (answer == data[2][source, target_rule]).all()
    assert (answer != donor_answer).all()
    assert (answer != data[-1][source]).all()


def test_qwen_decomposition_changes_the_evidence_supplied():
    from atlas.glass.decompose import examples

    panels = examples(2, False)
    assert [r["answer"] for r in panels["induction"]] == [
        r["answer"] for r in panels["execution"]
    ]
    for execution, induction, recognition, given_rule, one_step in zip(
        panels["execution"],
        panels["induction"],
        panels["recognition"],
        panels["oracle_rule"],
        panels["oracle_steps"],
        strict=True,
    ):
        assert execution["scenes"] == induction["scenes"] == recognition["scenes"]
        assert execution["prompt"].count("Answer:") == 1
        assert induction["prompt"].count("Answer:") == 5
        assert "Which rule" in recognition["prompt"]
        assert " then " in given_rule["prompt"] and " then " not in one_step["prompt"]
        assert given_rule["answer"] == one_step["answer"]


def test_balanced_targets_preserve_qwen_evidence_under_relabeling():
    from atlas.glass.decompose import examples, relabel

    train = examples(1, True)
    for panel in ("execution", "recognition", "induction", "composition"):
        row = train[panel][0]
        target = "B" if row["answer"] == "A" else "A"
        renamed = relabel(row, panel, target)
        assert renamed["answer"] == target
        assert renamed["scenes"] == row["scenes"]
        assert relabel(renamed, panel, row["answer"]) == row
        if panel == "recognition":
            assert (
                renamed["prompt"].split("Which rule")[0]
                == row["prompt"].split("Which rule")[0]
            )
        else:
            assert "A through I" in renamed["prompt"]


def test_arithmetic_evidence_distinguishes_rules_and_preserves_the_query():
    from atlas.glass.arithmetic import COUNTS, episodes, prediction, render

    row = next(episodes("weighted-sum", 8, 120516, 0))
    assert all(a == b for _, _, (a, b) in row["unknowns"])
    assert all(a != b for _, _, (a, b) in [row["query"], *row["informative"]])
    forms = [render(row, count) for count in COUNTS]
    assert all(q == forms[0][1] and gold == forms[0][2] for _, q, gold in forms)
    assert all(prompt.count(" -> ") == 16 for prompt, _, _ in forms)
    assert prediction(" -14\n") == "-14"
    assert prediction(" 3.14") is None


def test_language_native_diagnostic_uses_disjoint_input_folds():
    from atlas.glass.arithmetic import render, unary_episodes

    fit, test = [list(unary_episodes("quotient", 8, 120516, i)) for i in (0, 1)]

    def inputs(rows):
        return {x for row in rows for x, _, _ in [row["query"], *row["informative"]]}

    assert inputs(fit).isdisjoint(inputs(test))
    for row in test:
        assert len({x for x, _, _ in row["informative"]}) == 16
        assert " has not been shown." in render(row, irrelevant=True)[0]


def test_online_analytic_update_matches_batch_ridge():
    import torch

    from atlas.glass.update_transfer import (
        COUNTS,
        NOISE,
        D,
        analytic,
        episodes,
        rollout,
    )

    fixture = episodes(52, 8, "sign")
    support, observations, query, actual = fixture
    scores = rollout(fixture, analytic)
    for index, count in enumerate(COUNTS):
        x = support[:, :count]
        y = observations[:, :count]
        w = torch.linalg.solve(
            x.mT @ x + NOISE**2 * torch.eye(D), (x.mT @ y[..., None])
        )
        error = ((query @ w).squeeze(-1) - actual).square().mean(-1)
        torch.testing.assert_close(scores[:, index], error, atol=2e-5, rtol=2e-5)


def test_update_stitch_preserves_predictions_under_known_rotation():
    import torch

    from atlas.glass.update_generalization import (
        Learner,
        batch,
        orientation,
        rollout,
        stitch,
    )

    data = batch(432, 8, 8, "impulse", "linear")
    x, y, query, truth = data
    basis = orientation(432, 8)
    donor = Learner("coordinate", 432)
    with torch.no_grad():
        donor.core.out.weight.fill_(0.025)
        donor.core.out.bias.fill_(0.1)
        rotated = (x @ basis, y, query @ basis, truth)
        torch.testing.assert_close(
            rollout(data, donor),
            rollout(rotated, stitch(donor, basis.T)),
            rtol=3e-6,
            atol=3e-6,
        )


def test_recurrent_router_uses_past_innovations_and_resets_per_rollout():
    import torch

    from atlas.glass.update_sequence import make_route

    def clean(x, _gram, _n, _residual):
        return torch.zeros_like(x)

    def robust(x, _gram, _n, _residual):
        return torch.ones_like(x)

    route = make_route(clean, robust, torch.tensor([-1.0, 3.0]), "hard")
    x, gram = torch.ones(2, 3), torch.zeros(2, 3, 3)
    assert not route(x, gram, 0, torch.tensor([10.0, 0.0])).any()
    assert route(x, gram, 1, torch.tensor([0.0, 10.0])).tolist() == [
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
    ]
    assert not route(x, gram, 0, torch.tensor([0.0, 0.0])).any()


def test_arc_graft_serialization_hides_the_answer_and_validates_exact_grids():
    from atlas.glass.arc_graft_data import Case, grid_text, parse_grid, question

    task = {
        "train": [{"input": [[1, 2]], "output": [[2, 1]]}],
        "test": [{"input": [[2, 3], [4, 5]], "output": [[9, 8], [7, 6]]}],
    }
    case = Case("probe", "fixture", "test", task)
    assert "98|76" not in question(case)
    assert "23|45" in question(case)
    assert "ARC solver suggests: 98|76;" in question(case, task["test"][0]["output"])
    assert parse_grid(grid_text(task["test"][0]["output"]) + ";") == [[9, 8], [7, 6]]
    assert parse_grid("98|7;") is None
    assert parse_grid("98|76; extra") is None


def test_arc_representation_preserves_pilot_pooling_and_uses_other_families_for_shuffles():
    import torch

    from atlas.glass.arc_graft_data import Case
    from atlas.glass.arc_representation import native_task, pooled, shuffled_cases

    task = {"train": [], "test": [{"input": [[3]], "output": [[7]]}]}
    a = Case("a:0", "a", "screened", task)
    b = Case("b:0", "b", "screened", task)
    assert native_task(a)["test"] == [{"input": [[3]]}]
    assert native_task(a, [[4]])["test"] == [{"input": [[3]], "output": [[4]]}]
    assert shuffled_cases([a, b]) == {a.id: b.id, b.id: a.id}
    slots = torch.tensor([[[2.0], [6.0]], [[1.0], [3.0]]], dtype=torch.bfloat16)
    torch.testing.assert_close(pooled(slots), torch.tensor([[5.0], [2.5]]))


def test_arc_aligned_readout_uses_the_previous_native_position_before_each_color():
    import torch

    from atlas.glass.arc_graft_data import Case
    from atlas.glass.arc_representation import emitted_cell_states

    case = Case("example", "example", "screened", {})
    vectors = torch.eye(6)
    cache = {
        "generated": {case.id: vectors[None, 1:]},
        "trained": {case.id: (vectors[None, :1], 0)},
    }
    answers = {case.id: [[7, 5], [3, 1]]}
    before, _ = emitted_cell_states(cache, answers, case, loop=0, before=True)
    after, _ = emitted_cell_states(cache, answers, case, loop=0, before=False)
    torch.testing.assert_close(before, vectors[[0, 1, 3, 4]])
    torch.testing.assert_close(after, vectors[[1, 2, 4, 5]])


def test_arc_oracle_shape_constraint_forces_syntax_but_leaves_all_colors_legal():
    from types import SimpleNamespace

    import torch

    from atlas.glass.arc_oracle_v2 import ShapeConstraint, read_grid

    alphabet = {str(i): i for i in range(10)} | {"|": 10, ";": 11}
    tok = SimpleNamespace(encode=lambda text, **_: [alphabet[text]])
    decoder = SimpleNamespace(device=torch.device("cpu"), eos_id=12, tok=tok)
    constraint = ShapeConstraint([(2, 2), (2, 1)], 3, decoder)
    scores = torch.arange(26, dtype=torch.float).reshape(2, 13)
    first = constraint(torch.zeros(2, 3, dtype=torch.long), scores)
    torch.testing.assert_close(first[:, :10], scores[:, :10])
    assert not torch.isfinite(first[:, 10:]).any()
    second = constraint(torch.zeros(2, 4, dtype=torch.long), scores)
    assert torch.isfinite(second[0, :10]).all()
    assert torch.where(torch.isfinite(second[1]))[0].tolist() == [10]
    assert read_grid("[[0,1],[2,3]]", json_format=True) == [[0, 1], [2, 3]]
    assert read_grid("[[true]]", json_format=True) is None


def test_arc_phase_cache_maps_physical_blocks_and_preserves_the_coda():
    from atlas.glass.arc_recurrence_phase import cache_route

    shallow = [0, 1, 2, 3]
    deep = [0, 1, 2, 1, 2, 3]
    assert cache_route(deep, shallow) == [0, 1, 2, 5]
    assert cache_route(shallow, deep) == [0, 1, 2, 1, 2, 3]
    assert cache_route(deep, deep) == list(range(len(deep)))


def test_dynamic_graft_refresh_counts_only_colors_and_scores_recovery_suffix():
    import torch

    from atlas.glass.arc_dynamic_graft import (
        events,
        refresh_indices,
        scores_for,
        unpack_colors,
    )
    from atlas.glass.arc_graft_data import Case

    assert refresh_indices(events((2, 3))) == [0, 0, 0, 0, 5, 5]
    tokens = [torch.tensor([4, 7]), torch.tensor([8, 0]), torch.tensor([7, 0])]
    assert unpack_colors(tokens, [(1, 3), (1, 1)]) == [[[4, 8, 7]], [[7]]]
    case = Case("one", "one", "fixture", {"test": [{"output": [[4, 8, 7]]}]})
    row = scores_for([case], [[[0, 8, 7]]], recovery=True)[0]
    assert row["first_error"] and row["exact"] and row["cell_correct"] == 2
    assert not scores_for([case], [[[0, 8]]], recovery=True)[0]["exact"]


def test_delegation_prompts_place_the_native_grid_as_framed():
    from atlas.glass.arc_dynamic_graft import recipient_prompt
    from atlas.glass.arc_graft_data import Case

    task = {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[3]], "output": [[4]]}]}
    case = Case("one", "one", "fixture", task)
    grid = [[4, 5]]
    tool = recipient_prompt("tool", case, (1, 2), grid)
    answer = recipient_prompt("tool-answer", case, (1, 2), grid)
    copy = recipient_prompt("copy", case, (1, 2), grid)
    plain = recipient_prompt("frozen", case, (1, 2), grid)
    assert tool.index("suggests: 45;") < tool.index("Input: 3")
    assert answer.index("Input: 3") < answer.index("is: 45;")
    assert "Input: 1" not in copy and "Grid: 45;" in copy
    assert "45" not in plain
    assert all(p.endswith("Output dimensions: 1 rows, 2 columns.\nOutput:") for p in (tool, answer, copy, plain))


def test_operation_code_split_is_by_task_and_never_shows_the_query():
    from atlas.glass.arc_operation_code import items, split

    rows = items()
    train, held = split(rows)
    assert {r[0] for r in train}.isdisjoint({r[0] for r in held})
    for _task, demos, query in rows[:50]:
        assert query not in demos and len(demos) >= 2

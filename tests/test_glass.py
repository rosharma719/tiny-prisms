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

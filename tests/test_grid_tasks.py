import pytest

from reasoning_tasks.generator import HELD_OUT_PAIRS, SPLITS, generate_tasks, programs_for_split
from reasoning_tasks.grammar import Program, Selector


def test_grid_execution_uses_clockwise_rotation_then_shift_and_isolation():
    grid = ((2, 0, 0, 0, 0), (2, 2, 0, 0, 0), (0, 0, 0, 4, 0), (0, 0, 0, 4, 0))
    program = Program.from_steps(["select_largest", "rotate_clockwise", "shift_right", "recolor_next", "isolate"])
    assert program.execute(grid) == ((0, 3, 3, 0, 0), (0, 3, 0, 0, 0), (0, 0, 0, 0, 0), (0, 0, 0, 0, 0))


def test_out_of_distribution_programs_are_held_out_from_training():
    train_programs = set(programs_for_split("train"))
    assert train_programs == set(programs_for_split("iid"))
    for split in ("composition", "depth", "operation"):
        assert train_programs.isdisjoint(programs_for_split(split))
    for split in SPLITS:
        for program in programs_for_split(split):
            combo = any((program.selector, op) in HELD_OUT_PAIRS for op in program.transforms)
            assert combo == (split == "composition")
            assert (len(program.steps) >= 5) == (split == "depth")
            assert (program.selector is Selector.TOPMOST) == (split == "operation")


@pytest.mark.parametrize("split", SPLITS)
def test_task_views_are_reproducible_and_consistent(split):
    tasks = list(generate_tasks(split, count=24, seed=41))
    assert tasks == list(generate_tasks(split, count=24, seed=41))
    assert len({task.identifier for task in tasks}) == 24
    for task in tasks:
        samples = (*task.demonstrations, task.query)
        assert len({grid for grid, _ in samples}) == 4
        for grid, target in samples:
            assert task.program.execute(grid) == target
            assert (len(grid) > 10) == (split == "size")
        execution = task.record("execution")
        induction = task.record("induction")
        assert set(induction["input"]) == {"grid", "demonstrations"}
        assert set(execution["input"]) == {"grid", "program"}
        assert induction["id"] == execution["id"]
        assert induction["target"] == execution["target"]
        assert isinstance(induction["target"], dict) == (split == "representation")
        if split == "representation":
            height, width = induction["target"]["shape"]
            rows = [[0] * width for _ in range(height)]
            for row, col, value in induction["target"]["cells"]:
                rows[row][col] = value
            assert tuple(map(tuple, rows)) == task.query[1]
        if split == "operation":
            grid, _ = task.demonstrations[0]
            selected = task.program.trace(grid)[0]
            assert all(selected != Program(selector, ()).trace(grid)[0]
                       for selector in (Selector.LARGEST, Selector.SMALLEST))

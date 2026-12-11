"""Generate reproducible grid tasks with independently controlled evaluation shifts."""

from dataclasses import dataclass
from functools import cache
from itertools import permutations, product
from random import Random
from typing import Iterator

from .grammar import COLOR_COUNT, NEIGHBORS, Cell, Grid, Program, Selector, Transform


SPLITS = ("train", "iid", "composition", "depth", "size", "representation", "operation")
HELD_OUT_PAIRS = frozenset({
    (Selector.LARGEST, Transform.ROTATE),
    (Selector.SMALLEST, Transform.REFLECT),
})


@cache
def programs_for_split(split: str) -> tuple[Program, ...]:
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    lengths = (3, 4) if split == "depth" else (1, 2)
    selectors = (Selector.TOPMOST,) if split == "operation" else (Selector.LARGEST, Selector.SMALLEST)
    return tuple(
        Program(selector, transforms)
        for selector in selectors
        for length in lengths
        for transforms in permutations(Transform, length)
        if any((selector, step) in HELD_OUT_PAIRS for step in transforms) == (split == "composition")
    )


def polyomino(rng: Random, area: int) -> frozenset[Cell]:
    cells = {(1, 1)}
    while len(cells) < area:
        candidates = {
            (row + dr, col + dc)
            for row, col in cells
            for dr, dc in NEIGHBORS
            if 0 <= row + dr < 3 and 0 <= col + dc < 3
        }
        cells.add(rng.choice(sorted(candidates - cells)))
    top = min(row for row, _ in cells)
    left = min(col for _, col in cells)
    return frozenset((row - top, col - left) for row, col in cells)


def scene(rng: Random, side: int) -> Grid | None:
    count = rng.choice((3, 4))
    areas = rng.sample(range(2, 7), count)
    colors = rng.sample(range(1, COLOR_COUNT + 1), count)
    occupied = set()
    rows = [[0] * side for _ in range(side)]
    for area, color in zip(areas, colors):
        shape = polyomino(rng, area)
        # Leave room to rotate within a 3x3 box and then shift one cell.
        offsets = list(product(range(side - 3), repeat=2))
        rng.shuffle(offsets)
        for top, left in offsets:
            cells = {(row + top, col + left) for row, col in shape}
            if cells.isdisjoint(occupied):
                for row, col in cells:
                    rows[row][col] = color
                occupied.update(cells)
                break
        else:
            return None
    return tuple(map(tuple, rows))


def encode(grid: Grid, sparse: bool) -> Grid | dict:
    if not sparse:
        return grid
    return {
        "shape": (len(grid), len(grid[0])),
        "cells": [
            (row, col, color)
            for row, values in enumerate(grid)
            for col, color in enumerate(values)
            if color
        ],
    }


@dataclass(frozen=True)
class Task:
    identifier: str
    split: str
    program: Program
    demonstrations: tuple[tuple[Grid, Grid], ...]
    query: tuple[Grid, Grid]

    def record(self, mode: str) -> dict:
        sparse = self.split == "representation"
        grid, target = self.query
        inputs = {"grid": encode(grid, sparse)}
        if mode == "execution":
            inputs["program"] = self.program.steps
        elif mode == "induction":
            inputs["demonstrations"] = [
                {"grid": encode(before, sparse), "output": encode(after, sparse)}
                for before, after in self.demonstrations
            ]
        else:
            raise ValueError(f"Unknown mode: {mode}")
        return {"id": self.identifier, "split": self.split, "input": inputs, "target": encode(target, sparse)}


def generate_tasks(split: str, count: int, seed: int, demonstrations: int = 3) -> Iterator[Task]:
    if count < 1 or demonstrations < 1:
        raise ValueError("Task and demonstration counts must be positive")
    programs = programs_for_split(split)
    rng = Random(f"grid-v1:{seed}:{split}")
    sizes = (13, 14, 15) if split == "size" else (8, 9, 10)
    for index in range(count):
        program = rng.choice(programs)
        examples = []
        seen = set()
        for _ in range(512):
            grid = scene(rng, rng.choice(sizes))
            if grid is None or grid in seen:
                continue
            trace = program.trace(grid)
            if any(before == after for before, after in zip(trace, trace[1:])):
                continue
            if split == "operation" and not examples:
                # Show an example where neither training selector gives the answer.
                familiar_objects = [
                    Program(selector, ()).trace(grid)[0]
                    for selector in (Selector.LARGEST, Selector.SMALLEST)
                ]
                if trace[0] in familiar_objects:
                    continue
            seen.add(grid)
            examples.append((grid, trace[-1].render(len(grid), len(grid[0]))))
            if len(examples) == demonstrations + 1:
                identifier = f"grid-v1-d{demonstrations}-{split}-{seed}-{index:06d}"
                yield Task(identifier, split, program, tuple(examples[:-1]), examples[-1])
                break
        else:
            raise RuntimeError(f"Could not generate task {index} for {split} with seed {seed}")

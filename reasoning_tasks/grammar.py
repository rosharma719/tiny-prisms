"""Typed grid programs: select an object, transform it, and render it alone."""

from dataclasses import dataclass
from enum import Enum


Cell = tuple[int, int]
Grid = tuple[tuple[int, ...], ...]
NEIGHBORS = ((-1, 0), (0, -1), (0, 1), (1, 0))
COLOR_COUNT = 9


def spatial_cell(operation, row, col, height, width):
    """Transform a cell in its bounding rectangle using local coordinates."""
    if operation is Transform.ROTATE:
        return col, height - 1 - row
    if operation is Transform.REFLECT:
        return row, width - 1 - col
    raise ValueError(f"Expected a spatial rotation or reflection, got {operation}")


class Selector(str, Enum):
    LARGEST = "select_largest"
    SMALLEST = "select_smallest"
    TOPMOST = "select_topmost"


class Transform(str, Enum):
    ROTATE = "rotate_clockwise"
    REFLECT = "reflect_horizontal"
    RECOLOR = "recolor_next"
    RIGHT = "shift_right"
    DOWN = "shift_down"


@dataclass(frozen=True)
class GridObject:
    cells: frozenset[Cell]
    color: int

    def transform(self, operation: Transform) -> "GridObject":
        if operation is Transform.RECOLOR:
            return GridObject(self.cells, self.color % COLOR_COUNT + 1)

        if operation is Transform.RIGHT:
            return GridObject(frozenset((row, col + 1) for row, col in self.cells), self.color)

        if operation is Transform.DOWN:
            return GridObject(frozenset((row + 1, col) for row, col in self.cells), self.color)

        top = min(row for row, _ in self.cells)
        left = min(col for _, col in self.cells)

        height = max(row for row, _ in self.cells) - top + 1
        width = max(col for _, col in self.cells) - left + 1
        local = (spatial_cell(operation, row - top, col - left, height, width) for row, col in self.cells)
        cells = frozenset((top + row, left + col) for row, col in local)

        return GridObject(cells, self.color)

    def render(self, height: int, width: int) -> Grid:
        rows = [[0] * width for _ in range(height)]
        for row, col in self.cells:
            if not (0 <= row < height and 0 <= col < width):
                raise ValueError("Transformed object falls outside the grid")
            rows[row][col] = self.color
        return tuple(map(tuple, rows))


def connected_objects(grid: Grid) -> tuple[GridObject, ...]:
    remaining = {
        (row, col)
        for row, values in enumerate(grid)
        for col, color in enumerate(values)
        if color
    }
    objects = []
    while remaining:
        start = min(remaining)
        color = grid[start[0]][start[1]]
        remaining.remove(start)
        cells = {start}
        frontier = [start]
        while frontier:
            row, col = frontier.pop()
            for dr, dc in NEIGHBORS:
                neighbor = (row + dr, col + dc)
                if neighbor in remaining and grid[neighbor[0]][neighbor[1]] == color:
                    remaining.remove(neighbor)
                    cells.add(neighbor)
                    frontier.append(neighbor)
        objects.append(GridObject(frozenset(cells), color))
    return tuple(objects)


@dataclass(frozen=True)
class Program:
    selector: Selector
    transforms: tuple[Transform, ...]

    @property
    def steps(self) -> tuple[str, ...]:
        return (self.selector.value, *(operation.value for operation in self.transforms), "isolate")

    @classmethod
    def from_steps(cls, steps: list[str] | tuple[str, ...]) -> "Program":
        if len(steps) < 2 or steps[-1] != "isolate":
            raise ValueError("A program must start with a selector and end with isolate")
        return cls(Selector(steps[0]), tuple(Transform(step) for step in steps[1:-1]))

    def trace(self, grid: Grid) -> tuple[GridObject, ...]:
        objects = connected_objects(grid)
        if not objects:
            raise ValueError("A program requires at least one object")

        if self.selector is Selector.LARGEST:
            selected = min(objects, key=lambda obj: (-len(obj.cells), min(obj.cells)))
        elif self.selector is Selector.SMALLEST:
            selected = min(objects, key=lambda obj: (len(obj.cells), min(obj.cells)))
        elif self.selector is Selector.TOPMOST:
            selected = min(objects, key=lambda obj: min(obj.cells))
        else:
            raise ValueError(f"Unknown selector: {self.selector}")

        trace = [selected]
        for operation in self.transforms:
            trace.append(trace[-1].transform(operation))
        return tuple(trace)

    def execute(self, grid: Grid) -> Grid:
        return self.trace(grid)[-1].render(len(grid), len(grid[0]))

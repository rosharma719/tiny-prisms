"""The Cold Attention CLRS-30 zoo, loaded as PyTorch-style state dicts.

The release is JAX: dense kernels are stored (in, out) and names use slashes. Theta was trained
on PyTorch state dicts, so each kernel is transposed to (out, in) and renamed with dots, with a
bias attached to its kernel when the release names it `b<kernel>`. Embedding tables (C, E, R)
keep their layout.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file

ZOO = Path("runs/census/cold-attention")
REVISION = "96c91192b7069b630257559a69b9b4660ab2a0d7"
BLOCKS = ("census", "compare_first", "pair_numbers", "cold")
TABLES = {"C", "E", "R"}

# The CLRS-30 paper's own algorithm categories (Velickovic et al., 2022, Table 1).
CATEGORY = {
    **dict.fromkeys(("insertion_sort", "bubble_sort", "heapsort", "quicksort"), "sorting"),
    **dict.fromkeys(("minimum", "binary_search", "quickselect"), "searching"),
    "find_maximum_subarray_kadane": "divide_and_conquer",
    **dict.fromkeys(("activity_selector", "task_scheduling"), "greedy"),
    **dict.fromkeys(("matrix_chain_order", "lcs_length", "optimal_bst"), "dynamic_programming"),
    **dict.fromkeys(
        (
            "dfs", "bfs", "topological_sort", "articulation_points", "bridges",
            "strongly_connected_components", "mst_kruskal", "mst_prim", "bellman_ford",
            "dijkstra", "dag_shortest_paths", "floyd_warshall",
        ),
        "graphs",
    ),
    **dict.fromkeys(("naive_string_matcher", "kmp_matcher"), "strings"),
    **dict.fromkeys(("segments_intersect", "graham_scan", "jarvis_march"), "geometry"),
}


@dataclass
class Net:
    block: str
    task: str
    seed: int
    score: float
    state: dict  # torch-style name -> float32 tensor
    core: list  # names of the shared looped block's tensors

    @property
    def name(self):
        return f"{self.block}/{self.task}/seed{self.seed}"


def torch_name(key, siblings):
    parts = key.split("/")
    last, prefix = parts[-1], [("block" if p == "blk" else p) for p in parts[:-1]]
    path = ".".join(prefix)
    join = (lambda leaf: f"{path}.{leaf}") if path else (lambda leaf: leaf)  # noqa: E731
    if len(last) > 1 and last[0] == "b" and last[1:] in siblings:
        return join(f"{last[1:]}.bias"), False
    if last in TABLES:
        return join(f"{last}_embedding.weight"), False
    return join(f"{last}.weight"), True


def convert(arrays):
    groups = {}
    for key in arrays:
        groups.setdefault(key.rsplit("/", 1)[0] if "/" in key else "", set()).add(key.split("/")[-1])
    state = {}
    for key, value in arrays.items():
        group = key.rsplit("/", 1)[0] if "/" in key else ""
        name, kernel = torch_name(key, groups[group])
        tensor = torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32))
        if kernel and tensor.dim() == 2:
            tensor = tensor.T.contiguous()
        state[name] = tensor
    return state


def load(blocks=BLOCKS):
    nets = []
    for block in blocks:
        for folder in sorted((ZOO / block).glob("*/seed*")):
            config = json.loads((folder / "config.json").read_text())
            state = convert(load_file(folder / "model.safetensors"))
            nets.append(
                Net(
                    block=block,
                    task=config["task"],
                    seed=config["train"]["seed"],
                    score=config["scores"]["test"],
                    state=state,
                    core=sorted(k for k in state if k.startswith("block.")),
                )
            )
    return nets


def shared_core(nets):
    """Core tensor names present, with the same shape, in every given network."""
    names = set(nets[0].core)
    for n in nets[1:]:
        names &= set(n.core)
    shapes = {k: nets[0].state[k].shape for k in names}
    return sorted(k for k in names if all(n.state[k].shape == shapes[k] for n in nets))

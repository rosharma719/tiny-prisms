"""Compile every InterpBench case's RASP program with Tracr and describe its full computation graph.

Complements atlas/computejepa/inventory_from_source.py, whose static pass cannot see inside library helpers.
Each case compiles in its own process with a timeout. Recorded per case: whether it compiles, the compiled
transformer's layers, residual width and parameter count, the RASP primitives in the whole graph, and the longest
chain of primitive operations (a proxy for how many stages the computation has). Relational: the graph contains a
Select (information moves between positions); a single-position lookup has none.

    PYTHONPATH=<interpbench>/stub <interpbench>/env/bin/python -m atlas.interpbench.compile_check
"""

import json
import subprocess
import sys
from pathlib import Path

IB = Path.home() / "Desktop/Code/new-ml-ideas/runs/interpbench"
KINDS = ("Map", "SequenceMap", "LinearSequenceMap", "Select", "Aggregate", "SelectorWidth", "Full", "ConstantSOp")


def one(case_id):
    import importlib
    import time

    import networkx as nx

    module = importlib.import_module(f"circuits_benchmark.benchmark.cases.case_{case_id}")
    cls = next(getattr(module, n) for n in dir(module) if n.lower() == f"case{case_id}".lower())
    task = cls()
    started = time.perf_counter()
    out = task.get_tracr_output()
    graph = out.graph
    kinds = {}
    for _, data in graph.nodes(data=True):
        expr = data.get("EXPR")
        if expr is None:
            continue
        kind = type(expr).__name__
        kinds[kind] = kinds.get(kind, 0) + 1
    ops = [n for n, data in graph.nodes(data=True) if type(data.get("EXPR")).__name__ in KINDS[:6]]
    depth = 0
    if ops:
        sub = graph.subgraph(ops)
        depth = nx.dag_longest_path_length(sub) + 1 if nx.is_directed_acyclic_graph(sub) else None
    model = out.model
    params = sum(int(v.size) for layer in model.params.values() for v in layer.values())
    return {"compiles": True, "seconds": time.perf_counter() - started, "kinds": kinds, "chain": depth,
            "compiled_layers": getattr(model.model_config, "num_layers", None),
            "compiled_width": len(model.residual_labels) if getattr(model, "residual_labels", None) else None,
            "compiled_params": params, "trivial": bool(task.is_trivial()) if hasattr(task, "is_trivial") else None}


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--one":
        print(json.dumps(one(sys.argv[2])))
        return
    cases = sorted(p.name for p in (IB / "hf").iterdir() if p.is_dir() and not p.name.startswith(".") and p.name[0].isdigit())
    out = IB / "inventory" / "compile.json"
    report = json.loads(out.read_text()) if out.exists() else {}
    for cid in cases:
        if cid in report:
            continue
        try:
            r = subprocess.run([sys.executable, "-m", "atlas.interpbench.compile_check", "--one", cid],
                               capture_output=True, text=True, timeout=300)
            last = [l for l in r.stdout.splitlines() if l.startswith("{")]
            report[cid] = json.loads(last[-1]) if last else {"compiles": False, "error": r.stderr.strip().splitlines()[-1:]}
        except subprocess.TimeoutExpired:
            report[cid] = {"compiles": False, "error": "timeout 300 s"}
        out.write_text(json.dumps(report, indent=1))
        print(cid, json.dumps(report[cid])[:200], flush=True)


if __name__ == "__main__":
    main()

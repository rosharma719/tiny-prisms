"""Build the full InterpBench inventory from local copies (run on the Mac).

This sandbox cannot reach Hugging Face, so this script was written without the
real files and is untested against them. It needs:
  --cases-dir   the `circuits_benchmark/benchmark/cases` folder of a clone of the
                InterpBench code repository
  --hf-dir      a local snapshot of the Hugging Face repo cybershiptrooper/InterpBench
                (for example `huggingface-cli download cybershiptrooper/InterpBench --local-dir ...`)

For every case it records which SIIT files exist and their sizes, and counts
RASP primitives in the case's source with a static AST pass (no Tracr import):
Map, SequenceMap, LinearSequenceMap, Select, Aggregate, SelectorWidth,
numerical/categorical annotations, Comparison types, and calls to library
helpers (make_*). Compiled Tracr weights are not on Hugging Face; whether a
case compiles has to be checked separately with Tracr installed.

Output: a JSON list and a markdown table, consumed by `splits.py`.
"""
from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path

PRIMS = {"Map", "SequenceMap", "LinearSequenceMap", "Select", "Aggregate", "SelectorWidth",
         "numerical", "categorical", "Full", "ConstantSOp"}
SIIT_FILES = ("ll_model.pth", "ll_model_cfg.pkl", "edges.pkl", "meta.json")


def parse_source(path: Path) -> dict:
    tree = ast.parse(path.read_text())
    prims, helpers, comparisons = Counter(), Counter(), Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
            if name in PRIMS:
                prims[name] += 1
            elif name and name.startswith("make_"):
                helpers[name] += 1
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute) and node.value.attr == "Comparison":
            comparisons[node.attr] += 1
    return dict(primitives=dict(prims), helpers=dict(helpers), comparisons=dict(comparisons))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases-dir", type=Path, required=True)
    ap.add_argument("--hf-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("runs/computejepa/interpbench_inventory.json"))
    a = ap.parse_args()
    meta = {}
    mfile = a.hf_dir / "benchmark_metadata.json"
    if mfile.exists():
        for c in json.loads(mfile.read_text()).get("cases", []):
            meta[str(c.get("case_id"))] = c
    rows = []
    case_ids = sorted({p.name for p in a.hf_dir.iterdir() if p.is_dir() and not p.name.startswith(".")} | set(meta))
    for cid in case_ids:
        d = a.hf_dir / cid
        files = {f: (d / f).stat().st_size for f in SIIT_FILES if (d / f).exists()}
        src = next(iter(a.cases_dir.glob(f"case_{cid}.py")), None) or next(iter(a.cases_dir.glob(f"case_{cid}*.py")), None)
        row = dict(case_id=cid, task=meta.get(cid, {}).get("task_description"),
                   siit_files=files, siit_complete=len(files) == len(SIIT_FILES),
                   source=str(src) if src else None)
        if src:
            row.update(parse_source(src))
        rows.append(row)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=2))
    with open(a.out.with_suffix(".md"), "w") as f:
        f.write("| case | task | SIIT files | RASP primitives | helpers |\n|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['case_id']} | {r['task'] or ''} | {'yes' if r['siit_complete'] else 'partial' if r['siit_files'] else 'no'} | "
                    f"{', '.join(f'{k}×{v}' for k, v in sorted(r.get('primitives', {}).items()))} | "
                    f"{', '.join(sorted(r.get('helpers', {})))} |\n")
    print(f"{len(rows)} cases, {sum(r['siit_complete'] for r in rows)} with all SIIT files, "
          f"{sum(bool(r['source']) for r in rows)} with RASP source")


if __name__ == "__main__":
    main()

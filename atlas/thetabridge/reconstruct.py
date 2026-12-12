"""Feasibility check (ITERATION_2_PLAN.md, section 1c): can the released Theta-200M encode and
reconstruct Stage 9 graph reasoners, and does reconstruction preserve their capabilities?

Not a confirmatory test. Scores use the validation suite only; the held-out test suite is untouched.

    runs/emergence/theta-env/bin/python -m atlas.thetabridge.reconstruct
"""

import argparse
from pathlib import Path
from time import perf_counter, process_time

import torch
from theta import WeightSpacePipeline

from ..stage2.common import write_results
from ..stage9.extended import EXAMPLES, local_algebra
from ..stage9.model import Reasoner
from ..stage9.train import score, suite
from .lape import THETA, THETA_REVISION, lape_for, load

CHECKPOINTS = Path("runs/stage9_extended/checkpoints")
OUTPUT = Path("runs/theta_feasibility")
SELECTION = [  # (run, step, phase)
    *[("extended-w48-s0", step, phase) for step, phase in (
        (4344, "before"), (8731, "onset"), (12378, "algebra"), (17548, "during"),
        (24878, "during"), (35269, "after"), (50000, "final"))],
    ("extended-w48-s1", 50000, "final"), ("extended-w48-s2", 50000, "final"),
    ("extended-w16-s0", 50000, "final-failed"), ("extended-w16-s1", 50000, "final-partial"),
    ("extended-w16-s2", 50000, "final-partial"),
]


def capabilities(model, validation):
    cells = score(model, validation, "C")
    return {"worst_paired": min(r["paired_accuracy"] for r in cells),
            "worst_verdict": min(r["verdict_accuracy"] for r in cells),
            "local_algebra": local_algebra(model, validation)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    pipe = WeightSpacePipeline.from_pretrained(THETA, revision=THETA_REVISION, local_files_only=True)
    table = load("stage9")
    validation = suite(92200, EXAMPLES)
    rows = []
    for run, step, phase in SELECTION:
        width = int(run.split("-w")[1].split("-")[0])
        model = Reasoner(width)
        model.load_state_dict(torch.load(CHECKPOINTS / run / f"step{step:06d}.pt", weights_only=True)["model"])
        model.eval()
        lape = lape_for(model, table)
        cpu, wall = process_time(), perf_counter()
        encoded = pipe.encode(model, lape=lape)
        encode_wall = perf_counter() - wall
        decoded = pipe.decode(encoded, lape=lape)
        total_wall, total_cpu = perf_counter() - wall, process_time() - cpu
        original = {k: v.float() for k, v in model.state_dict().items()}
        rebuilt = Reasoner(width)
        rebuilt.load_state_dict({k: v.to(original[k].dtype) for k, v in decoded.state_dict.items()})
        rebuilt.eval()
        flat = torch.cat([v.flatten() for v in original.values()])
        flat_new = torch.cat([decoded.state_dict[k].float().flatten() for k in original])
        before, after = capabilities(model, validation), capabilities(rebuilt, validation)
        row = {"run": run, "width": width, "step": step, "phase": phase,
               "parameters": flat.numel(), "encode_wall_s": encode_wall, "roundtrip_wall_s": total_wall,
               "roundtrip_cpu_s": total_cpu,
               "relative_error": ((flat_new - flat).norm() / flat.norm()).item(),
               "cosine": torch.nn.functional.cosine_similarity(flat_new, flat, dim=0).item(),
               **{f"original_{k}": v for k, v in before.items()},
               **{f"reconstructed_{k}": v for k, v in after.items()}}
        for key in original:
            row[f"relerr/{key}"] = ((decoded.state_dict[key].float() - original[key]).norm()
                                    / original[key].norm().clamp_min(1e-12)).item()
        rows.append(row)
        print(f"{run}@{step} ({phase}): relerr {row['relative_error']:.3f} cos {row['cosine']:.3f} | paired "
              f"{before['worst_paired']:.1%} -> {after['worst_paired']:.1%} | algebra {before['local_algebra']:.1%} "
              f"-> {after['local_algebra']:.1%} | {total_wall:.1f}s wall", flush=True)
        write_results(OUTPUT / "reconstruction.parquet", rows)


if __name__ == "__main__":
    main()

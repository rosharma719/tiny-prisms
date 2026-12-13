"""Extended Stage 9 diagnostic: training duration versus weight decay on raw-equation proofs.

Preregistered in experiments/02-learning-dynamics/preregistration.md (section 1).
Each run trains the unassisted graph reasoner on task C (raw equations), keeps
validation traces on a fixed grid, and saves model plus optimizer
state at logarithmically spaced steps. The checkpoint with the best worst-cell validation paired
accuracy is scored once on the Stage 9 confirmation test suite.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from ..stage2.common import cpu_setup, write_results
from .model import Reasoner, matmul_flops
from .tasks import PRIME, take
from .train import TARGET, score, suite, train_data, train_loss


OUTPUT = Path("runs/stage9_extended")
RATE = 0.003  # Stage 9 validation-selected rate for widths 16 and 48
BATCH = 32
EXAMPLES = 128
CONDITIONS = {
    # name: (updates, AdamW weight decay). 0.01 is the PyTorch default used in Stage 9.
    "reproduce": (1_100, 0.01),
    "extended": (50_000, 0.01),
    "decay0.1": (50_000, 0.1),
    "decay1.0": (50_000, 1.0),
}
SEEDS = (0, 1, 2)
LOG_CHECKPOINTS = 32
RUN_LIMIT_SECONDS = 1_800  # per-run CPU guard; the whole diagnostic is capped at 6 core-hours


def eval_steps(updates):
    grid = set(range(100, min(updates, 2_000) + 1, 100)) | set(range(2_500, updates + 1, 500))
    return sorted(grid | set(checkpoint_steps(updates)) | {updates})


def checkpoint_steps(updates):
    return sorted({int(round(x)) for x in np.logspace(0, np.log10(updates), LOG_CHECKPOINTS)} | {updates})


@torch.inference_mode()
def local_algebra(model, cases):
    """Exact witness-set accuracy at nodes one present edge from the source.

    The reachable set at such a node is exactly the solution of that edge's equation, so this
    measures the single-equation algebra the proof model has learned internally.
    """
    model.eval()
    correct = total = 0
    for batch in cases.values():
        for selected in torch.arange(len(batch.goal)).split(64):
            part = take(batch, selected)
            predicted = model.prove(part) > 0
            src, dst = part.edges.unbind(-1)
            mask = (src == part.source[:, None]) & part.present
            rows = torch.arange(len(part.goal))[:, None].expand_as(dst)
            hits = predicted[rows, dst].eq(part.proof[rows, dst]).all(-1)
            correct += hits[mask].sum().item()
            total += mask.sum().item()
    return correct / max(total, 1)


def layer_norms(model):
    return {f"norm/{name}": p.detach().norm().item() for name, p in model.named_parameters()}


def run(job):
    """Train one run. `job` holds condition, width, seed, rate, decay, updates, output and optional resume."""
    condition, width, seed, output = job["condition"], job["width"], job["seed"], job["output"]
    rate, decay, updates = job["rate"], job["decay"], job["updates"]
    cpu_setup()
    validation = suite(92200, EXAMPLES)
    test = suite(92500, EXAMPLES)
    torch.manual_seed(92100 + seed)
    model = Reasoner(width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=decay)
    name = f"{condition}-w{width}-s{seed}"
    folder = output / "checkpoints" / name
    folder.mkdir(parents=True, exist_ok=True)
    evals, saves = set(eval_steps(updates)), set(checkpoint_steps(updates))
    if job.get("checkpoint_every"):
        grid = set(range(job["checkpoint_every"], updates + 1, job["checkpoint_every"]))
        saves |= grid
        evals |= grid
    rows, losses, flops = [], [], 0
    best, best_step, best_state = -1.0, 0, None
    start = 1
    if job.get("resume"):
        # Training data is a deterministic function of (seed, step) and the model has no stochastic
        # layers, so restoring model and optimizer state continues the original run exactly.
        state = torch.load(job["resume"], weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        for group in optimizer.param_groups:
            assert group["lr"] == rate and group["weight_decay"] == decay, "resume settings differ"
        start = state["step"]  # re-evaluate the restored state first; selection covers steps from here on
        flops = job["resume_flops"]
        evals.add(start)
    cpu0, wall0 = process_time(), perf_counter()
    status = "complete"
    for step in range(start, updates + 1):
        if job.get("resume") and step == start:
            pass  # restored state: evaluate without another update
        else:
            model.train()
            data = train_data("C", step, seed, BATCH)
            optimizer.zero_grad(set_to_none=True)
            loss = train_loss(model, data, "C")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            flops += 3 * matmul_flops(model, "C", len(data.goal), data.edges.shape[1])
        if step in saves:
            torch.save({"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict()},
                       folder / f"step{step:06d}.pt")
        if step not in evals:
            continue
        cells = score(model, validation, "C")
        worst = min(row["paired_accuracy"] for row in cells)
        row = {"condition": condition, "width": width, "seed": seed, "rate": rate, "decay": decay, "step": step,
               "set": "validation", "train_loss": float(np.mean(losses)) if losses else None, "worst_paired": worst,
               "worst_exact": min(r["accuracy"] for r in cells),
               "worst_verdict": min(r["verdict_accuracy"] for r in cells),
               "local_algebra": local_algebra(model, validation), "estimated_flops": flops,
               "cpu_seconds": process_time() - cpu0, **layer_norms(model)}
        row["total_norm"] = float(np.sqrt(sum(v ** 2 for k, v in row.items() if k.startswith("norm/"))))
        rows.append(row)
        losses = []
        if worst > best:
            best, best_step = worst, step
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if process_time() - cpu0 > RUN_LIMIT_SECONDS:
            status = "cpu_limit"
            break
    model.load_state_dict(best_state)
    cells = score(model, test, "C")
    worst = min(r["paired_accuracy"] for r in cells)
    rows.append({"condition": condition, "width": width, "seed": seed, "rate": rate, "decay": decay,
                 "step": best_step, "set": "test", "resumed": bool(job.get("resume")),
                 "worst_paired": worst, "worst_exact": min(r["accuracy"] for r in cells),
                 "worst_verdict": min(r["verdict_accuracy"] for r in cells),
                 "local_algebra": local_algebra(model, test), "cpu_seconds": process_time() - cpu0,
                 "status": status, "passed": worst >= TARGET})
    for r in cells:
        rows.append({"condition": condition, "width": width, "seed": seed, "rate": rate, "decay": decay,
                     "step": best_step, "set": "test_cell", "depth": r["depth"], "intervention": r["intervention"],
                     "worst_paired": r["paired_accuracy"], "worst_exact": r["accuracy"],
                     "worst_verdict": r["verdict_accuracy"]})
    if job.get("quiet"):  # confirmation data for a frozen analysis: report cost only
        print(f"{name}: {process_time() - cpu0:.0f} CPU s, {status}", flush=True)
    else:
        print(f"{name}: test worst paired {worst:.1%} (val {best:.1%} @ {best_step}), "
              f"{process_time() - cpu0:.0f} CPU s, {perf_counter() - wall0:.0f} wall s, {status}", flush=True)
    return rows


def save(path, rows):
    """Write rows with the union of their keys (the shared writer infers columns from the first row only)."""
    keys = list(dict.fromkeys(key for row in rows for key in row))
    write_results(path, [{key: row.get(key) for key in keys} for row in rows])


def resume_point(output, condition, width, seed):
    """Final saved state and FLOPs of an earlier run, for continuing it to a longer horizon."""
    import pyarrow.parquet as pq
    path = max((output / "checkpoints" / f"{condition}-w{width}-s{seed}").glob("step*.pt"))
    step = torch.load(path, weights_only=True)["step"]
    flops = None
    for table in output.glob("*.parquet"):
        for row in pq.read_table(table).to_pylist():
            if (row.get("condition"), row["width"], row["seed"], row["step"], row["set"]) == (
                    condition, width, seed, step, "validation"):
                flops = row["estimated_flops"]
    assert flops is not None, f"no trace row for {path}"
    return path, flops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--widths", type=int, nargs="+", default=[48])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--rates", type=float, nargs="+", help="Learning-rate sweep (overrides --conditions)")
    parser.add_argument("--updates", type=int, default=100_000, help="Sweep horizon")
    parser.add_argument("--decay", type=float, default=0.01, help="Sweep weight decay")
    parser.add_argument("--resume-from", help="Continue runs of this condition when the rate matches it")
    parser.add_argument("--name", default="sweep", help="Condition name for sweep runs")
    parser.add_argument("--checkpoint-every", type=int, default=0, help="Also save and evaluate on this grid")
    parser.add_argument("--quiet", action="store_true", help="Do not print outcomes (blind confirmation data)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tag", default="width48")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.rates:
        jobs = []
        for rate in args.rates:
            for width in args.widths:
                for seed in args.seeds:
                    job = {"condition": f"{args.name}-lr{rate:g}", "width": width, "seed": seed, "rate": rate,
                           "decay": args.decay, "updates": args.updates, "output": args.output,
                           "checkpoint_every": args.checkpoint_every, "quiet": args.quiet}
                    if args.resume_from and rate == RATE and CONDITIONS[args.resume_from][1] == args.decay:
                        job["resume"], job["resume_flops"] = resume_point(args.output, args.resume_from, width, seed)
                    jobs.append(job)
    else:
        jobs = [{"condition": c, "width": w, "seed": s, "rate": RATE, "decay": CONDITIONS[c][1],
                 "updates": CONDITIONS[c][0], "output": args.output}
                for c in args.conditions for w in args.widths for s in args.seeds]
    jobs.sort(key=lambda j: j.get("resume") is not None)  # full-length runs first
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, jobs):
            rows.extend(result)
            save(args.output / f"{args.tag}.parquet", rows)
    (args.output / f"{args.tag}.json").write_text(json.dumps(
        {"cpu_hours": sum(r["cpu_seconds"] for r in rows if r["set"] == "test") / 3600, "prime": PRIME,
         "jobs": [{k: str(v) for k, v in j.items() if k != "output"} for j in jobs]}, indent=2))


if __name__ == "__main__":
    main()

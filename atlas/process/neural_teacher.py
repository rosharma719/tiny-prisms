"""Compile graph specialists from independently trained MLP teachers in the array lab."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from .experiment import fit, fit_per_program, loss, scores
from .models import ARCHITECTURES, local_transitions, rollout
from .tasks import CELLS, STATES, STEPS, VALUES, Lab


def train_reference(lab, programs, arch, steps, rng):
    """Fit each program independently on procedural transitions from the training input pool."""
    weights = nn.Parameter(torch.randn(len(programs), STEPS, arch.count, generator=rng) * 0.15)
    optimizer = torch.optim.Adam([weights], lr=0.02)
    for _ in range(steps):
        indices = torch.randint(len(lab.train_inputs), (len(programs), 64, STEPS), generator=rng)
        states = STATES[lab.train_inputs[indices]]
        labels = torch.stack([lab.step(op, state) for op, state in zip(
            programs.T, states.unbind(dim=2), strict=True
        )], dim=2)
        optimizer.zero_grad()
        loss(local_transitions(arch.transition, weights, states), labels).backward()
        optimizer.step()
    return weights.detach()


@torch.no_grad()
def observe(architecture, weights, support_inputs, rng, *, intervention_plan=None):
    """Record the teacher's own predictions and responses to edits of its states."""
    predictions = rollout(architecture.transition, weights, support_inputs).argmax(-1)
    before = torch.cat((support_inputs.unsqueeze(2), predictions[:, :, :-1]), dim=2)
    if intervention_plan is None:
        positions = torch.randint(CELLS, (*before.shape[:-1], 1), generator=rng)
        change = torch.randint(1, VALUES, positions.shape, generator=rng)
    else:
        positions, change = intervention_plan
    edited = before.scatter(-1, positions, (before.gather(-1, positions) + change) % VALUES)
    after_edit = local_transitions(architecture.transition, weights, edited).argmax(-1)
    return torch.stack((before, predictions, edited, after_edit), dim=3)


def timed(function, *args, **kwargs):
    start = perf_counter()
    result = function(*args, **kwargs)
    return result, perf_counter() - start


def run(args):
    from .sequential import train_modules

    torch.set_num_threads(1)
    lab = Lab()
    rng = torch.Generator().manual_seed(args.seed + 300_000)
    teacher_arch, recipient_arch = ARCHITECTURES
    pool = lab.panels["heldout_composition"]
    programs = pool[torch.randperm(len(pool), generator=rng)[:args.programs]]
    reference, traces, edits, _ = lab.sample(
        programs, args.shots, 32, rng, evaluation=True
    )

    print("Fitting the symbolic compiler and independently training MLP teachers", flush=True)
    compiler, meta_seconds = timed(fit, lab, "causal", args, args.seed)
    teachers, source_seconds = timed(
        train_reference, lab, programs, teacher_arch, args.source_steps, rng
    )
    support, observe_seconds = timed(observe, teacher_arch, teachers, reference[:, :, 0, 0], rng)
    with torch.no_grad():
        def compile_graph():
            return compiler.weights(compiler.encoder(support, "causal"), 1)

        compiled, compile_seconds = timed(compile_graph)
        source_predictions = rollout(teacher_arch.transition, teachers, traces[:, :, 0]).argmax(-1)
        recipient_predictions = rollout(recipient_arch.transition, compiled, traces[:, :, 0]).argmax(-1)
    print("Fitting graph controls from the neural observations or the symbolic reference", flush=True)
    scratch, scratch_seconds = timed(
        fit_per_program, recipient_arch, support, args.source_steps, False, args.seed, False
    )
    distilled, distilled_seconds = timed(
        fit_per_program, recipient_arch, support, args.source_steps, True, args.seed, False
    )
    causal, causal_seconds = timed(
        fit_per_program, recipient_arch, support, args.source_steps, True, args.seed, False,
        causal=True,
    )
    local_support = support.transpose(1, 2).flatten(0, 1)
    module_rng = torch.Generator().set_state(rng.get_state())
    modules, modular_seconds = timed(train_modules, local_support, args.source_steps, module_rng)
    modules = modules.unflatten(0, (len(programs), STEPS))
    oracle, oracle_seconds = timed(
        train_reference, lab, programs, recipient_arch, args.source_steps, rng
    )
    measured = {
        name: scores(lab, architecture.transition, weights, programs, traces, edits, False)
        for name, architecture, weights in (
            ("independent_mlp_teacher", teacher_arch, teachers),
            ("compiled_graph", recipient_arch, compiled),
            ("graph_from_endpoints", recipient_arch, scratch),
            ("graph_from_traces", recipient_arch, distilled),
            ("graph_from_traces_and_edits", recipient_arch, causal),
            ("graph_independent_modules", recipient_arch, modules),
            ("graph_from_procedural_labels", recipient_arch, oracle),
        )
    }
    equal = (source_predictions[:, :, -1] == recipient_predictions[:, :, -1]).all(-1)
    settings = {key: value for key, value in vars(args).items() if key != "out"}
    return {
        "settings": settings, "programs": programs.tolist(), "measured": measured,
        "teacher_output_agreement": {"correct": int(equal.sum()), "total": equal.numel()},
        "seconds": {
            "meta_training": meta_seconds, "teacher_training": source_seconds,
            "teacher_observation": observe_seconds, "compilation": compile_seconds,
            "graph_from_endpoints": scratch_seconds, "graph_from_traces": distilled_seconds,
            "graph_from_traces_and_edits": causal_seconds,
            "graph_independent_modules": modular_seconds,
            "graph_from_procedural_labels": oracle_seconds,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--source-steps", type=int, default=180)
    parser.add_argument("--programs", type=int, default=24)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--out", type=Path, default=Path("runs/process/neural-teacher.json"))
    parser.set_defaults(shots=12, train_queries=6, batch=24)
    args = parser.parse_args()
    if min(args.steps, args.source_steps, args.programs) < 1:
        parser.error("use positive step and program counts")
    report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(args.out, flush=True)


if __name__ == "__main__":
    main()

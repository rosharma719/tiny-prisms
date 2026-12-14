"""Compare Theta and process reconstruction on identical independently trained teachers."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from .experiment import fit, fit_per_program, scores
from .models import rollout
from .neural_teacher import observe, timed, train_reference
from .tasks import VALUES, Lab
from .teacher_weights import MLP


def teacher_panel(lab, args):
    rng = torch.Generator().manual_seed(args.seed + 510_000)
    populations = (
        ("composition", lab.panels["heldout_composition"], args.programs, False),
        ("unseen_primitive", lab.panels["heldout_compare"], args.programs, False),
        ("identical_traces", lab.pairs, args.pairs, True),
    )
    panel = {}
    start = 0
    for name, pool, count, paired in populations:
        programs = pool[torch.randperm(len(pool), generator=rng)[:count]]
        if paired:
            programs = programs.flatten(0, 1)
        support, trace, interventions, _ = lab.sample(
            programs, args.shots, args.queries, rng, evaluation=True, paired=paired
        )
        stop = start + len(programs)
        panel[name] = (slice(start, stop), programs, support, trace, interventions)
        start = stop
    programs = torch.cat([value[1] for value in panel.values()])
    teachers = train_reference(lab, programs, MLP, args.teacher_steps, rng)
    support = []
    for pick, _, examples, _, _ in panel.values():
        change = (examples[:, :, :, 2] - examples[:, :, :, 0]) % VALUES
        position = change.argmax(dim=-1, keepdim=True)
        plan = (position, change.gather(-1, position))
        support.append(observe(MLP, teachers[pick], examples[:, :, 0, 0], rng,
                               intervention_plan=plan))
    return panel, teachers, torch.cat(support)


def functional_methods(lab, support, args):
    variants = {}
    duration = {}
    for evidence in ("io", "trace", "causal"):
        name = f"process_{evidence}"
        print(f"Fitting {name}", flush=True)
        model, seconds = timed(fit, lab, evidence, args, args.seed)
        with torch.no_grad():
            weights, compile_time = timed(lambda: model.weights(model.encoder(support, evidence), 0))
        variants[name] = weights
        duration[name] = {"training_seconds": seconds, "compilation_seconds": compile_time}
    print("Fitting causal distillation from the same teacher observations", flush=True)
    variants["causal_distillation"], seconds = timed(
        fit_per_program, MLP, support, args.distill_steps, True, args.seed, False, causal=True
    )
    duration["causal_distillation"] = {"seconds": seconds}
    return variants, duration


def metric(match):
    return {"correct": int(match.sum()), "total": match.numel()}


@torch.no_grad()
def measure(lab, weights, teachers, panel):
    result = {}
    for name, (pick, programs, _, trace, interventions) in panel.items():
        params, originals = weights[pick], teachers[pick]
        evaluated = scores(lab, MLP.transition, params, programs, trace, interventions,
                           name == "identical_traces")
        initial = trace[:, :, 0]
        expected = rollout(MLP.transition, originals, initial).argmax(-1)
        predicted = rollout(MLP.transition, params, initial).argmax(-1)
        evaluated["teacher_output_agreement"] = metric(
            (expected[:, :, -1] == predicted[:, :, -1]).all(-1)
        )
        edit = interventions[:, :, 1]
        teacher_edit = rollout(MLP.transition, originals, edit, start=1).argmax(-1)[:, :, -1]
        candidate_edit = rollout(MLP.transition, params, edit, start=1).argmax(-1)[:, :, -1]
        evaluated["teacher_intervention_agreement"] = metric((teacher_edit == candidate_edit).all(-1))
        if name != "identical_traces":
            following = programs.roll(1, dims=0)
            chain = torch.cat((params, params.roll(1, dims=0)), dim=1)
            gold = lab.suffix(following, trace[:, :, -1], start=0)
            final = rollout(MLP.transition, chain, initial).argmax(-1)[:, :, -1]
            evaluated["six_step_chain_exact"] = metric((gold == final).all(-1))
        result[name] = evaluated
    return result


def run(args):
    torch.set_num_threads(args.threads)
    lab = Lab()
    panel, teachers, support = teacher_panel(lab, args)
    variants = {"teacher": teachers}
    if args.phase == "theta":
        from .theta_decoder import timed_theta

        others, details = timed_theta(args.lape, teachers, support, args)
    elif args.phase == "process":
        others, details = functional_methods(lab, support, args)
    else:
        from .matched_comparison import matched_methods

        others, details = matched_methods(lab, teachers, support, args)
    variants.update(others)
    if args.export_dir is not None:
        from .artifact import save_specialist
        from .models import Specialist

        sample = panel["composition"][3][0, :8]
        for name, weights in variants.items():
            save_specialist(Specialist(MLP, weights[0]), args.export_dir / f"{name}.safetensors")
        (args.export_dir / "queries.json").write_text(json.dumps(
            {"inputs": sample[:, 0].tolist(), "reference_outputs": sample[:, -1].tolist()}, indent=2
        ) + "\n")
    paired_pick = panel["identical_traces"][0]
    paired = support[paired_pick]
    natural_match = (paired[::2, :, :, :2] == paired[1::2, :, :, :2]).all(dim=(1, 2, 3, 4))
    settings = {key: value for key, value in vars(args).items() if key not in ("out", "export_dir")}
    return {
        "settings": settings, "details": details,
        "teacher_sha256": sha256(teachers.numpy().tobytes()).hexdigest(),
        "support_sha256": sha256(support.numpy().tobytes()).hexdigest(),
        "programs": {name: values[1].tolist() for name, values in panel.items()},
        "paired_support_natural_match": metric(natural_match),
        "metrics": {key: measure(lab, weights, teachers, panel) for key, weights in variants.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("theta", "process", "matched"))
    parser.add_argument("--programs", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--teacher-steps", type=int, default=180)
    parser.add_argument("--refine-steps", type=int, default=5)
    parser.add_argument("--distill-steps", type=int, default=180)
    parser.add_argument("--latent-lr", type=float, default=0.02)
    parser.add_argument("--lape", default="process-mlp")
    parser.add_argument("--theta-device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--population", type=int, default=144)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--export-dir", type=Path)
    parser.set_defaults(shots=12, train_queries=6, batch=24)
    args = parser.parse_args()
    if (min(args.steps, args.teacher_steps, args.refine_steps, args.distill_steps, args.threads, args.population,
            args.programs, args.pairs, args.queries, args.latent_lr) <= 0 or args.queries > 125):
        parser.error("use positive budgets and at most 125 evaluation queries")
    out = args.out or Path(f"runs/process/weight-comparison-{args.phase}.json")
    report = run(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    main()

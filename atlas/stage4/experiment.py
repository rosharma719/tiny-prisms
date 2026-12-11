"""Concept acquisition, cross-representation transfer and sequential retention."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from safetensors.torch import load_file, load_model
import torch
from torch import nn

from ..stage2.common import cpu_setup, write_results
from ..stage3.tasks import MATCH
from .models import (ADAPTATION_STEPS, WIDTH, ConceptHead, CorrespondenceLift, Encoder, adapt, balanced_loss,
                     encode_features, encoder_work, head_work, logits_with, metarates, weights)
from .tasks import FORMATS, Examples, acquisition_trial, concept_examples, rule_candidates, symbolic_rule
from .train import META_METHODS, OUTPUT, SEEDS


SHOT_BUDGETS = (0, 1, 2, 4, 8)
METHODS = ("scratch", "scratch_full", "primitive_transformer", "full_finetune", "stage3_correspondence",
           "meta_transformer", "weight_space")
LIGHT_METHODS = ("primitive_transformer", "meta_transformer", "weight_space")
FULL_METHODS = ("scratch_full", "full_finetune")
STAGE3 = Path("runs/stage3")
FULL_STEPS = 24


@dataclass
class Learner:
    method: str
    encoder: Encoder
    head: ConceptHead
    rates: nn.ParameterDict | None = None
    lift: CorrespondenceLift | None = None
    source_flops: int = 0

    @torch.no_grad()
    def features(self, examples):
        return encode_features(self.encoder, examples.inputs, self.lift)


def build_learner(method, seed, folder, stage3, costs):
    torch.manual_seed(63000 + seed)
    encoder = Encoder().eval()
    head = ConceptHead(WIDTH + int(method == "stage3_correspondence")).eval()
    lift, rates = None, None
    source = 0
    if method not in ("scratch", "scratch_full"):
        load_model(encoder, folder / "checkpoints" / f"primitive-{seed}.safetensors")
        source += costs[seed, "primitive"]
    if method == "stage3_correspondence":
        path = stage3 / "primitives" / f"modular-{seed}.safetensors"
        saved = load_file(path)
        prefix = f"experts.{MATCH}."
        width = saved[prefix + "query.weight"].shape[0]
        lift = CorrespondenceLift(width).eval()
        lift.expert.load_state_dict({name.removeprefix(prefix): value for name, value in saved.items() if name.startswith(prefix)})
        source += costs[seed, "stage3"]
    if method in META_METHODS:
        target = head
        if method == "weight_space":
            rates = metarates(head)
            target = nn.ModuleDict({"head": head, "rates": rates})
        load_model(target, folder / "checkpoints" / f"{method}-{seed}.safetensors")
        source += costs[seed, method]
    return Learner(method, encoder, head, rates, lift, source)


def source_costs(folder, stage3):
    costs = {(row["seed"], row["method"]): row["estimated_flops"]
             for row in pq.read_table(folder / "training.parquet").to_pylist()}
    for row in pq.read_table(stage3 / "primitives.parquet").to_pylist():
        if row["architecture"] == "modular" and row["operation"] == "correspondence":
            key = row["seed"], "stage3"
            costs[key] = max(costs.get(key, 0), row["estimated_flops"])
    return costs


def fresh_weights(head, source=None):
    return {name: p.detach().clone().requires_grad_() for name, p in (weights(head) if source is None else source).items()}


def shot_adaptation(learner, initial, data, encoded, shots):
    initial = fresh_weights(learner.head, initial)
    if shots == 0:
        return initial
    return adapt(learner.head, initial, encoded[:shots], data.labels[:shots], log_rates=learner.rates)


def full_adapt(learner, support, shots):
    encoder, head = deepcopy((learner.encoder, learner.head))
    if shots:
        optimizer = torch.optim.AdamW([*encoder.parameters(), *head.parameters()], lr=0.003)
        for _ in range(FULL_STEPS):
            optimizer.zero_grad(set_to_none=True)
            balanced_loss(head(encoder(support.inputs[:shots])), support.labels[:shots]).backward()
            optimizer.step()
    return encoder.eval(), head.eval()


def metrics(prediction, truth):
    n = truth.shape[-1]
    keep = ~torch.eye(n, dtype=torch.bool)
    equal = prediction.eq(truth)
    positive, negative = truth & keep, ~truth & keep
    right_positive, right_negative = (equal & positive).sum().item(), (equal & negative).sum().item()
    positive_count, negative_count = positive.sum().item(), negative.sum().item()
    reflexive = prediction | ~keep
    composable = (reflexive.float() @ reflexive.float()) > 0
    valid = ((reflexive == reflexive.transpose(-2, -1)) & (~composable | reflexive)).all(dim=(-2, -1))
    return {"examples": len(truth), "positive": positive_count, "negative": negative_count,
            "positive_correct": right_positive, "negative_correct": right_negative,
            "balanced_accuracy": 0.5 * (right_positive / positive_count + right_negative / negative_count),
            "exact": equal[:, keep].all(dim=-1).sum().item(), "valid_partitions": valid.sum().item()}


def work_per_scene(n, learner):
    base = encoder_work(n)
    if learner.lift is not None:
        q, c = learner.lift.expert.query, learner.lift.expert.candidate
        width = q.out_features
        base += 2 * (n * width * (q.in_features + c.in_features) + n**2 * (width**2 + width))
    return base


def fit_work(learner, shots, n=8):
    if learner.method in FULL_METHODS:
        return 3 * shots * FULL_STEPS * (encoder_work(n) + head_work(n))
    return shots * (work_per_scene(n, learner) + 3 * ADAPTATION_STEPS * head_work(n, WIDTH + int(learner.lift is not None)))


def score_row(learner, seed, trial, phase, representation, concept, prior, shots, query, prediction, marginal, seconds,
              stage=None, prior_shots=0):
    return {"method": learner.method, "seed": seed, "trial": trial, "phase": phase, "format": representation,
            "concept": concept, "prior": prior, "shots": shots, "entities": query.inputs.shape[1],
            "stage": stage, "prior_shots": prior_shots,
            **metrics(prediction, query.labels), "covered": len(query.labels), "symbolic_candidates": None,
            "estimated_marginal_flops": marginal, "estimated_source_flops": learner.source_flops,
            "estimated_total_flops": learner.source_flops + marginal, "adapt_seconds": seconds}


def closed_predictions(support, query, modes):
    candidates = rule_candidates(support, modes)
    if not candidates:
        return torch.zeros_like(query.labels), 0, 0
    predictions = [symbolic_rule(query.raw, *candidate) for candidate in candidates]
    resolved = np.all(np.asarray(predictions) == predictions[0], axis=(0, 2, 3))
    return torch.from_numpy(np.asarray(predictions[0])), int(resolved.sum()), len(candidates)


def symbolic_scores(trial, representation, support, query, concept="equivalence"):
    phase = "acquisition" if concept == "equivalence" else "learning_to_learn"
    extended = ("fixed_point",) if concept == "equivalence" else ("fixed_point", "quotient")
    for method, modes in (("bounded_symbolic", ("direct", "bounded")),
                          ("symbolic_abstraction", ("direct", "bounded", *extended))):
        for shots in SHOT_BUDGETS[1:]:
            start = perf_counter()
            prediction, covered, candidates = closed_predictions(support.prefix(shots), query, modes)
            result = metrics(prediction, query.labels)
            if covered != len(query.labels):
                result["exact"] = None
                result["balanced_accuracy"] = None
                result["valid_partitions"] = None
                result["positive_correct"] = result["negative_correct"] = None
            yield {"method": method, "seed": -1, "trial": trial, "phase": phase, "format": representation,
                   "concept": concept, "prior": "none", "shots": shots, "entities": query.inputs.shape[1],
                   "stage": None, "prior_shots": 0,
                   **result, "covered": covered, "symbolic_candidates": candidates,
                   "estimated_marginal_flops": None, "estimated_source_flops": None,
                   "estimated_total_flops": None, "adapt_seconds": perf_counter() - start}


def acquisition(learner, seed, trial, representation, support, queries):
    if learner.method in FULL_METHODS and representation != "graph":
        return
    support_features = None if learner.method in FULL_METHODS else learner.features(support)
    query_cache = {} if support_features is None else {n: learner.features(query) for n, query in queries.items()}
    for shots in SHOT_BUDGETS:
        began = perf_counter()
        if support_features is None:
            encoder, head = full_adapt(learner, support, shots)
        else:
            parameters = shot_adaptation(learner, None, support, support_features, shots)
        seconds = perf_counter() - began
        with torch.no_grad():
            for n, query in queries.items():
                logits = head(encoder(query.inputs)) if support_features is None else logits_with(learner.head, parameters, query_cache[n])
                yield score_row(learner, seed, trial, "acquisition", representation, "equivalence", "none", shots,
                                query, logits > 0, fit_work(learner, shots), seconds)


def with_rehearsal(new, old, shots):
    # Keep the same number of training scenes. Exchange a quarter for stored old demonstrations.
    replay = shots // 4
    new_count = shots - replay
    return Examples(torch.cat((new.inputs[:new_count], old.inputs[:replay])),
                    torch.cat((new.labels[:new_count], old.labels[:replay])),
                    np.concatenate((new.raw[:new_count], old.raw[:replay])))


def sequential(learner, seed, trial, base, local, targets, old_test):
    source_features = learner.features(base)
    prior_base = shot_adaptation(learner, None, base, source_features, len(base.inputs))
    prior_local = shot_adaptation(learner, None, local, source_features, len(local.inputs))
    source_cost = fit_work(learner, len(base.inputs))
    old_features = learner.features(old_test)
    for phase, representation, target_concept, support, query in targets:
        features, evaluation = learner.features(support), learner.features(query)
        for prior, start in (("none", None), ("partition", prior_base), ("local", prior_local)):
            for shots in SHOT_BUDGETS:
                began = perf_counter()
                adapted = shot_adaptation(learner, start, support, features, shots)
                seconds = perf_counter() - began
                marginal = fit_work(learner, shots) + (source_cost if start is not None else 0)
                with torch.no_grad():
                    yield score_row(learner, seed, trial, phase, representation, target_concept, prior, shots, query,
                                    logits_with(learner.head, adapted, evaluation) > 0, marginal, seconds,
                                    prior_shots=len(base.inputs) if start is not None else 0)
                    if phase == "learning_to_learn" and prior == "partition":
                        yield score_row(learner, seed, trial, "retention", "graph", "equivalence", prior, shots, old_test,
                                        logits_with(learner.head, adapted, old_features) > 0, marginal, seconds,
                                        prior_shots=len(base.inputs))
        if phase == "learning_to_learn":
            mixed = with_rehearsal(support, base, len(support.inputs))
            began = perf_counter()
            adapted = shot_adaptation(learner, prior_base, mixed, learner.features(mixed), len(mixed.inputs))
            seconds = perf_counter() - began
            marginal = source_cost + fit_work(learner, len(mixed.inputs))
            with torch.no_grad():
                yield score_row(learner, seed, trial, phase, representation, target_concept, "partition_replay",
                                len(mixed.inputs), query, logits_with(learner.head, adapted, evaluation) > 0, marginal, seconds,
                                prior_shots=len(base.inputs))
                yield score_row(learner, seed, trial, "retention", "graph", "equivalence", "partition_replay",
                                len(mixed.inputs), old_test, logits_with(learner.head, adapted, old_features) > 0, marginal, seconds,
                                prior_shots=len(base.inputs))


def local_examples(support, slot, representation):
    lift = {"graph": "direct", "objects": "shared_context", "orbits": "direct", "analogy": "tagged_path"}[representation]
    targets = torch.from_numpy(symbolic_rule(support.raw, slot, lift, "bounded"))
    return Examples(support.inputs, targets, support.raw)


def trajectory(learner, seed, trial, formats, quotient):
    """Carry the same learned weights across four formats, then acquire the related quotient rule."""
    curriculum = [(name, "equivalence", support, queries[12]) for name, (support, queries) in formats.items()]
    curriculum.append((quotient[1], quotient[2], quotient[3], quotient[4]))
    partition, local = None, None
    prior_shots = 0
    for stage, (representation, concept, support, query) in enumerate(curriculum):
        features, evaluation = learner.features(support), learner.features(query)
        for prior, start in (("partition_sequence", partition), ("local_sequence", local)):
            for shots in (0, 2, 8):
                began = perf_counter()
                tuned = shot_adaptation(learner, start, support, features, shots)
                seconds = perf_counter() - began
                with torch.no_grad():
                    yield score_row(learner, seed, trial, "trajectory", representation, concept, prior, shots, query,
                                    logits_with(learner.head, tuned, evaluation) > 0, fit_work(learner, prior_shots + shots),
                                    seconds, stage=stage, prior_shots=prior_shots)
        if concept == "equivalence":
            partition = shot_adaptation(learner, partition, support, features, len(support.inputs))
            local = shot_adaptation(learner, local, local_examples(support, trial % 2, representation), features, len(support.inputs))
            prior_shots += len(support.inputs)


def trial_data(trial, count):
    slot = trial % 2
    formats = {}
    for index, representation in enumerate(FORMATS):
        support, large = acquisition_trial([64000, trial, index], representation, slot, "equivalence", 8, count, 12)
        small = concept_examples(np.random.default_rng([65000, trial, index]), count, 8, representation, slot)
        formats[representation] = support, {8: small, 12: large}
    source, graph = formats["graph"]
    local = local_examples(source, slot, "graph")
    targets = [("transfer", representation, "equivalence", support, queries[12])
               for representation, (support, queries) in formats.items() if representation != "graph"]
    support, query = acquisition_trial([66000, trial], "graph", slot, "quotient", 8, count, 12)
    targets.append(("learning_to_learn", "graph", "quotient", support, query))
    return formats, local, targets, graph[12]


def run(args):
    cpu_setup()
    costs = source_costs(args.output, args.stage3)
    trials = [trial_data(trial, args.query) for trial in range(args.trials)]
    rows = []
    for trial, (formats, _, targets, _) in enumerate(trials):
        for representation, (support, queries) in formats.items():
            for query in queries.values():
                rows.extend(symbolic_scores(trial, representation, support, query))
        _, representation, concept, support, query = targets[-1]
        rows.extend(symbolic_scores(trial, representation, support, query, concept))
    for seed in args.seeds:
        for method in METHODS:
            learner = build_learner(method, seed, args.output, args.stage3, costs)
            for trial, (formats, local, targets, old_test) in enumerate(trials):
                for representation, (support, queries) in formats.items():
                    rows.extend(acquisition(learner, seed, trial, representation, support, queries))
                if method in LIGHT_METHODS:
                    rows.extend(sequential(learner, seed, trial, formats["graph"][0], local, targets, old_test))
                    rows.extend(trajectory(learner, seed, trial, formats, targets[-1]))
            print(f"{method} seed {seed}: {args.trials} audited trials", flush=True)
        write_results(args.output / "concepts.parquet", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--stage3", type=Path, default=STAGE3)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--query", type=int, default=12, help="Independent evaluation graphs per trial, format, and size")
    args = parser.parse_args()
    if min(args.trials, args.query) < 1:
        parser.error("Trial and query counts must be positive")
    run(args)


if __name__ == "__main__":
    main()

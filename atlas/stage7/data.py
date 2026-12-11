"""Shared Stage 7 calibration, donor checkpoints, and transfer gates."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..stage5.algebra import FORWARD, INVERSE, RESIDUAL, sample_transitions
from ..stage6.experiment import allocated
from ..stage6.models import LOGIC, QUADRATIC
from ..stage6.tasks import sample_extra
from ..stage6.train import OUTPUT as STAGE6, load


OUTPUT = Path("runs/stage7")
DIVERGENCE = 360
DONOR_STEPS = (120, 360, 720, 900)
CALIBRATION = 48
NATIVE = (FORWARD, RESIDUAL)
SPLIT = {FORWARD: "retain_forward", RESIDUAL: "retain_residual", INVERSE: "solve_deep",
         LOGIC: "logic_chain", QUADRATIC: "quadratic_chain"}
DONOR = {INVERSE: "donor_solve", LOGIC: "donor_logic_chain", QUADRATIC: "donor_quadratic_chain"}


@dataclass(frozen=True)
class TransportCase:
    domain: object
    seed: int
    mode: int
    host: torch.nn.Module
    origin: torch.nn.Module
    donor: torch.nn.Module
    donor_step: int
    donor_flops: int
    shared_flops: int
    divergence_flops: int


def make_case(folder, ledger, domain, seed, mode=INVERSE, snapshot=None, divergence=DIVERGENCE, host=None):
    name = DONOR[mode]
    final = allocated(ledger, domain, seed, name)
    point = final if snapshot is None else allocated(ledger, domain, seed, name, snapshot)
    checkpoint = name if point["step"] == final["step"] else f"{name}_{point['step']}"
    if host is None:
        host = load(folder, domain, f"host_{divergence}", seed, expanded=True)
    native = allocated(ledger, domain, seed, "host", divergence)
    return TransportCase(domain, seed, mode, host.eval(), load(folder, domain, "scaffold", seed),
                         load(folder, domain, checkpoint, seed), point["step"], point["flops"],
                         point["scaffold_flops"], native["flops"])


def samples(case, mode, count=CALIBRATION, stream=0):
    rng = np.random.default_rng([90000, case.domain.prime, case.seed, mode, stream])
    sampler = sample_transitions if mode in (*NATIVE, INVERSE) else sample_extra
    return sampler(rng, case.domain, count, mode)


def centered(logits, prime):
    logits = logits[:, :prime]
    return logits - logits.mean(dim=-1, keepdim=True)


def passed(scores, before, target=INVERSE, retained=NATIVE):
    correct, count = scores[SPLIT[target]]
    if correct / count < 0.95:
        return False
    for mode in retained:
        current_correct, current_count = scores[SPLIT[mode]]
        old_correct, old_count = before[SPLIT[mode]]
        if current_correct / current_count < old_correct / old_count - 0.05:
            return False
    return True

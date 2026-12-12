import math

import torch

from atlas.stage9.model import Reasoner
from atlas.trackc.features import FOLD, GRID, PRIME, extract


def test_probe_folds_hold_out_whole_b_y_pairs():
    pairs = GRID[:, 1] * PRIME + GRID[:, 2]
    for pair in pairs.unique():
        assert FOLD[pairs == pair].unique().numel() == 1


def test_features_are_finite_for_both_widths():
    for width in (16, 48):
        torch.manual_seed(0)
        features = extract(Reasoner(width).state_dict(), width)
        assert features and all(math.isfinite(v) for v in features.values())
        assert features["mechanistic/probe_payload_x"] < 0.2  # an untrained model has no structured solution

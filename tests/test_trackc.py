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


def test_forecast_metrics():
    import numpy as np
    from atlas.trackc.forecast import INTERVAL, auroc, brier, person_period

    assert auroc([3, 2, 1], [1, 1, 0]) == 1.0 and auroc([1, 2], [1, 0]) == 0.0
    assert auroc([1, 1], [1, 0]) == 0.5
    # A perfectly confident correct survival curve has zero Brier score.
    curve = np.array([1.0, 1.0, 0.0, 0.0])
    assert brier(curve, 0, event=3 * INTERVAL) == 0.0
    xs, ys, index = person_period([(np.zeros(2), 0, 2 * INTERVAL, 4 * INTERVAL), (np.zeros(2), 0, None, 3 * INTERVAL)], 4)
    assert ys.tolist() == [0, 1, 0, 0, 0]  # stops at the event; censored run contributes every interval
    assert xs.shape == (5, 6)

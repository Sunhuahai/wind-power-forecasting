import json
from pathlib import Path

import numpy as np
import pytest

from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.rolling_residual_ema import _fleet_adjustment, apply_residual_ema, fit_residual_damping, lagged_residual_state


def test_residual_observer_never_reads_truth_at_or_after_its_issue():
    horizons = np.array([1, 4, 24])
    issue = 60
    power = np.full((120, 2), 150.)
    forecasts = np.broadcast_to([100., 150.], (3, 120, 2)).copy()
    def corrected(power):
        return apply_residual_ema(power, forecasts, horizons, 1000., 36., .5)

    at_issue = (np.arange(len(horizons)), issue + horizons)
    before = corrected(power)[at_issue]
    changed = power.copy()
    changed[issue:] = 900.
    np.testing.assert_array_equal(corrected(changed)[at_issue], before)
    changed[issue - 1] += 10.
    assert (corrected(changed)[at_issue] > before).all()


def test_residual_state_separates_output_bins_and_clips_site_total():
    actual = np.array([100., 900., 100., 900., 900., 100.])
    raw = np.array([[50., 550., 50., 550., 550., 50.]])
    state = lagged_residual_state(actual, raw, [1], 1000., 36.)
    np.testing.assert_allclose(state, [[0., 0., 50., 350., 350., 50.]])
    panel = raw[..., None] * np.array([.25, .75])
    corrected = apply_residual_ema(actual[:, None], panel, [1], 1000., 36., .5)
    np.testing.assert_allclose(corrected[0, 3] - panel[0, 3], [12.5, 37.5])
    with pytest.raises(ValueError, match="complete training OOF"):
        fit_residual_damping(np.full((144, 1), np.nan), np.ones((1, 144, 1)), [1], 1000., 36.)


def test_residual_zero_damping_preserves_signed_predictions_and_clipping_respects_the_limit():
    forecasts = np.array([[[-30., 20.], [-300., -100.], [np.nan, -10.]]])
    power = np.ones((3, 2))
    corrected = apply_residual_ema(power, forecasts, [1], 1000., 36., 0.)
    np.testing.assert_array_equal(corrected, forecasts)
    estimate = forecasts.sum(axis=2)
    # Positive correction of a negative input is bounded and no correction occurs at zero damping.
    np.testing.assert_allclose(_fleet_adjustment(estimate, np.full_like(estimate, 500.), .5, 1000.), [[50., 50., 0.]])
    np.testing.assert_array_equal(_fleet_adjustment(estimate, np.ones_like(estimate), 0., 1000.), 0.)


def test_residual_replay_config_rejects_day_ahead_and_self_reference():
    configs = Path("configs/experiments")
    ultra = json.loads((configs / "v6_us_01_ifs_ens_rolling.json").read_text())
    opts = {"source_run": ultra["experiment_id"], "half_life_hours": 36., "damping": .1,
            "calibration_sha256": "b" * 64}
    ultra["product"]["online_residual_ema"] = opts
    day = json.loads((configs / "v6_d1_01_ifs_ens_spatial_3x3.json").read_text())
    day["product"] = ultra["product"]
    for doc in (ultra, day):
        with pytest.raises(ValueError, match="different frozen joint rolling run"):
            parse_experiment_config(json.dumps(doc).encode())

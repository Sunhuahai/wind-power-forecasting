import json
from datetime import datetime

import numpy as np
import pytest

from scripts.run_fleet_day_ahead_curve import (
    PROTOCOL, compare_days, curve_inputs, fit_curves, power_bands, select_exponent,
)
from windpower.data.scada_grid import STEPS_PER_DAY


def test_issue_cutoff_predictions_and_input_coverage():
    n = STEPS_PER_DAY
    power = np.arange(10 * n, dtype=float)
    wind = np.column_stack((np.arange(240) % 13, np.arange(240) % 360))
    weather = wind.astype(float)
    weather[8 * 24 + 1] = np.nan
    power[6 * n + 2] = np.nan
    cfg = json.loads(PROTOCOL.read_text())

    def predict(values):
        inputs = curve_inputs(values, weather)
        predictions, _ = fit_curves(inputs, values, 7 * n, 8 * n, 9 * n, [0, 2], cfg)
        return predictions

    forecasts = predict(power)
    changed = power.copy()
    changed[7 * n:] = np.nan
    without_future_labels = predict(changed)
    for exponent, forecast in forecasts.items():
        np.testing.assert_equal(forecast, without_future_labels[exponent])
        np.testing.assert_equal(np.flatnonzero(~np.isfinite(forecast)), [2, 6, 7, 8, 9, 10, 11])


def test_inverse_denominator_fit_on_identical_feature_pairs():
    # Each wind speed has the same low/high target pair. Weighting has an exact solution.
    cfg = json.loads(PROTOCOL.read_text())
    speed = np.repeat(np.arange(1, 21, dtype=float), 2)
    inputs = np.column_stack((speed, np.zeros((len(speed), 5))))
    power = np.tile([-10.0, 100.0], 20)
    curves, rows = fit_curves(inputs, power, 36, 36, 40, [0, 2], cfg)
    assert rows == 36
    np.testing.assert_allclose(curves[0], 45)
    np.testing.assert_allclose(curves[2], (-10 * 25 + 100) / 26)


def test_inner_selection_rejects_dates_beyond_supplied_training_data():
    cfg = json.loads(PROTOCOL.read_text())
    cfg["inner_windows"] = [["2025-04-01", "2025-04-05"]]
    power = np.arange(10 * STEPS_PER_DAY, dtype=float)
    with pytest.raises(ValueError, match="boundaries"):
        select_exponent(np.zeros((len(power), 6)), power, datetime(2025, 3, 24), cfg)


def test_paired_interval_and_passing_transitions_keep_calendar_gaps():
    daily = [{"base": .55, "curve_selected": .65}, {}, {"base": .66, "curve_selected": .76}]
    report = dict(threshold=.6, days=[{"proxy_accuracy": row} for row in daily])
    result = compare_days(report, "base", dict(calendar_block_days=1, replicates=200, seed=3))
    assert result["accuracy_difference_95pct"] == pytest.approx([.1, .1])
    assert result["newly_passing_days"] == 1
    assert result["newly_failing_days"] == 0
    assert result["improved_days"] == 2
    assert 0 < result["bootstrap_draws_with_scores"] < 200


def test_output_bands_use_paired_values_and_preserve_boundary_points():
    actual = np.array([-1., 20., 79., 80., 90., np.nan])
    other = actual.copy()
    other[2] = np.nan
    bands = power_bands(actual, {"a": actual, "b": other}, 100.)
    assert [row["n"] for row in bands.values()] == [1, 1, 2]
    assert all(row["metrics_mw"]["a"]["MAE"] == 0 for row in bands.values())

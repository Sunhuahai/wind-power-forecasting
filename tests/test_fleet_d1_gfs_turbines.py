import json
from datetime import datetime
from pathlib import Path

import numpy as np

from scripts.run_fleet_d1_gfs_turbines import MODELS, fit_turbine, score_period_d1, validate_turbine
from windpower.data.scada_grid import STEPS_PER_DAY


def test_day_with_no_lag_keeps_physics_forecast_and_other_turbine_available():
    day = STEPS_PER_DAY
    weather = np.column_stack((np.linspace(2, 14, 24 * 9), np.zeros(24 * 9)))
    power = np.linspace(-10, 1000, 9 * day)
    curve = json.loads(Path("configs/fleet_day_ahead_curve.json").read_text())
    physics = {
        "cut_in_min": 2, "cut_in_max": 3, "rated_min": 10, "rated_max": 12,
        "grid_step": 1, "plateau_min": 0.3, "plateau_max": 1,
    }
    tree = {"n_estimators": 5, "n_jobs": 1, "random_state": 0, "verbosity": -1}
    power_with_gap = power.copy()
    power_with_gap[6 * day:7 * day] = np.nan

    missing, _ = fit_turbine(power_with_gap, weather, 6 * day, 8 * day, curve, physics, tree)
    complete, _ = fit_turbine(power, weather, 6 * day, 8 * day, curve, physics, tree)
    scored, report = fit_turbine(power, weather, 6 * day, 8 * day, curve, physics, tree, score_training=True)
    changed = power.copy()
    changed[8 * day:] = 1_000_000
    frozen, freeze_report = fit_turbine(changed, weather, 6 * day, 8 * day, curve, physics, tree, score_training=True)
    assert np.isnan(missing["weighted_curve"]).all()
    assert np.isfinite(complete["weighted_curve"]).all()
    assert np.isnan(missing["lightgbm"]).all()
    assert np.isfinite(complete["lightgbm"]).all()
    np.testing.assert_array_equal(missing["physics_curve"], complete["physics_curve"])
    assert freeze_report == report
    assert report["training_points"] == 4 * day
    for name in scored:
        np.testing.assert_allclose(scored[name], complete[name])
        np.testing.assert_array_equal(frozen[name], scored[name])
        assert report["training_errors_kw"][name]["n"] == 4 * day


def test_turbine_validation_preserves_negative_net_power_on_paired_rows():
    actual = np.full(STEPS_PER_DAY, -4.0)
    weighted = np.full(STEPS_PER_DAY, -3.0)
    weighted[0] = np.nan
    report = validate_turbine(actual, {"weighted_curve": weighted, "physics_curve": np.zeros(STEPS_PER_DAY)})
    assert report["paired_points"] == STEPS_PER_DAY - 1
    assert report["models"]["weighted_curve"]["errors_kw"]["MAE"] == 1.0
    assert report["models"]["physics_curve"]["errors_kw"]["MAE"] == 4.0


def test_guangxi_d1_uses_training_scale_and_excludes_incomplete_common_days():
    day = STEPS_PER_DAY
    a = np.repeat([100.0, 1_000.0, 10.0, 10.0], day)
    b = np.repeat([200.0, 1_000.0, 30.0, 30.0], day)
    a[-1] = np.nan
    forecasts = {
        "F01": {name: np.full(2*day, value) for name, value in zip(MODELS, (20.0, 10.0, 10.0), strict=True)},
        "F02": {name: np.full(2*day, value) for name, value in zip(MODELS, (20.0, 30.0, 30.0), strict=True)},
    }
    report = score_period_d1(np.column_stack((a, b)), forecasts, day, 2*day, datetime(2026, 4, 20))
    first, fleet = report["per_turbine"]["F01"], report["ten_turbine_sum"]
    assert first["scale_kw"] == 100 and fleet["scale_kw"] == 300
    assert first["complete_days"] == fleet["complete_days"] == 1
    assert fleet["days"][1]["proxy_accuracy"] == {}
    assert first["models"]["weighted_curve"]["mean_daily_accuracy"] == 0.5
    assert fleet["models"]["weighted_curve"]["mean_daily_accuracy"] == 1.0
    assert report["turbine_equal_mean"]["weighted_curve"]["mean_daily_accuracy"] == 0.625
    assert report["turbine_equal_mean"]["lightgbm"]["mean_daily_accuracy"] == 1.0

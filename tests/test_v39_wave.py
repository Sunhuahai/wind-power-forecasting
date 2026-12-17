import json
from pathlib import Path

import numpy as np
import pytest

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.experiment_training import DayAheadForecast, _apply_high_power_release, _fit_model
from windpower.fleet.models import (
    LightGBMFleetModel, fit_high_power_release, high_power_release_adjust, inverse_denominator_weights,
)

CONFIG_DIR = Path("configs/experiments")
BASE = CONFIG_DIR / "v38_d1_01_season_upwind_timexer.json"


def _tree_settings():
    return {
        "n_estimators": 12, "learning_rate": .1, "num_leaves": 4,
        "min_child_samples": 8, "reg_lambda": 1., "random_state": 7,
        "n_jobs": 1, "verbosity": -1,
    }


def test_weight_power_and_floor_ratio_default_and_formula():
    capacity = 1000.
    power = np.array([.05, .20, .50, .80, 1.0]) * capacity
    default = inverse_denominator_weights(power, capacity)
    explicit = inverse_denominator_weights(power, capacity, exponent=2.0, floor=0.2)
    np.testing.assert_array_equal(default, explicit)

    # A1: 1.7 exponent with 0.20 floor gives 5**1.7 low/high ratio (~15.4x), down from 25x.
    a1 = inverse_denominator_weights(power, capacity, exponent=1.7, floor=0.2)
    assert a1[1] / a1[-1] == pytest.approx(5. ** 1.7)
    assert a1[1] / a1[-1] == pytest.approx(15.4258, abs=1e-3)
    # A2: 0.25 floor with exponent 2 gives 16x low/high ratio, exact -2 above 0.25C.
    a2 = inverse_denominator_weights(power, capacity, exponent=2.0, floor=0.25)
    assert a2[0] / a2[-1] == pytest.approx(16.)
    assert a2[2] / a2[-1] == pytest.approx((1. / .5) ** 2)
    assert a2[3] / a2[-1] == pytest.approx((1. / .8) ** 2)

    rng = np.random.default_rng(19)
    features = np.column_stack((rng.uniform(0., 12., 180), rng.uniform(0., 24., 180)))
    labels = np.clip(features[:, 0] / 10. * capacity + rng.normal(0., 20., 180), 0., capacity)
    settings = {"type": "lightgbm", "params": _tree_settings(),
                "weight_mode": "guangxi_inverse_denominator_squared"}
    train = (features, labels)
    baseline = _fit_model(settings, capacity, train, None)
    explicit_baseline = LightGBMFleetModel(settings["params"], capacity_kw=capacity,
                                           weight_exponent=2.0, weight_floor=0.2).fit(*train)
    np.testing.assert_array_equal(baseline.predict(features), explicit_baseline.predict(features))

    a1_model = _fit_model(settings | {"weight_power": 1.7}, capacity, train, None)
    explicit_a1 = LightGBMFleetModel(settings["params"], capacity_kw=capacity,
                                     weight_exponent=1.7, weight_floor=0.2).fit(*train)
    np.testing.assert_array_equal(a1_model.predict(features), explicit_a1.predict(features))
    a2_model = _fit_model(settings | {"weight_floor_ratio": .25}, capacity, train, None)
    explicit_a2 = LightGBMFleetModel(settings["params"], capacity_kw=capacity,
                                     weight_exponent=2.0, weight_floor=.25).fit(*train)
    np.testing.assert_array_equal(a2_model.predict(features), explicit_a2.predict(features))


def test_high_power_release_adjust_below_threshold_is_bitwise_unchanged():
    capacity = 1000.
    prediction = np.array([0., 12.345678, .1 * capacity, .349999 * capacity,
                           .35 * capacity, .5 * capacity, .9 * capacity, capacity])
    adjusted = high_power_release_adjust(prediction, capacity, .2)
    np.testing.assert_array_equal(adjusted[:5], prediction[:5])
    assert adjusted[5] == pytest.approx(.5 * capacity + .2 * .15 * capacity)
    assert adjusted[6] == pytest.approx(min(capacity, .9 * capacity + .2 * .55 * capacity))
    assert adjusted[7] == pytest.approx(capacity)
    np.testing.assert_array_equal(high_power_release_adjust(prediction, capacity, 0.),
                                  np.clip(prediction, 0., capacity))
    with pytest.raises(ValueError, match="beta"):
        high_power_release_adjust(prediction, capacity, -.1)
    with pytest.raises(ValueError, match="threshold"):
        high_power_release_adjust(prediction, capacity, .1, threshold_ratio=1.)


def test_high_power_release_fit_ignores_incomplete_or_non_oof_days():
    days, capacity = 8, 1000.
    actual = np.full((days, STEPS_PER_DAY), .65 * capacity)
    prediction = np.full((days, STEPS_PER_DAY), .60 * capacity)
    prediction[2, 7] = np.nan  # incomplete OOF day is excluded
    beta, fit = fit_high_power_release(actual, prediction, capacity)
    assert fit["complete_oof_days"] == days - 1
    assert beta == pytest.approx(0.2)
    changed = actual.copy()
    changed[2] = 5000.  # the incomplete day cannot influence beta
    beta_changed, fit_changed = fit_high_power_release(changed, prediction, capacity)
    assert beta_changed == beta and fit_changed["oof_mean_daily_accuracy"] == fit["oof_mean_daily_accuracy"]
    # Additional non-finite rows are likewise excluded rather than treated as zeros.
    extra_actual = np.vstack((actual, np.full((2, STEPS_PER_DAY), 999.)))
    extra_prediction = np.vstack((prediction, np.full((2, STEPS_PER_DAY), np.nan)))
    beta_extra, fit_extra = fit_high_power_release(extra_actual, extra_prediction, capacity)
    assert beta_extra == beta and fit_extra["complete_oof_days"] == fit["complete_oof_days"]


def test_high_power_release_application_default_off_and_audit():
    days, capacity = 6, 1000.
    turbines = np.full((days * STEPS_PER_DAY, 2), 300.)
    turbines[:STEPS_PER_DAY] = 100.
    forecast = DayAheadForecast(turbines.copy(), None, [{}])
    off = parse_experiment_config(BASE.read_bytes()).document
    unchanged = _apply_high_power_release(parse_experiment_config(BASE.read_bytes()),
                                          np.full_like(turbines, 300.), forecast,
                                          np.full(len(turbines), np.nan), capacity)
    assert unchanged is forecast
    np.testing.assert_array_equal(unchanged.turbines_kw, turbines)

    stacked = json.loads(BASE.read_text())
    stacked["experiment_id"] = "synthetic_high_power_release"
    stacked["model"]["high_power_release_calibration"] = True
    config = parse_experiment_config(json.dumps(stacked).encode())
    # Training OOF covers the first 2 days only; validation-like days have no OOF predictions.
    oof_fleet = np.full(len(turbines), np.nan)
    oof_fleet[:2 * STEPS_PER_DAY] = 600.
    actual = np.full_like(turbines, 300.)
    actual[:2 * STEPS_PER_DAY] = 800.
    release_turbines = np.full((days * STEPS_PER_DAY, 2), 300.)
    release_turbines[-STEPS_PER_DAY:] = 100.
    release_forecast = DayAheadForecast(release_turbines.copy(), None, [{}])
    calibrated = _apply_high_power_release(config, actual, release_forecast, oof_fleet, capacity)
    record = calibrated.fits[0]["high_power_release_calibration"]
    assert record["complete_oof_days"] == 2
    assert record["beta"] == pytest.approx(.35)
    # Below 35% capacity stays untouched; above-threshold days scale consistently with sum.
    np.testing.assert_array_equal(calibrated.turbines_kw[-STEPS_PER_DAY:],
                                  release_turbines[-STEPS_PER_DAY:])
    adjusted_sum = calibrated.turbines_kw.sum(axis=1)
    expected = high_power_release_adjust(release_turbines.sum(axis=1), capacity, record["beta"])
    np.testing.assert_allclose(adjusted_sum, expected, rtol=0, atol=1e-9)
    assert off["model"].get("weight_power") is None
    assert off["model"].get("weight_floor_ratio") is None
    assert off["model"].get("high_power_release_calibration") is None


def test_v39_configs_are_single_variable_and_schema_guarded():
    base = json.loads(BASE.read_text())
    expected_changes = {
        "v39_d1_01_lgbm_weight_pow17": {"weight_power": 1.7},
        "v39_d1_02_lgbm_weight_floor025": {"weight_floor_ratio": .25},
        "v39_d1_03_high_power_release": {"high_power_release_calibration": True},
    }
    for name, changes in expected_changes.items():
        parsed = parse_experiment_config((CONFIG_DIR / f"{name}.json").read_bytes()).document
        expected = json.loads(json.dumps(base))
        expected["experiment_id"] = name
        expected["model"].update(changes)
        assert parsed == expected

    invalid = json.loads(json.dumps(base))
    invalid["model"]["weight_power"] = 0.
    with pytest.raises(ValueError, match="weight_power"):
        parse_experiment_config(json.dumps(invalid).encode())
    invalid = json.loads(json.dumps(base))
    invalid["model"]["weight_floor_ratio"] = 1.2
    with pytest.raises(ValueError):
        parse_experiment_config(json.dumps(invalid).encode())
    invalid = json.loads(json.dumps(base))
    invalid["model"]["ensemble"]["members"][0]["weight_power"] = 1.7
    with pytest.raises(ValueError, match="weight_power"):
        parse_experiment_config(json.dumps(invalid).encode())
    invalid = json.loads(json.dumps(base))
    invalid["model"]["high_power_release_calibration"] = True
    invalid["model"]["ensemble"]["online_aggregation"] = {"mode": "online_boa"}
    invalid["model"]["ensemble"].pop("block_days")
    invalid["model"]["ensemble"].pop("folds")
    with pytest.raises(ValueError, match="online ensemble"):
        parse_experiment_config(json.dumps(invalid).encode())
    direct = json.loads((CONFIG_DIR / "v36_d1_01_tide_only.json").read_text())
    direct["model"]["high_power_release_calibration"] = True
    with pytest.raises(ValueError, match="High-power release"):
        parse_experiment_config(json.dumps(direct).encode())

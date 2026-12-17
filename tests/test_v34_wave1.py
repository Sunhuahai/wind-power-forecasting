import json
from pathlib import Path

import numpy as np
import pytest

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.evaluation.guangxi import CAPACITY_FLOOR_FRACTION
from windpower.fleet import experiment_training as training
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.experiment_training import FeaturePanel, FitWindow, _fit_model, _fit_turbine_window
from windpower.fleet.models import (
    fleet_shared_denominator_weights, inverse_denominator_weights,
)
from windpower.fleet.online_ensemble import (
    ONLINE_DEFAULTS, daily_loss_and_gradient, gx_daily_loss, online_expert_blend, resolve_online_parameters,
    update_online_weights,
)

BASE_CONFIG = Path("configs/experiments/d1_gfs18z_lgbm_baseline.json")


def _raw_inverse_weights(values, capacity, exponent=2, floor=CAPACITY_FLOOR_FRACTION):
    return np.maximum(values / capacity, floor) ** (-exponent)


def test_fleet_shared_denominator_weights_share_timestamp_and_fallback():
    rows, turbines = 24, 10
    rng = np.random.default_rng(20261217)
    power = rng.uniform(150., 900., (rows, turbines))
    fleet_power = power.sum(axis=1)
    capacity = np.full(turbines, 1000.)
    fleet_capacity = 10_000.
    expected_fleet = _raw_inverse_weights(fleet_power, fleet_capacity)
    expected_fleet = expected_fleet / expected_fleet.mean()
    for index in range(turbines):
        weights = fleet_shared_denominator_weights(
            power[:, index], fleet_power, capacity[index], fleet_capacity)
        np.testing.assert_allclose(weights, expected_fleet, rtol=1e-12, atol=1e-12)
        assert weights.mean() == pytest.approx(1.0)
    # Shared weights at the same timestamp are proportional across turbines.
    first = fleet_shared_denominator_weights(power[:, 0], fleet_power, capacity[0], fleet_capacity)
    second = fleet_shared_denominator_weights(power[:, 1], fleet_power, capacity[1], fleet_capacity)
    np.testing.assert_allclose(first / second, np.full(rows, first[0] / second[0]))

    # A missing turbine makes the fleet sum unavailable at that timestamp and falls back to its own weights.
    missing = power.copy()
    missing[3, 2] = np.nan
    missing_fleet = missing.sum(axis=1)
    assert np.isnan(missing_fleet[3])
    fallback = fleet_shared_denominator_weights(
        missing[:, 0], missing_fleet, capacity[0], fleet_capacity)
    raw = np.where(
        np.isnan(missing_fleet),
        _raw_inverse_weights(missing[:, 0], capacity[0]),
        _raw_inverse_weights(missing_fleet, fleet_capacity),
    )
    raw = np.where(np.isfinite(missing[:, 0]), raw, 0.)
    np.testing.assert_allclose(
        fallback[np.isfinite(missing[:, 0])],
        raw[np.isfinite(missing[:, 0])] / raw[np.isfinite(missing[:, 0])].mean(),
        rtol=1e-12, atol=1e-12,
    )
    assert np.isfinite(fallback).all() and fallback.mean() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="Fleet power must align"):
        fleet_shared_denominator_weights(power[:, 0], fleet_power[:-1], capacity[0], fleet_capacity)
    with pytest.raises(ValueError, match="fleet training capacity"):
        fleet_shared_denominator_weights(power[:, 0], fleet_power, capacity[0], 0.)


def test_weight_scope_turbine_default_matches_existing_logic(monkeypatch):
    config = json.loads(BASE_CONFIG.read_text())
    settings = config["model"] | {"params": {"n_estimators": 8, "min_child_samples": 5, "random_state": 7,
                                             "n_jobs": 1, "verbosity": -1}}
    rng = np.random.default_rng(5)
    features = rng.normal(size=(160, 4))
    load = rng.uniform(100., 900., 160)
    legacy = _fit_model(settings, 1000., (features, load), None)
    explicit = _fit_model(settings | {"weight_scope": "turbine"}, 1000., (features, load), None)
    np.testing.assert_array_equal(legacy.predict(features), explicit.predict(features))

    # Fleet scope passes shared fleet weights for both fitting and the inner early-stopping fold.
    captured = {}

    class Dummy:
        downweighted_points_ = 0

    def fake_fit(model_settings, capacity, train, inner, *, profile=None, multiplier=None,
                 sample_weight=None, validation_sample_weight=None):
        captured.update(settings=model_settings, sample_weight=sample_weight,
                        validation_sample_weight=validation_sample_weight,
                        train_len=len(train[1]), inner_len=None if inner is None else len(inner[1]))
        return Dummy()

    monkeypatch.setattr(training, "_fit_model", fake_fit)
    count = 10 * STEPS_PER_DAY
    power = rng.uniform(100., 800., count)
    fleet = power + rng.uniform(100., 800., count)
    panel = FeaturePanel(np.ones((count, 2)), np.empty((0, 0)), 0, np.ones(count, bool), power,
                         fleet_power=fleet)
    window = FitWindow(slice(0, 8 * STEPS_PER_DAY), slice(8 * STEPS_PER_DAY, count), slice(0, 0))
    fleet_settings = settings | {"weight_scope": "fleet"}
    _, _, _ = _fit_turbine_window(fleet_settings, panel, window, None)
    fleet_capacity = training.training_capacity_kw(fleet[window.training])
    capacity = training.training_capacity_kw(power[window.training])
    expected = fleet_shared_denominator_weights(
        power[window.training], fleet[window.training], capacity, fleet_capacity)
    expected_inner = fleet_shared_denominator_weights(
        power[window.inner_validation], fleet[window.inner_validation], capacity, fleet_capacity)
    np.testing.assert_allclose(captured["sample_weight"], expected)
    np.testing.assert_allclose(captured["validation_sample_weight"], expected_inner)
    assert captured["sample_weight"].mean() == pytest.approx(1.0)
    assert captured["validation_sample_weight"].mean() == pytest.approx(1.0)
    _, _, _ = _fit_turbine_window(settings | {"weight_scope": "turbine"}, panel, window, None)
    assert captured["sample_weight"] is None and captured["validation_sample_weight"] is None


def test_weight_scope_config_validation_and_new_configs():
    for name in ("v34_d1_01_fleet_shared_weight", "v34_med_01_d4_fleet_shared_weight",
                 "v34_d1_02a_online_boa", "v34_d1_02b_online_hedge", "v34_us_01_v7_recal_alpha"):
        parse_experiment_config(Path(f"configs/experiments/{name}.json").read_bytes())
    raw = json.loads(BASE_CONFIG.read_text())
    raw["model"]["weight_scope"] = "fleet"
    assert parse_experiment_config(json.dumps(raw).encode()).document["model"]["weight_scope"] == "fleet"
    raw["model"]["weight_scope"] = "orbit"
    with pytest.raises(ValueError, match="weight_scope"):
        parse_experiment_config(json.dumps(raw).encode())
    raw = json.loads(BASE_CONFIG.read_text())
    raw["model"]["weight_scope"] = "fleet"
    raw["model"]["weight_mode"] = "uniform"
    with pytest.raises(ValueError, match="Fleet weight scope"):
        parse_experiment_config(json.dumps(raw).encode())
    raw = json.loads(BASE_CONFIG.read_text())
    raw["model"]["ensemble"] = {
        "block_days": 4, "folds": 2, "online_aggregation": {"mode": "online_boa"},
        "members": [raw["model"] | {"type": "day_ridge", "params": {"alpha": 1.}}],
    }
    with pytest.raises(ValueError):
        parse_experiment_config(json.dumps(raw).encode())


def test_online_parameters_defaults_and_bounds():
    resolved = resolve_online_parameters({"mode": "online_boa"})
    assert resolved == {"mode": "online_boa", **ONLINE_DEFAULTS["online_boa"]}
    hedge = resolve_online_parameters({"mode": "online_hedge"})
    assert hedge["eta"] == 0.5 and hedge["eps"] == 0.1 and hedge["min_member_weight"] == 0.15
    for bad in ({"mode": "online_boa", "eta": 0.},
                {"mode": "online_boa", "decay": 0.},
                {"mode": "online_boa", "decay": 1.1},
                {"mode": "online_boa", "eps": -0.1},
                {"mode": "online_boa", "min_member_weight": 0.6},
                {"mode": "online_boa", "eta": True},
                {"mode": "online_boa", "unknown": 1}):
        with pytest.raises(ValueError):
            resolve_online_parameters(bad)


def test_online_update_formulas_and_floor_projection():
    actual = np.linspace(100., 400., STEPS_PER_DAY)
    predictions = np.column_stack((actual + 20., actual - 30.))
    prior = np.array([0.5, 0.5])
    weights_at_issue = prior.copy()
    parameters = resolve_online_parameters({"mode": "online_boa", "min_member_weight": 0.2})
    score = np.zeros(2)
    new_score, new_weights, detail = update_online_weights(
        "online_boa", score, weights_at_issue, actual, predictions, 1000., parameters, prior)
    blended = predictions @ weights_at_issue
    loss, gradient = daily_loss_and_gradient(actual, blended, 1000.)
    assert loss == pytest.approx(gx_daily_loss(actual, blended, 1000.))
    excess = np.clip((predictions - blended[:, None]).T @ gradient, -0.5, 0.5)
    expected_score = 0.98 * 0. + excess + 0.25 * excess * excess
    np.testing.assert_allclose(new_score, expected_score)
    assert new_weights.sum() == pytest.approx(1.0) and (new_weights >= 0.2).all()
    # Zero-loss day yields zero excess loss and leaves scores only decayed.
    zero_score, zero_weights, zero_detail = update_online_weights(
        "online_boa", np.ones(2), prior, actual, np.column_stack((actual, actual)), 1000., parameters, prior)
    np.testing.assert_allclose(zero_score, 0.98)
    np.testing.assert_allclose(zero_weights, [0.5, 0.5])

    hedge_parameters = resolve_online_parameters({"mode": "online_hedge", "min_member_weight": 0.15})
    losses = np.array([gx_daily_loss(actual, predictions[:, index], 1000.) for index in range(2)])
    scaled = np.clip(losses / 1.0, 0., 1.)
    expected_tilt = prior * np.exp(-0.5 * (scaled - scaled.min()))
    expected_tilt /= expected_tilt.sum()
    expected_weights = 0.9 * expected_tilt + 0.1 * prior
    _, hedge_weights, hedge_detail = update_online_weights(
        "online_hedge", np.zeros(2), prior, actual, predictions, 1000., hedge_parameters, prior)
    unpinned = expected_weights / expected_weights.sum()
    # The floor guard projects the tilted mixture onto {w >= floor, sum = 1}.
    assert hedge_weights.sum() == pytest.approx(1.0) and (hedge_weights >= 0.15).all()
    assert hedge_detail["member_losses"] == pytest.approx(losses.tolist())
    if (unpinned >= 0.15).all():
        np.testing.assert_allclose(hedge_weights, unpinned)


@pytest.mark.parametrize("mode", ["online_boa", "online_hedge"])
def test_online_blend_is_strictly_causal_for_target_and_prior_day(mode):
    days = 8
    rng = np.random.default_rng(17)
    actual = rng.uniform(150., 500., (days, STEPS_PER_DAY))
    predictions = np.stack((actual + rng.normal(0., 40., actual.shape),
                            actual + rng.normal(0., 60., actual.shape)), axis=-1)
    parameters = {"eta": 0.5, "decay": 0.9}
    result = online_expert_blend(actual, predictions, 1000., mode=mode, parameters=parameters)
    target = 5
    tampered_actual = actual.copy()
    tampered_actual[target] += 900.
    tampered_actual[target - 1] = 10.
    tampered = online_expert_blend(tampered_actual, predictions, 1000., mode=mode, parameters=parameters)
    # Target day D and prior day D-1 are not realized at D-1 08:45 (latest usable day is D-2).
    np.testing.assert_array_equal(result.weights_by_day[:target + 1], tampered.weights_by_day[:target + 1])
    np.testing.assert_array_equal(result.blended[:target + 1], tampered.blended[:target + 1])
    # Sanity: the tamper is non-vacuous and eventually changes a later causal update.
    assert not np.array_equal(result.weights_by_day, tampered.weights_by_day)


@pytest.mark.parametrize("mode", ["online_boa", "online_hedge"])
def test_online_blend_skips_missing_days_and_respects_floor(mode):
    days = 8
    rng = np.random.default_rng(29)
    actual = rng.uniform(150., 500., (days, STEPS_PER_DAY))
    predictions = np.stack((actual + rng.normal(0., 30., actual.shape),
                            actual + rng.normal(0., 50., actual.shape)), axis=-1)
    parameters = {"eta": 0.5, "decay": 0.9}
    baseline = online_expert_blend(actual, predictions, 1000., mode=mode, parameters=parameters)
    assert baseline.weights_by_day.sum(axis=1) == pytest.approx(np.ones(days))
    floor = ONLINE_DEFAULTS[mode]["min_member_weight"]
    assert (baseline.weights_by_day >= floor).all()
    assert np.isfinite(baseline.blended).all()

    missing_actual = actual.copy()
    missing_actual[1] = np.nan
    missing_predictions = predictions.copy()
    missing_predictions[2, 10, :] = np.nan
    skipped = online_expert_blend(missing_actual, missing_predictions, 1000., mode=mode, parameters=parameters)
    assert skipped.audit["updates_skipped_missing"] == 2
    # Days 0 and 1 predict with the uniform prior; day 1's missing actual blocks the update at day 3.
    np.testing.assert_array_equal(skipped.weights_by_day[0], [0.5, 0.5])
    np.testing.assert_array_equal(skipped.weights_by_day[1], [0.5, 0.5])
    np.testing.assert_array_equal(skipped.weights_by_day[3], skipped.weights_by_day[2])
    # A prediction missing on day 2 skips only that day's update at day 4.
    np.testing.assert_array_equal(skipped.weights_by_day[4], skipped.weights_by_day[3])
    assert np.isnan(skipped.blended[2, 10])
    assert (skipped.weights_by_day >= floor).all()
    assert skipped.weights_by_day.sum(axis=1) == pytest.approx(np.ones(days))


def test_online_blend_audit_reports_weight_summary():
    actual = np.full((5, STEPS_PER_DAY), 300.)
    predictions = np.stack((actual + 10., actual + 20.), axis=-1)
    result = online_expert_blend(actual, predictions, 1000., mode="online_boa")
    audit = result.audit
    for key in ("first_weights", "last_weights", "mean_weights", "min_weights", "max_weights"):
        assert len(audit[key]) == 2
    assert audit["target_days"] == 5 and audit["updates_applied"] == 3
    np.testing.assert_allclose(audit["mean_weights"], result.weights_by_day.mean(axis=0))
    np.testing.assert_allclose(audit["min_weights"], result.weights_by_day.min(axis=0))
    np.testing.assert_allclose(audit["max_weights"], result.weights_by_day.max(axis=0))
    assert audit["parameters"]["mode"] == "online_boa"

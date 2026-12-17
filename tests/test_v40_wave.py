import json
from pathlib import Path

import numpy as np
import pytest

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet import ultra_joint
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.experiment_products import ULTRA_LEADS
from windpower.fleet.experiment_training import FitWindow
from windpower.fleet.weather_regime import (
    WEATHER_REGIME_FEATURE_NAMES, daily_regime_descriptors, fit_regime_clusters,
    regime_probabilities, weather_regime_probabilities,
)

CONFIG_DIR = Path("configs/experiments")
MED_BASE = CONFIG_DIR / "v33_med_01_d4_oof_weights.json"
US_BASE = CONFIG_DIR / "v7_us_01_ifs_spatial_3x3_rolling.json"


def test_v40_configs_are_single_variable_and_schema_guarded():
    med = parse_experiment_config((CONFIG_DIR / "v40_med_01_d4_timexer_cross_attn.json").read_bytes()).document
    expected = json.loads(MED_BASE.read_text())
    expected["experiment_id"] = "v40_med_01_d4_timexer_cross_attn"
    expected["model"]["ensemble"]["members"][0]["params"]["exogenous_cross_attention"] = True
    assert med == expected

    regime = parse_experiment_config((CONFIG_DIR / "v40_med_02_d4_weather_regime.json").read_bytes()).document
    expected = json.loads(MED_BASE.read_text())
    expected["experiment_id"] = "v40_med_02_d4_weather_regime"
    expected["model"]["weather_regime_features"] = True
    assert regime == expected

    us_base = json.loads(US_BASE.read_text())
    gate = parse_experiment_config((CONFIG_DIR / "v40_us_01_uncertainty_alpha_gate.json").read_bytes()).document
    expected = json.loads(json.dumps(us_base))
    expected["experiment_id"] = "v40_us_01_uncertainty_alpha_gate"
    expected["product"]["lead_blend"]["uncertainty_alpha_gate"] = True
    assert gate == expected

    ramp = parse_experiment_config((CONFIG_DIR / "v40_us_02_scada_ramp_trend.json").read_bytes()).document
    expected = json.loads(json.dumps(us_base))
    expected["experiment_id"] = "v40_us_02_scada_ramp_trend"
    expected["model"]["params"]["scada_ramp_trend_features"] = True
    assert ramp == expected

    invalid = json.loads((CONFIG_DIR / "v35_d1_02b_season_only.json").read_text())
    invalid["model"]["weather_regime_features"] = True
    with pytest.raises(ValueError, match="Weather regime features"):
        parse_experiment_config(json.dumps(invalid).encode())
    invalid = json.loads(MED_BASE.read_text())
    invalid["data"]["ifs_ens"].pop("spatial_context")
    invalid["data"]["ifs_ens"].pop("local_wind_correction")
    invalid["data"]["ifs_ens"].pop("site_wind_model")
    invalid["data"]["ifs_ens"].pop("local_wind_blend")
    invalid["model"]["weather_regime_features"] = True
    with pytest.raises(ValueError, match="Weather regime features"):
        parse_experiment_config(json.dumps(invalid).encode())

    invalid = json.loads(json.dumps(us_base))
    invalid["product"]["lead_blend"]["uncertainty_alpha_gate"] = True
    invalid["data"].pop("ifs_ens_rolling_snapshot")
    invalid["data"].pop("ifs_ens_rolling_spatial")
    with pytest.raises(ValueError, match="Uncertainty alpha gate"):
        parse_experiment_config(json.dumps(invalid).encode())

    invalid = json.loads(json.dumps(us_base))
    invalid["model"]["params"]["scada_ramp_trend_features"] = True
    invalid["product"]["lags"] = [1, 2, 3, 6]
    with pytest.raises(ValueError, match="SCADA ramp trend"):
        parse_experiment_config(json.dumps(invalid).encode())


def _regime_inputs(days=12):
    rng = np.random.default_rng(41)
    ifs = np.empty((days, 36, 12), dtype=float)
    ifs[..., 0] = rng.normal(3., 1., (days, 36))
    ifs[..., 1] = rng.normal(1., .7, (days, 36))
    ifs[..., 2] = np.hypot(ifs[..., 0], ifs[..., 1]) + rng.uniform(0., 2., (days, 36))
    ifs[..., 3] = rng.uniform(.5, 3., (days, 36))
    for channel in range(4, 12):
        ifs[..., channel] = rng.normal(0., .5, (days, 36))
    ifs[:, :6, :] = np.nan
    ifs[:, 30:, :] = np.nan
    gfs = np.column_stack((
        rng.uniform(2., 10., days * 24),
        rng.uniform(0., 360., days * 24),
    ))
    return ifs, gfs


def test_weather_regime_centers_use_only_training_forecasts_and_probabilities_are_valid():
    ifs, gfs = _regime_inputs()
    variables = ["wind_speed_100m", "wind_direction_100m"]
    mask = np.zeros(len(ifs), dtype=bool)
    mask[:8] = True
    descriptors = daily_regime_descriptors(ifs, gfs, variables)
    assert descriptors.shape == (len(ifs), len(WEATHER_REGIME_FEATURE_NAMES))
    probabilities, record = weather_regime_probabilities(ifs, gfs, variables, mask)
    assert probabilities.shape == (len(ifs), 3)
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1., atol=1e-12)
    assert record["training_days"] == 8
    assert record["clusters"] == 3

    # Changing validation-period forecast weather or SCADA labels cannot move frozen centers.
    tampered_ifs, tampered_gfs = ifs.copy(), gfs.copy()
    tampered_ifs[mask] = ifs[mask]
    tampered_ifs[~mask] += 500.
    tampered_gfs[8 * 24:] += 200.
    state = fit_regime_clusters(descriptors, mask)
    tampered = daily_regime_descriptors(tampered_ifs, tampered_gfs, variables)
    tampered_state = fit_regime_clusters(tampered, mask)
    np.testing.assert_array_equal(np.asarray(state["centers"]), np.asarray(tampered_state["centers"]))
    np.testing.assert_array_equal(np.asarray(state["feature_mean"]), np.asarray(tampered_state["feature_mean"]))
    np.testing.assert_array_equal(np.asarray(state["feature_std"]), np.asarray(tampered_state["feature_std"]))
    probabilities_changed = regime_probabilities(tampered, state)
    assert np.isfinite(probabilities_changed).all()
    np.testing.assert_allclose(probabilities_changed.sum(axis=1), 1., atol=1e-12)

    # Partially missing issued features are imputed causally from training statistics without NaN.
    missing = ifs.copy()
    missing[9, 12:14, :] = np.nan
    missing_probabilities, _ = weather_regime_probabilities(missing, gfs, variables, mask)
    assert np.isfinite(missing_probabilities).all()
    np.testing.assert_allclose(missing_probabilities.sum(axis=1), 1., atol=1e-12)


def test_weather_regime_default_off_does_not_change_panel_features():
    from windpower.fleet.experiment_training import _day_ahead_panel

    doc = json.loads((CONFIG_DIR / "v33_med_01_d4_oof_weights.json").read_text())
    days = 1
    power = np.full(days * STEPS_PER_DAY, 100.)
    weather = np.tile([6., 180.], (days * 24, 1))
    ifs = np.zeros((days, 36, 12))
    ifs[..., 2] = 6.
    base = _day_ahead_panel(power, weather, doc)
    assert not any(name.startswith("weather_regime") for name in base.feature_names)
    regime = np.tile([.6, .3, .1], (len(power), 1))
    with_regime = _day_ahead_panel(power, weather, doc, weather_regime=regime)
    names = with_regime.matrix_feature_names()
    assert names[-3:] == ("weather_regime_0", "weather_regime_1", "weather_regime_2")
    positions = np.arange(len(power))
    np.testing.assert_array_equal(with_regime.at(positions, None)[:, -3:], regime)
    with pytest.raises(ValueError, match="Weather regime"):
        _day_ahead_panel(power, weather, doc, weather_regime=regime[:10])


def test_uncertainty_alpha_gate_withholds_first_three_leads_and_is_strictly_causal():
    alpha_base = np.linspace(.05, .99, 24)
    z_spread = np.linspace(-3., 3., 80)
    z_vol = np.linspace(3., -3., 80)
    horizons = np.arange(1, 25)
    first, stop = 20, 70
    alpha = ultra_joint.uncertainty_gated_alpha(
        alpha_base, z_spread, z_vol, horizons, first, stop, .09, -.06)
    assert alpha.shape == (24, stop - first, 1)
    times = np.arange(first, stop)
    for lead in range(3):
        np.testing.assert_array_equal(alpha[lead, :, 0], np.full(stop - first, alpha_base[lead]))
    for lead in range(3, 24):
        issues = times - horizons[lead]
        in_range = (issues >= 0) & (issues < len(z_spread))
        clipped = np.clip(issues, 0, len(z_spread) - 1)
        spread_z = np.where(in_range, z_spread[clipped], 0.)
        vol_z = np.where(in_range, z_vol[clipped], 0.)
        expected = np.clip(alpha_base[lead] + .09 * spread_z - .06 * vol_z, 0., 1.)
        np.testing.assert_allclose(alpha[lead, :, 0], expected, rtol=0, atol=1e-12)
    zero = ultra_joint.uncertainty_gated_alpha(
        alpha_base, z_spread, z_vol, horizons, first, stop, 0., 0.)
    for lead in range(24):
        np.testing.assert_array_equal(zero[lead, :, 0], np.full(stop - first, alpha_base[lead]))

    # Six-step volatility at an issue uses only strictly earlier completed SCADA slots.
    power = np.arange(300 * 2, dtype=float).reshape(300, 2) % 100
    spread = np.linspace(-1., 1., 300)
    z_spread_a, z_vol_a, record = ultra_joint._uncertainty_z_series(power, spread, 0, 200)
    assert np.isfinite(z_spread_a).all() and np.isfinite(z_vol_a).all()
    assert z_spread_a.min() >= -3. and z_spread_a.max() <= 3.
    assert z_vol_a.min() >= -3. and z_vol_a.max() <= 3.
    issue = 210
    changed = power.copy()
    changed[issue:] += 5000.
    changed_spread = spread.copy()
    changed_spread[200:] += 1000.
    z_spread_b, z_vol_b, record_b = ultra_joint._uncertainty_z_series(changed, changed_spread, 0, 200)
    np.testing.assert_array_equal(z_vol_a[:issue + 1], z_vol_b[:issue + 1])
    assert record["spread"] == record_b["spread"]
    assert record["volatility"] == record_b["volatility"]


def test_uncertainty_alpha_gate_uses_training_oof_only_and_default_off_is_bitwise_equivalent(monkeypatch):
    # OOF beta search ignores validation-period SCADA and ties fall back to the smallest L2 norm.
    days, turbines = 8, 2
    power = np.full((days * STEPS_PER_DAY, turbines), 100.)
    horizons = np.arange(1, 25)
    folds = (
        FitWindow(slice(0, 2 * STEPS_PER_DAY), None, slice(0, 2 * STEPS_PER_DAY)),
        FitWindow(slice(0, 4 * STEPS_PER_DAY), None, slice(2 * STEPS_PER_DAY, 4 * STEPS_PER_DAY)),
    )
    stop = 4 * STEPS_PER_DAY
    rng = np.random.default_rng(7)
    persistence = rng.uniform(50., 150., (24, stop, turbines))
    modeled = persistence.copy()
    alpha_base = np.linspace(.05, .99, 24)
    spread = np.linspace(-1., 1., len(power))
    z_spread, z_vol, _ = ultra_joint._uncertainty_z_series(power, spread, 0, stop)
    beta_spread, beta_vol, record = ultra_joint.fit_uncertainty_betas(
        None, power, persistence, modeled, folds, alpha_base, z_spread, z_vol, horizons)
    assert (beta_spread, beta_vol) == (0., 0.)
    assert record["oof_complete_days"] == 4
    changed = power.copy()
    changed[stop:] = 99999.
    beta_changed = ultra_joint.fit_uncertainty_betas(
        None, changed, persistence, modeled, folds, alpha_base, z_spread, z_vol, horizons)[:2]
    assert beta_changed == (beta_spread, beta_vol)

    # Disabled gate path is bitwise equivalent to omitting the switch.
    base_doc = json.loads(US_BASE.read_text())
    explicit = json.loads(json.dumps(base_doc))
    explicit["product"]["lead_blend"]["uncertainty_alpha_gate"] = False
    config = parse_experiment_config(json.dumps(base_doc).encode())
    config_false = parse_experiment_config(json.dumps(explicit).encode())
    schedule = (FitWindow(slice(0, 144), None, slice(144, 168)),)
    maps = (rng.uniform(10., 100., (24, 24, 2)), rng.uniform(10., 100., (24, 24, 2)))

    def fake_maps(config, power, weather, schedule, horizons, **kwargs):
        return maps[0], maps[1], [{}]

    monkeypatch.setattr(ultra_joint, "_forecast_maps", fake_maps)
    monkeypatch.setattr(ultra_joint, "training_capacity_kw", lambda values: 200.)
    small_power = np.full((168, 2), 80.)
    first = ultra_joint.fit_ultra_joint(
        config, small_power, schedule, None, ULTRA_LEADS, np.arange(1, 25))
    second = ultra_joint.fit_ultra_joint(
        config_false, small_power, schedule, None, ULTRA_LEADS, np.arange(1, 25))
    for lead in ULTRA_LEADS:
        np.testing.assert_array_equal(first[lead].turbines_kw, second[lead].turbines_kw)


def test_scada_ramp_trend_channels_are_causal_and_default_off_is_unchanged():
    steps, turbines = 40, 2
    power = (np.arange(steps)[:, None] * np.array([10., 20.])[None, :]).astype(float)
    capacity = np.array([100., 100.])
    issues = np.array([10, 14])
    base, _, _ = ultra_joint.joint_issue_inputs(power, issues, [1, 2, 3, 6], capacity)
    explicit_off, _, _ = ultra_joint.joint_issue_inputs(
        power, issues, [1, 2, 3, 6], capacity, ramp_trend_channels=False)
    np.testing.assert_array_equal(base, explicit_off)
    history, _, _ = ultra_joint.joint_issue_inputs(
        power, issues, [1, 2, 3, 6], capacity, ramp_trend_channels=True)
    assert history.shape[-1] == base.shape[-1] + 3
    extra = history[:, :, -3:]
    for row, issue in enumerate(issues):
        normalized = power / capacity[None, :]
        slope_30 = (normalized[issue - 1] - normalized[issue - 4]) / 3.
        slope_60 = (normalized[issue - 1] - normalized[issue - 7]) / 6.
        volatility = np.std(normalized[issue - 6:issue], axis=0)
        np.testing.assert_allclose(extra[row, :, 0], slope_30)
        np.testing.assert_allclose(extra[row, :, 1], slope_60)
        np.testing.assert_allclose(extra[row, :, 2], volatility)
    changed = power.copy()
    changed[14:] += 5000.
    observed, _, _ = ultra_joint.joint_issue_inputs(
        changed, issues, [1, 2, 3, 6], capacity, ramp_trend_channels=True)
    # Both issues see only completed slots strictly before their own cutoff.
    np.testing.assert_array_equal(observed, history)
    with pytest.raises(ValueError, match="seven strictly pre-issue"):
        ultra_joint.joint_issue_inputs(power, np.array([6]), [1, 2, 3, 6], capacity,
                                       ramp_trend_channels=True)

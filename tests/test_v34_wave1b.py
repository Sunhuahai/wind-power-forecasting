from datetime import date, datetime, timedelta
import json
from pathlib import Path

import numpy as np
import pytest

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet import experiment
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.experiment_training import FeaturePanel, FitWindow, _fit_model, _fit_turbine_window
from windpower.fleet.models import monotone_wind_speed_constraints, PRIMARY_SCALAR_WIND_SPEED_FEATURES
from windpower.fleet.temporal_weighting import temporal_sample_weight, validate_temporal_weighting

CONFIG_DIR = Path("configs/experiments")
BASE = CONFIG_DIR / "v32_d1_02_aifs12z_18z_both.json"


def test_temporal_weighting_prefers_same_season_and_has_mean_one():
    settings = {"tau_fast_days": 60, "tau_slow_days": 365, "season_sigma_days": 30,
                "season_beta": 1.0, "floor_mix": 0.10}
    origin = date(2024, 1, 1)
    cutoff = 400
    # cutoff is 2025-02-04 (DOY 35): day 35 is one year earlier, day 220 is opposite season.
    weights = temporal_sample_weight(np.array([35, 220]), cutoff, origin, settings)
    assert weights.mean() == pytest.approx(1.0)
    assert weights[0] > 5.0 * weights[1]
    mild = {"tau_fast_days": 90, "tau_slow_days": 730, "season_sigma_days": 45,
            "season_beta": 0.5, "floor_mix": 0.25}
    mild_weights = temporal_sample_weight(np.array([35, 220]), cutoff, origin, mild)
    assert mild_weights.mean() == pytest.approx(1.0)
    assert mild_weights[0] > 1.5 * mild_weights[1]

    # Weight only depends on target days and the training cutoff; future rows never enter.
    expected = temporal_sample_weight(np.array([100, 120, 140]), 150, origin, settings)
    tampered = temporal_sample_weight(np.array([100, 120, 140]), 150, origin, settings)
    np.testing.assert_array_equal(expected, tampered)
    with pytest.raises(ValueError, match="time scales"):
        validate_temporal_weighting(settings | {"tau_fast_days": 0.})
    with pytest.raises(ValueError, match="floor_mix"):
        validate_temporal_weighting(settings | {"floor_mix": 1.1})


def test_temporal_weighting_default_off_is_bit_identical_and_uses_training_cutoff(monkeypatch):
    raw = json.loads((CONFIG_DIR / "d1_gfs18z_lgbm_baseline.json").read_text())
    settings = raw["model"] | {"params": {"n_estimators": 8, "min_child_samples": 5, "random_state": 7,
                                          "n_jobs": 1, "verbosity": -1}}
    rng = np.random.default_rng(11)
    features = rng.normal(size=(120, 4))
    power = rng.uniform(100., 900., 120)
    legacy = _fit_model(settings, 1000., (features, power), None)
    off = _fit_model(settings | {"temporal_sample_weighting": None}, 1000., (features, power), None)
    np.testing.assert_array_equal(legacy.predict(features), off.predict(features))

    # Capture weights passed for a per-turbine LightGBM window.
    captured = {}

    class Dummy:
        downweighted_points_ = 0

    def fake_fit(model_settings, capacity, train, inner, *, profile=None, multiplier=None,
                 sample_weight=None, validation_sample_weight=None, temporal_weight=None,
                 validation_temporal_weight=None, feature_names=None):
        captured.update(temporal_weight=temporal_weight, feature_names=feature_names)
        return Dummy()

    monkeypatch.setattr("windpower.fleet.experiment_training._fit_model", fake_fit)
    count = 30 * STEPS_PER_DAY
    power = 500. + np.arange(count) * 0.01
    panel = FeaturePanel(np.ones((count, 2)), np.empty((0, 0)), 0, np.ones(count, bool), power,
                         feature_names=("gfs_wind_speed", "power_lag_48h"))
    window = FitWindow(slice(0, 20 * STEPS_PER_DAY), None, slice(22 * STEPS_PER_DAY, count))
    temporal = {"tau_fast_days": 60, "tau_slow_days": 365, "season_sigma_days": 30,
                "season_beta": 1.0, "floor_mix": 0.10}
    result_settings = settings | {"temporal_sample_weighting": temporal}
    _fit_turbine_window(result_settings, panel, window, None, origin=date(2025, 1, 1))
    positions = panel.label_positions(window.training)
    expected = temporal_sample_weight(positions // STEPS_PER_DAY, 19, date(2025, 1, 1), temporal)
    np.testing.assert_allclose(captured["temporal_weight"], expected)
    assert captured["feature_names"] is None

    # Future target labels after the training window cannot change the temporal weights.
    altered = power.copy()
    altered[20 * STEPS_PER_DAY:] = 9000.
    panel2 = FeaturePanel(np.ones((count, 2)), np.empty((0, 0)), 0, np.ones(count, bool), altered,
                          feature_names=("gfs_wind_speed", "power_lag_48h"))
    _fit_turbine_window(result_settings, panel2, window, None, origin=date(2025, 1, 1))
    np.testing.assert_allclose(captured["temporal_weight"], expected)


def test_temporal_weighting_configs_and_validation():
    for name, expected in (
        ("v34_d1_04a_seasonal_kernel_weight", (60, 365, 30, 1.0, 0.10)),
        ("v34_d1_04b_seasonal_kernel_mild", (90, 730, 45, 0.5, 0.25)),
    ):
        cfg = parse_experiment_config((CONFIG_DIR / f"{name}.json").read_bytes()).document
        settings = cfg["model"]["temporal_sample_weighting"]
        assert (settings["tau_fast_days"], settings["tau_slow_days"], settings["season_sigma_days"],
                settings["season_beta"], settings["floor_mix"]) == expected
        assert cfg["model"]["ensemble"]["members"][0]["temporal_sample_weighting"] == settings
    raw = json.loads(BASE.read_text())
    raw["model"]["ensemble"]["members"][0]["temporal_sample_weighting"] = {
        "tau_fast_days": 60, "tau_slow_days": 365, "season_sigma_days": 30,
        "season_beta": 1.0, "floor_mix": 0.1,
    }
    assert parse_experiment_config(json.dumps(raw).encode()).document["model"]["ensemble"]["members"][0]
    raw["model"]["temporal_sample_weighting"] = {
        "tau_fast_days": 60, "tau_slow_days": 365, "season_sigma_days": 30,
        "season_beta": 1.0, "floor_mix": 0.1,
    }
    raw["model"]["temporal_sample_weighting"].pop("floor_mix")
    with pytest.raises(ValueError):
        parse_experiment_config(json.dumps(raw).encode())


def test_dab_debias_cold_start_causality_and_clipping():
    days = 20
    start, stop = date(2025, 1, 1), date(2025, 1, 21)
    windows = {
        "train_start": "2025-01-01", "train_end_exclusive": "2025-01-18",
        "validation_start": "2025-01-18", "validation_end_exclusive": "2025-01-21",
    }
    observed_hourly = np.full((days, 24), 8.0)
    observed = np.repeat(observed_hourly.reshape(-1), 6)[:, None] * np.ones((1, 2))
    speed = observed_hourly - 2.0
    theta = np.radians(35.)
    oper = np.full((days, 36, 3), np.nan)
    oper[:, 6:30, 0] = speed * np.cos(theta)
    oper[:, 6:30, 1] = speed * np.sin(theta)
    oper[:, 6:30, 2] = speed

    corrected, audit = experiment._causal_debias_oper(
        oper, observed, start, stop, windows, mode="scalar", causal_debias_mode="dab")
    assert audit["causal_debias_mode"] == "dab"
    assert audit["daily_bias_ms"][13] == 0.0
    assert audit["valid_days"][13] == 13
    assert audit["daily_bias_ms"][14] == pytest.approx(2.0)
    assert audit["valid_days"][14] == 14
    np.testing.assert_array_equal(corrected[13], oper[13])
    expected_speed = speed[14] + 2.0
    np.testing.assert_allclose(corrected[14, 6:30, 2], expected_speed)
    np.testing.assert_allclose(corrected[14, 6:30, 0] / expected_speed, np.cos(theta))
    np.testing.assert_allclose(corrected[14, 6:30, 1] / expected_speed, np.sin(theta))

    # Tampering target day D or D-1 after the 09:00 cutoff cannot alter D's bias.
    changed = observed.copy()
    cutoff = (16 - 1) * 24 + 8
    changed[cutoff * 6:] += 25.
    corrected_changed, audit_changed = experiment._causal_debias_oper(
        oper, changed, start, stop, windows, mode="scalar", causal_debias_mode="dab")
    np.testing.assert_array_equal(corrected_changed[:17], corrected[:17])
    assert audit_changed["daily_bias_ms"][16] == pytest.approx(audit["daily_bias_ms"][16])
    assert audit_changed["daily_bias_ms"][17] != audit["daily_bias_ms"][17]

    # Clipping at +/-3 and the default window_mean path stays bit-identical to the historical alias.
    huge = np.full((days * STEPS_PER_DAY, 2), 30.)
    clipped, clipped_audit = experiment._causal_debias_oper(
        oper, huge, start, stop, windows, causal_debias_mode="dab")
    assert clipped_audit["daily_bias_ms"][14] == pytest.approx(3.0)
    default_corrected, default_audit = experiment._causal_debias_oper(oper, observed, start, stop, windows)
    alias_corrected, alias_audit = experiment._causal_debias_aifs(oper, observed, start, stop, windows)
    np.testing.assert_array_equal(default_corrected, alias_corrected)
    assert default_audit["daily_bias_ms"] == alias_audit["daily_bias_ms"]
    assert default_audit["causal_debias_mode"] == "window_mean"
    with pytest.raises(ValueError, match="causal_debias_mode"):
        experiment._causal_debias_oper(oper, observed, start, stop, windows, causal_debias_mode="bad")


def test_dab_config_requires_enabled_debias_source():
    cfg = parse_experiment_config((CONFIG_DIR / "v34_d1_05a_dab_debias.json").read_bytes())
    assert cfg.document["data"]["causal_debias_mode"] == "dab"
    raw = json.loads(BASE.read_text())
    raw["data"]["causal_debias_mode"] = "dab"
    raw["data"]["aifs_single_12z_causal_debias"] = False
    raw["data"]["aifs_single_18z_causal_debias"] = False
    with pytest.raises(ValueError, match="causal_debias_mode='dab'"):
        parse_experiment_config(json.dumps(raw).encode())


def test_online_wale_laf_weights_guardrails_causality_and_fallback():
    days = 40
    rng = np.random.default_rng(23)
    observed = rng.uniform(3.0, 12.0, (days, 24))
    aifs12 = np.zeros((days, 36, 3))
    aifs18 = np.zeros((days, 36, 3))
    aifs12[:, 6:30, 2] = observed - rng.normal(0.0, 0.2, (days, 24))
    aifs18[:, 6:30, 2] = observed - rng.normal(0.0, 1.5, (days, 24))
    weights, valid_days = experiment._wale_laf_daily_weights(
        aifs12, aifs18, observed, issue_days_before=1)
    assert weights.shape == (days, 2)
    assert valid_days[14] == 14
    assert weights[14].sum() == pytest.approx(0.5)
    assert np.all(weights >= 0.15 - 1e-12) and np.all(weights <= 0.35 + 1e-12)
    # The 12Z source has much lower MSE and hits the upper guardrail.
    assert weights[-1] == pytest.approx([0.35, 0.15], abs=1e-9)
    assert np.allclose(weights[:14], [0.25, 0.25])  # cold-start fallback

    # Strict causality: tamper observed at/after D-1 09:00 and target D for D=30.
    target = 30
    cutoff_hour = (target - 1) * 24 + 8
    tampered = observed.copy()
    flat = tampered.reshape(-1)
    flat[cutoff_hour:] += 50.
    altered, _ = experiment._wale_laf_daily_weights(
        aifs12, aifs18, tampered, issue_days_before=1)
    np.testing.assert_array_equal(weights[:target], altered[:target])
    assert not np.allclose(weights[target + 1:], altered[target + 1:])

    # Too few valid days falls back to equal 0.25/0.25.
    sparse = observed.copy()
    sparse[:20] = np.nan
    sparse_weights, _ = experiment._wale_laf_daily_weights(
        aifs12, aifs18, sparse, issue_days_before=1)
    assert np.allclose(sparse_weights[:28], [0.25, 0.25])


def test_wale_laf_config_and_mode_audit(monkeypatch):
    cfg = parse_experiment_config((CONFIG_DIR / "v34_d1_05b_online_wale_laf.json").read_bytes())
    assert cfg.document["data"]["ifs_ens"]["local_wind_aifs_blend"] == "laf_wale"
    raw = json.loads((CONFIG_DIR / "v33_d1_02_laf_analogue_blend.json").read_text())
    raw["data"]["ifs_ens"]["local_wind_aifs_blend"] = "laf_wale"
    raw["data"].pop("aifs_single_18z_causal_debias")
    raw["data"]["aifs_single_18z_causal_debias"] = False
    with pytest.raises(ValueError, match="LAF blending"):
        parse_experiment_config(json.dumps(raw).encode())


def test_monotone_wind_speed_constraints_only_select_primary_scalar_speed():
    names = [
        "gfs_wind_speed", "gfs_wind_speed_sin_direction", "gfs_wind_speed_cos_direction",
        "power_lag_48h", "ifs_ens_u", "ifs_ens_v", "ifs_ens_wind_speed", "ifs_ens_wind_spread",
        "ifs_ens_wind_p10", "ifs_ens_wind_p90", "aifs_single_12z_u", "aifs_single_12z_v",
        "aifs_single_12z_wind_speed", "local_ifs_wind_speed", "local_ifs_turbine_F01_wind_speed",
        "cross_source_wind_delta_abs", "gfs_18z_minus_12z_speed100", "local_ifs_flow_channel_0",
    ]
    constraints, selected = monotone_wind_speed_constraints(names)
    expected = {"gfs_wind_speed", "ifs_ens_wind_speed", "aifs_single_12z_wind_speed",
                "local_ifs_wind_speed", "local_ifs_turbine_F01_wind_speed"}
    assert set(selected) == expected
    assert all(value == (1 if name in expected else 0)
               for name, value in zip(names, constraints, strict=True))
    assert "gfs_wind_speed" in PRIMARY_SCALAR_WIND_SPEED_FEATURES


def test_monotone_constraints_reach_lightgbm_and_are_logged(tmp_path, capsys, monkeypatch):
    from windpower.fleet import experiment_training as training

    raw = json.loads((CONFIG_DIR / "v34_d1_06_lgbm_monotone_wind.json").read_text())
    cfg = parse_experiment_config(json.dumps(raw).encode())
    assert cfg.document["model"]["monotone_wind_speed_constraints"] is True
    settings = raw["model"] | {"params": {"n_estimators": 8, "min_child_samples": 5, "random_state": 7,
                                          "n_jobs": 1, "verbosity": -1}}
    rng = np.random.default_rng(31)
    features = np.column_stack((
        rng.uniform(0., 15., 160), rng.uniform(-5., 5., 160), rng.uniform(0., 500., 160),
    ))
    power = np.clip(features[:, 0] * 80. + rng.normal(0., 10., 160), 0., None)
    names = ("gfs_wind_speed", "gfs_wind_speed_sin_direction", "power_lag_48h")
    model = _fit_model(settings, 1000., (features, power), None, feature_names=names)
    params = model.booster_.params
    constraints = params.get("monotone_constraints")
    assert constraints is not None
    assert str(constraints) in ("[1, 0, 0]", "[1,0,0]", "[1 0 0]")

    baseline = _fit_model(settings | {"monotone_wind_speed_constraints": False}, 1000.,
                          (features, power), None, feature_names=names)
    assert "monotone_constraints" not in baseline.booster_.params

    raw["model"]["ensemble"]["members"][0]["monotone_wind_speed_constraints"] = True
    with pytest.raises(ValueError, match="require a LightGBM"):
        parse_experiment_config(json.dumps(raw).encode())


def test_ensemble_feature_names_align_for_reference_and_dropped_12z_inputs():
    from dataclasses import replace
    from windpower.fleet.experiment_training import (
        _day_ahead_panel, _drop_operational_12z_channels, _ensemble_input_feature_names,
        _ifs_channel_layout,
    )

    raw = json.loads((CONFIG_DIR / "v34_d1_04a_seasonal_kernel_weight.json").read_text())
    cfg = parse_experiment_config(json.dumps(raw).encode())
    document = cfg.document
    base, operational, local = _ifs_channel_layout(cfg)
    full_names = _ensemble_input_feature_names(document)
    assert (base, operational, local) == (12, 9, 11)
    assert len(full_names) == base + operational + local
    reference_names = _ensemble_input_feature_names(document, base + operational)
    assert reference_names == full_names[:-local]
    assert len(reference_names) == 27 - 6

    member_document = document | {"model": document["model"]["ensemble"]["members"][0]}
    assert member_document["model"]["drop_operational_12z"] is True
    member = replace(cfg, document=member_document)
    days = 3
    full_weather = np.full((days, 36, base + operational + local), 5.)
    dropped_weather = _drop_operational_12z_channels(member, full_weather)
    dropped_names = _ensemble_input_feature_names(member_document, dropped_weather.shape[-1])
    assert dropped_weather.shape == (days, 36, base + local)
    assert len(dropped_names) == base + local
    assert dropped_names[:base] == full_names[:base]
    assert dropped_names[base:] == full_names[base + operational:]

    def panel(weather, panel_document=document):
        hourly = np.repeat(weather[:, 6:30].reshape(-1, weather.shape[-1]), 6, axis=0)
        gfs = np.column_stack((np.full((days * 24, 1), 6.), np.full((days * 24, 1), 90.)))
        power = np.linspace(100., 800., days * STEPS_PER_DAY)
        return _day_ahead_panel(power, gfs, panel_document, issue_days_before=1, ifs_core=hourly)

    reference_weather = full_weather[..., :base + operational]
    assert document["model"].get("monotone_wind_speed_constraints", False) is False
    for weather, names, panel_document in (
            (full_weather, full_names, document), (reference_weather, reference_names, document),
            (dropped_weather, dropped_names, member_document)):
        result = panel(weather, panel_document)
        expected = ("gfs_wind_speed", "gfs_wind_speed_sin_direction", "gfs_wind_speed_cos_direction",
                    "power_lag_48h", "time_of_day_sin", "time_of_day_cos", *names)
        assert result.base.shape[1] == len(expected)
        assert result.matrix_feature_names() == expected

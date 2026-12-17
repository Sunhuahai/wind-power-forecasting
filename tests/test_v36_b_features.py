import json
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pytest

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet import experiment, experiment_training
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.experiment_training import DayAheadForecast, FitWindow
from windpower.fleet.features import local_ifs_wind
from windpower.fleet.gfs_spatial import upwind_lag_features
from windpower.fleet.site_wind import (
    _deviation_predictions, _sector_terrain_features, _sector_terrain_lookup, fit_site_wind,
)

CONFIG_DIR = Path("configs/experiments")


def _direction_to_uv(direction):
    radians = np.deg2rad(direction)
    return -np.sin(radians), -np.cos(radians)


def test_sector_terrain_lookup_circular_smoothing_and_eb_shrink():
    days, turbines = 5, 3
    periods = [(15., 8, 1.10), (45., 8, 0.90), (345., 4, 1.50), (105., 4, 0.80)]
    ifs = np.zeros((days, 36, 6))
    hourly = np.zeros((days, 24, turbines))
    for day in range(days):
        for hour in range(24):
            offset = 0
            for direction, count, ratio in periods:
                if offset <= hour < offset + count:
                    u, v = _direction_to_uv(direction)
                    ifs[day, 6 + hour, :3] = [u, v, 1.]
                    # Fleet mean is exactly 1.0 so turbine ratios equal these entries.
                    hourly[day, hour] = [ratio, (turbines - ratio) / (turbines - 1),
                                         (turbines - ratio) / (turbines - 1)]
                    break
                offset += count
    # Non-target context hours still carry a valid direction but must not be used.
    ifs[:, :6, :3] = [0., 1., 1.]
    ifs[:, 30:, :3] = [0., 1., 1.]
    lookup, counts = _sector_terrain_lookup(ifs, hourly)
    np.testing.assert_array_equal(counts[0], [40, 40, 0, 20, 0, 0, 0, 0, 0, 0, 0, 20])
    raw = np.ones(12)
    raw[[0, 1, 3, 11]] = [1.10, 0.90, 0.80, 1.50]
    smoothed = 0.2 * np.roll(raw, 1) + 0.6 * raw + 0.2 * np.roll(raw, -1)
    weight = counts[0] / (counts[0] + 50.)
    expected = 1. + weight * (smoothed - 1.)
    np.testing.assert_allclose(lookup[0], expected, rtol=0, atol=1e-12)
    # Circular wraparound: sector 0 borrows from sector 11 and empty sectors stay at 1.0.
    assert lookup[0, 0] != pytest.approx(1. + weight[0] * (1.10 - 1.))
    np.testing.assert_allclose(lookup[0, [2, 4, 5, 6, 7, 8, 9, 10]], 1.)

    speedup, prior = _sector_terrain_features(ifs, np.full((days, 36), 4.), lookup)
    assert speedup.shape == (days, 36, turbines) and prior.shape == speedup.shape
    sectors = np.array([0] * 8 + [1] * 8 + [11] * 4 + [3] * 4)
    expected_speedup = np.broadcast_to(lookup[:, sectors].T[None, :, :], (days, 24, turbines))
    np.testing.assert_allclose(speedup[:, 6:30], expected_speedup)
    np.testing.assert_allclose(prior[:, 6:30], expected_speedup * 4.)


def test_sector_terrain_features_apply_lookup_by_forecast_direction():
    days, turbines = 1, 2
    ifs = np.zeros((days, 36, 6))
    directions = np.array([15., 45., 75., 105., 135., 165., 195., 225.,
                           255., 285., 315., 345.])
    for hour, direction in enumerate(directions):
        u, v = _direction_to_uv(direction)
        ifs[0, hour, :3] = [u, v, 3.]
    ifs[0, 12:, :3] = [*_direction_to_uv(15.), 3.]
    lookup = np.stack((np.arange(12) + 1., (np.arange(12) + 1.) * 2.))
    base = np.full((days, 36), 5.)
    speedup, prior = _sector_terrain_features(ifs, base, lookup)
    np.testing.assert_allclose(speedup[0, :12], lookup.T)
    np.testing.assert_allclose(prior[0, :12], lookup.T * 5.)
    np.testing.assert_allclose(speedup[0, 12:], np.broadcast_to(lookup[:, 0], (24, 2)))

    bad = ifs.copy()
    bad[0, 3, :2] = [0., 0.]
    speedup_bad, prior_bad = _sector_terrain_features(bad, base, lookup)
    assert np.isnan(speedup_bad[0, 3]).all() and np.isnan(prior_bad[0, 3]).all()


def test_sector_terrain_speedup_is_strictly_in_fold_and_optional():
    days, turbines = 10, 3
    ifs = np.zeros((days, 36, 6))
    sectors = np.arange(24) // 2
    for hour, sector in enumerate(sectors):
        u, v = _direction_to_uv(sector * 30. + 15.)
        ifs[:, 6 + hour, :3] = [u, v, 5.]
    ratios = 1. + 0.05 * sectors
    hourly = np.zeros((days, 24, turbines))
    hourly[..., 0] = ratios[None, :]
    hourly[..., 1:] = ((turbines - ratios[None, :]) / (turbines - 1))[..., None]
    target = np.zeros((days, 24, turbines))
    target[..., 0] = ratios[None, :] - 1.
    target[..., 1:] = -0.5 * (ratios[None, :, None] - 1.) - 0.1
    features = np.zeros((days, 36, 4))
    fold = (0, 7, 8, 10)
    base_wind = np.full((days, 36), 5.)
    params = {"sector_terrain_speedup": True, "deviation_model": "ridge", "deviation_ridge_alpha": 1.}
    clean = {"n_estimators": 8, "num_leaves": 4, "learning_rate": 0.1,
             "min_child_samples": 4, "random_state": 1, "n_jobs": 1, "verbosity": -1}
    baseline = _deviation_predictions(features, target, (fold,), params, clean,
                                      ifs=ifs, hourly=hourly, base_wind=base_wind)
    future = hourly.copy()
    future[7:] = 9.
    changed = _deviation_predictions(features, target, (fold,), params, clean,
                                     ifs=ifs, hourly=future, base_wind=base_wind)
    np.testing.assert_equal(changed[8:10], baseline[8:10])
    earlier = hourly.copy()
    earlier[6] = 2.
    altered = _deviation_predictions(features, target, (fold,), params, clean,
                                     ifs=ifs, hourly=earlier, base_wind=base_wind)
    assert not np.array_equal(altered[8:10], baseline[8:10])

    # Default-off is bitwise compatible with the legacy deviation model.
    config = json.loads((CONFIG_DIR / "v12_d1_01_site_wind.json").read_text())
    settings = config["data"]["ifs_ens"]["site_wind_model"]
    settings["params"].update({"deviation_only": True})
    weather = np.full((days, 36, 12), 4.)
    wind = np.broadcast_to(6. + np.arange(turbines) * .2, (days * STEPS_PER_DAY, turbines)).copy()
    window = (FitWindow(slice(0, 7 * STEPS_PER_DAY), None, slice(8 * STEPS_PER_DAY, 10 * STEPS_PER_DAY)),)
    analogue = local_ifs_wind(weather[..., :6], wind)
    legacy = fit_site_wind(weather, analogue, wind, window, settings)[0]
    explicit = json.loads(json.dumps(settings))
    explicit["params"]["sector_terrain_speedup"] = False
    np.testing.assert_equal(fit_site_wind(weather, analogue, wind, window, explicit)[0], legacy)
    enabled = json.loads(json.dumps(settings))
    enabled["params"]["sector_terrain_speedup"] = True
    result, _ = fit_site_wind(weather, analogue, wind, window, enabled)
    assert result.shape == legacy.shape and np.isfinite(result[8:, 6:30]).all()

    cfg = parse_experiment_config((CONFIG_DIR / "v36_d1_03_terrain_sector_speedup.json").read_bytes())
    assert cfg.document["data"]["ifs_ens"]["site_wind_model"]["params"]["sector_terrain_speedup"] is True
    invalid = json.loads((CONFIG_DIR / "v36_d1_03_terrain_sector_speedup.json").read_text())
    invalid["data"]["ifs_ens"]["site_wind_model"]["params"].pop("deviation_only")
    with pytest.raises(ValueError, match="deviations"):
        parse_experiment_config(json.dumps(invalid).encode())


def test_gfs_upwind_lag_direction_selection_and_lags():
    hours = 4
    tiles = np.zeros((hours, 3, 3, 2))
    tiles[..., 1, 1, :] = [0., 5.]  # Wind blowing north: inflow comes from the south.
    tiles[..., 2, 1, :] = np.array([[0., 6.], [0., 7.], [0., 8.], [0., 9.]])
    tiles[..., 0, 1, :] = [0., 30.]
    tiles[..., 1, 0, :] = [30., 0.]
    tiles[..., 1, 2, :] = [-30., 0.]
    features = upwind_lag_features(tiles)
    assert features.shape == (hours, 2)
    np.testing.assert_allclose(features[0], [np.nan, np.nan], equal_nan=True)
    np.testing.assert_allclose(features[1], [1., np.nan], equal_nan=True)
    np.testing.assert_allclose(features[2], [2., 1.])
    np.testing.assert_allclose(features[3], [3., 2.])

    # West wind selects the west neighbour; diagonal inflow selects the opposite diagonal cell.
    for u, v, row, col in [(5., 0., 1, 0), (5. / np.sqrt(2), 5. / np.sqrt(2), 2, 0),
                           (-5. / np.sqrt(2), -5. / np.sqrt(2), 0, 2)]:
        other = np.zeros((hours, 3, 3, 2))
        other[..., 1, 1, :] = [u, v]
        speed = np.hypot(u, v)
        factors = np.array([6., 7., 8., 9.])
        neighbor = np.stack((u / speed * factors, v / speed * factors), axis=-1)
        other[:, row, col, :] = neighbor
        result = upwind_lag_features(other)
        np.testing.assert_allclose(result[1:, 0], [1., 2., 3.], rtol=0, atol=1e-12)
        np.testing.assert_allclose(result[2:, 1], [1., 2.], rtol=0, atol=1e-12)


def test_gfs_upwind_lag_boundary_fallback_and_default_off():
    hours = 4
    tiles = np.full((hours, 3, 3, 2), np.nan)
    tiles[..., 1, 1, :] = [0., 5.]
    # Missing upwind neighbour falls back to the centre cell at the same lag.
    features = upwind_lag_features(tiles)
    np.testing.assert_allclose(features[2:], 0.)
    # Zero/non-finite centre wind has no direction: fall back to centre cell.
    zero = np.zeros((hours, 3, 3, 2))
    zero[..., 1, 1, :] = [0., 0.]
    zero[..., 2, 1, :] = [0., 8.]
    np.testing.assert_allclose(upwind_lag_features(zero)[2:], 0.)
    # Every cell missing yields NaN.
    blank = np.full((hours, 3, 3, 2), np.nan)
    assert np.isnan(upwind_lag_features(blank)).all()
    with pytest.raises(ValueError, match="3, 3, 2"):
        upwind_lag_features(np.zeros((hours, 2, 2, 2)))

    base = parse_experiment_config((CONFIG_DIR / "v35_d1_02b_season_only.json").read_bytes())
    assert base.document["features"]["groups"].get("gfs_upwind_lag_features", False) is False
    enabled = parse_experiment_config((CONFIG_DIR / "v36_d1_04_gfs_upwind_lag.json").read_bytes())
    assert enabled.document["features"]["groups"]["gfs_upwind_lag_features"] is True

    config = {**base.document, "model": {"type": "lightgbm", "scope": "per_turbine", "params": {},
                                         "weight_mode": "guangxi_inverse_denominator_squared"}}
    days = 3
    power = np.ones(days * STEPS_PER_DAY)
    weather = np.column_stack((np.full(days * 24, 5.), np.full(days * 24, 180.)))
    plain = experiment_training._day_ahead_panel(power, weather, config)
    upwind = np.stack((np.full((days, 36), 1.), np.full((days, 36), -1.)), axis=-1)
    enriched = experiment_training._day_ahead_panel(power, weather, config, upwind_lag_features=upwind)
    assert enriched.base.shape[1] == plain.base.shape[1] + 2
    assert enriched.feature_names[-2:] == ("gfs_upwind_lag1h_diff", "gfs_upwind_lag2h_diff")
    np.testing.assert_allclose(enriched.base[:, -2:], np.repeat(upwind[:, 6:30], 6, axis=1).reshape(-1, 2))

    invalid = json.loads(json.dumps(enabled.document))
    invalid["data"]["gfs"]["cycle_utc"] = 12
    invalid["data"]["gfs"]["dual_cycle"] = False
    invalid["data"]["gfs"].pop("spatial_context_leads")
    with pytest.raises(ValueError, match="upwind lag"):
        parse_experiment_config(json.dumps(invalid).encode())


def test_fixed_weights_config_validation_and_fixed_blend(monkeypatch):
    cfg = parse_experiment_config((CONFIG_DIR / "v36_d1_06_ensemble_tide_capped.json").read_bytes())
    ensemble = cfg.document["model"]["ensemble"]
    assert ensemble["fixed_weights"] == [0.38, 0.47, 0.15]
    assert "block_days" not in ensemble and "folds" not in ensemble
    raw = json.loads((CONFIG_DIR / "v36_d1_06_ensemble_tide_capped.json").read_text())
    for weights, match in (([0.5, 0.5, 0.5], "sum|Fixed"), ([0.4, 0.6], "match|Fixed"),
                           ([0.4, 0.7, -0.1], "minimum|Fixed")):
        bad = json.loads(json.dumps(raw))
        bad["model"]["ensemble"]["fixed_weights"] = weights
        with pytest.raises(ValueError, match=match):
            parse_experiment_config(json.dumps(bad).encode())

    training_days = 2
    schedule = (FitWindow(slice(0, training_days * STEPS_PER_DAY), None,
                          slice(training_days * STEPS_PER_DAY,
                                (training_days + 1) * STEPS_PER_DAY)),)
    steps = (training_days + 1) * STEPS_PER_DAY
    power = np.ones((steps, 2), dtype=float)
    values = {"lightgbm": 10., "day_transformer": 20., "day_tide": 30.}
    calls = []

    def fake_fit_day_ahead(config, power, weather, schedule, *, online=None, issue_days_before=1,
                           sequence_weather=None, spatial_weather=None, ifs_weather=None,
                           observed_wind=None, upwind_lag_features=None):
        kind = config.document["model"]["type"]
        calls.append(kind)
        return DayAheadForecast(np.full_like(power, values[kind]), None, [{}])

    monkeypatch.setattr(experiment_training, "fit_day_ahead", fake_fit_day_ahead)
    monkeypatch.setattr(experiment_training, "training_oof_schedule",
                        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("OOF scheduled")))
    result = experiment_training._fit_ensemble(
        cfg, power, None, schedule, None, 1, None, None, np.zeros((2, 36, 32)))
    np.testing.assert_allclose(result.turbines_kw, 0.38 * 10. + 0.47 * 20. + 0.15 * 30.)
    calibration = result.fits[0]["ensemble_calibration"]
    assert calibration["weights"] == [0.38, 0.47, 0.15]
    assert calibration["weight_source"] == "fixed_weights"
    assert calls == ["lightgbm", "day_transformer", "day_tide"]


def test_v36_b3_configs_match_champion_except_requested_knobs():
    base = json.loads((CONFIG_DIR / "v35_d1_02b_season_only.json").read_text())
    wide = json.loads((CONFIG_DIR / "v36_d1_05_season_sigma45.json").read_text())
    expected = json.loads(json.dumps(base))
    expected["experiment_id"] = wide["experiment_id"]
    for section in (expected["model"]["temporal_sample_weighting"],
                    expected["model"]["ensemble"]["members"][0]["temporal_sample_weighting"]):
        section.update(season_sigma_days=45, floor_mix=0.15)
    assert wide == expected

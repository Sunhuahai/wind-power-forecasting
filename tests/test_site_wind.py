from datetime import date
import json
from pathlib import Path

import numpy as np
import pytest

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.experiment_training import FitWindow, RETRAIN_SCHEDULES, training_oof_schedule
from windpower.fleet.features import local_ifs_wind
from windpower.fleet.site_wind import fit_site_wind

CONFIG = Path("configs/experiments/v12_d1_01_site_wind.json")


def test_site_wind_hour_labels_and_cutoff():
    days = 10
    weather = np.full((days, 36, 12), 4.)
    weather[:, :6, 2] = 12.
    wind = np.full((days * STEPS_PER_DAY, 10), 6.)
    wind[0, 0] = np.nan
    wind[7 * STEPS_PER_DAY:] = 35.
    params = json.loads(CONFIG.read_bytes())["data"]["ifs_ens"]["site_wind_model"]

    def fit(stop):
        fold = FitWindow(slice(0, stop * STEPS_PER_DAY), None, slice(8 * STEPS_PER_DAY, 10 * STEPS_PER_DAY))
        analogue = local_ifs_wind(weather[..., :6], wind)
        return fit_site_wind(weather, analogue, wind, (fold,), params)

    result, records = fit(7)
    assert records[0]["training_hours"] == 7 * 24 - 1
    assert np.isnan(result[:8]).all()
    np.testing.assert_allclose(result[8:, 6:30], 6.)
    wind[7 * STEPS_PER_DAY + 48:] = 0.
    np.testing.assert_equal(fit(7)[0][8], result[8])
    weather[8, 10, 2] = np.nan
    assert np.isnan(fit(7)[0][8, 10, 0])
    with pytest.raises(ValueError, match="gap"):
        fit(8)


def test_site_wind_per_turbine_deviations_are_demeaned_and_causal():
    days = 10
    weather = np.full((days, 36, 12), 4.)
    wind = np.broadcast_to(6. + np.arange(10) * .2, (days * STEPS_PER_DAY, 10)).copy()
    base_params = json.loads(CONFIG.read_bytes())["data"]["ifs_ens"]["site_wind_model"]
    fold = FitWindow(slice(0, 7 * STEPS_PER_DAY), None, slice(8 * STEPS_PER_DAY, 10 * STEPS_PER_DAY))
    analogue = local_ifs_wind(weather[..., :6], wind)

    def fit(extra):
        params = json.loads(json.dumps(base_params))
        params["params"].update(extra)
        return fit_site_wind(weather, analogue, wind, (fold,), params)[0]

    result = fit({"per_turbine_deviation": True})
    assert result.shape == (days, 36, 11)
    assert np.isnan(result[:8]).all()
    prediction = result[8:, 6:30]
    np.testing.assert_allclose(prediction[..., 1:].mean(axis=-1), prediction[..., 0], atol=1e-5)
    only = fit({"deviation_only": True})
    np.testing.assert_allclose(only[8:, :, 0], np.maximum(0., analogue[8:, :, 0]))
    np.testing.assert_allclose(only[8:, :, 1:].mean(axis=-1), only[8:, :, 0], atol=1e-5)
    wind[7 * STEPS_PER_DAY:] = 0.
    np.testing.assert_equal(fit({"per_turbine_deviation": True})[8], result[8])
    wind[:] = np.broadcast_to(6. + np.arange(10) * .2, (days * STEPS_PER_DAY, 10))
    power = np.full((days * STEPS_PER_DAY, 10), 5.)

    def fit_risk():
        params = json.loads(json.dumps(base_params))
        params["params"].update({"deviation_only": True, "low_power_risk": True})
        return fit_site_wind(weather, analogue, wind, (fold,), params, power=power)[0]

    ridge = fit({"deviation_only": True, "deviation_model": "ridge", "deviation_ridge_alpha": 10.0})
    assert ridge.shape == (days, 36, 11)
    np.testing.assert_allclose(ridge[8:, :, 1:].mean(axis=-1), ridge[8:, :, 0], atol=1e-5)
    risky = fit_risk()
    assert risky.shape == (days, 36, 12)
    assert ((risky[8:, :, 1] >= 0.) & (risky[8:, :, 1] <= 1.)).all()
    np.testing.assert_allclose(risky[8:, :, 2:].mean(axis=-1), risky[8:, :, 0], atol=1e-5)


def test_site_wind_flow_channels_append_after_deviations(monkeypatch):
    from windpower.fleet import site_wind

    days = 10
    weather = np.full((days, 36, 12), 4.)
    wind = np.broadcast_to(6. + np.arange(10) * .2, (days * STEPS_PER_DAY, 10)).copy()
    params = json.loads(CONFIG.read_bytes())["data"]["ifs_ens"]["site_wind_model"]
    params["params"].update({"deviation_only": True, "flow_channels": True})

    def fake_worker(python, script, config, arrays):
        quantiles = np.broadcast_to(np.array([1., 2., 3.]), (days, 36, 3)).copy()
        return {"quantiles": quantiles, "runtime": np.array('{"parameters": 1}')}

    monkeypatch.setattr(site_wind, "_run_sequence_worker", fake_worker)
    fold = FitWindow(slice(0, 7 * STEPS_PER_DAY), None, slice(8 * STEPS_PER_DAY, 10 * STEPS_PER_DAY))
    analogue = local_ifs_wind(weather[..., :6], wind)
    result, records = fit_site_wind(weather, analogue, wind, (fold,), params)
    assert result.shape == (days, 36, 14)
    assert records[0]["flow_channels"]["parameters"] == 1
    np.testing.assert_allclose(result[8:, 6:30, -3:], np.broadcast_to([5., 6., 7.], result[8:, 6:30, -3:].shape))


def test_site_wind_accepts_wider_ensemble_inputs_and_physics_features():
    days = 10
    base = np.full((days, 36, 18), 4.)
    base[..., 0] = 4. + np.arange(36)[None, :] * .1
    base[..., 1] = -3.
    base[..., 2] = np.hypot(base[..., 0], base[..., 1])
    wind = np.broadcast_to(6. + np.arange(10) * .2, (days * STEPS_PER_DAY, 10)).copy()
    base_params = json.loads(Path("configs/experiments/v22_med_01_d4_deviation_only.json").read_bytes())
    settings = base_params["data"]["ifs_ens"]["site_wind_model"]
    fold = FitWindow(slice(0, 7 * STEPS_PER_DAY), None, slice(8 * STEPS_PER_DAY, 10 * STEPS_PER_DAY))
    analogue = local_ifs_wind(base[..., :6], wind, issue_days_before=4)

    def fit(extra):
        config = json.loads(json.dumps(settings))
        config["params"].update(extra)
        return fit_site_wind(base, analogue, wind, (fold,), config)[0]

    plain = fit({})
    assert plain.shape == (days, 36, 11)
    assert np.isnan(plain[:8]).all()
    combined = fit({"deviation_direction": True, "deviation_trend": True})
    assert combined.shape == (days, 36, 11)
    assert np.isnan(combined[:8]).all()
    np.testing.assert_allclose(combined[8:, 6:30, 1:].mean(axis=-1), combined[8:, 6:30, 0], atol=1e-5)
    future = wind.copy()
    future[7 * STEPS_PER_DAY:] = 0.
    physics_settings = json.loads(json.dumps(settings))
    physics_settings["params"].update({"deviation_direction": True, "deviation_trend": True})
    np.testing.assert_equal(
        fit_site_wind(base, analogue, future, (fold,), physics_settings)[0][8], combined[8])
    with_analogue = fit({"deviation_analogue": True})
    assert with_analogue.shape == (days, 36, 11)
    np.testing.assert_allclose(with_analogue[8:, 6:30, 1:].mean(axis=-1), with_analogue[8:, 6:30, 0], atol=1e-5)


def test_turbine_analogue_feature_is_causal_and_demeaned():
    from windpower.fleet.site_wind import _turbine_analogue

    days = 10
    ifs = np.full((days, 36, 6), 5.)
    ifs[..., :3] = [3., 4., 5.]
    hourly = np.broadcast_to(np.array([5.2, 4.9, 5.0]), (days, 24, 3)).copy()
    result = _turbine_analogue(ifs, hourly, issue_days_before=1)
    assert np.isnan(result[0]).all()
    expected = np.broadcast_to(np.array([1/6, -2/15, -1/30]), (36, 3))
    np.testing.assert_allclose(result[1], expected, atol=1e-6)
    np.testing.assert_allclose(result[1].sum(axis=-1), 0., atol=1e-6)
    # Day 8 may see only D-1 08:00 and earlier: hourly hours >= 8 on day 7 and
    # any later observation cannot enter the target-day feature.
    future = hourly.copy()
    future[7, 8:] = 9.
    future[8:] = 9.
    np.testing.assert_equal(_turbine_analogue(ifs, future, issue_days_before=1)[8], result[8])
    recent = hourly.copy()
    recent[7, 3] = 5.3
    assert not np.array_equal(
        _turbine_analogue(ifs, recent, issue_days_before=1)[8], result[8])


def test_site_wind_time_folds_and_required_sources():
    cfg = parse_experiment_config(CONFIG.read_bytes())
    options = cfg.document["data"]["ifs_ens"]
    folds = training_oof_schedule(cfg, cfg.document["retrain_schedule"]["step_days"],
                                  options["site_wind_model"]["folds"])
    outer = RETRAIN_SCHEDULES["expanding"](cfg, date(2026, 4, 20))
    assert len(folds) == 19 and len(outer) == 7
    assert folds[-1].prediction.stop == outer[0].training.stop
    assert all(f.training.stop + STEPS_PER_DAY <= f.prediction.start for f in folds + outer)
    for override in ({"local_wind_correction": False}, {"spatial_context": False}, {"cross_source_physics": True}):
        raw = json.loads(CONFIG.read_bytes())
        raw["data"]["ifs_ens"].update(override)
        with pytest.raises(ValueError, match="Site wind"):
            parse_experiment_config(json.dumps(raw).encode())


def test_site_wind_low_wind_deviation_gate_uses_frozen_prior():
    from windpower.fleet.site_wind import _deviation_gate

    deviation = np.ones((2, 4, 3))
    base = np.array([[2., 3., 5., np.nan], [1., 4., 2.9, 3.1]])
    gate = {"threshold_ms": 3.0, "scale": 0.65}
    gated = _deviation_gate(deviation, base, {"deviation_low_wind": gate})
    np.testing.assert_allclose(gated[0, :, 0], [.65, 1., 1., 1.])
    np.testing.assert_allclose(gated[1, :, 0], [.65, 1., .65, 1.])
    np.testing.assert_equal(_deviation_gate(deviation, base, {}), deviation)
    with pytest.raises(ValueError, match="low-wind"):
        _deviation_gate(deviation, base, {"deviation_low_wind": {"threshold_ms": 3., "scale": 1.5}})


def test_site_wind_low_wind_gate_scales_per_turbine_output_only_below_threshold():
    days = 10
    weather = np.full((days, 36, 12), 2.)
    weather[..., :3] = [1.2, 1.6, 2.0]
    wind = np.broadcast_to(1.6 + np.arange(10) * .1, (days * STEPS_PER_DAY, 10)).copy()
    base_params = json.loads(CONFIG.read_bytes())["data"]["ifs_ens"]["site_wind_model"]
    fold = FitWindow(slice(0, 7 * STEPS_PER_DAY), None, slice(8 * STEPS_PER_DAY, 10 * STEPS_PER_DAY))
    analogue = local_ifs_wind(weather[..., :6], wind)

    def fit(extra):
        params = json.loads(json.dumps(base_params))
        params["params"].update({"deviation_only": True} | extra)
        return fit_site_wind(weather, analogue, wind, (fold,), params)[0]

    plain = fit({})
    shrink = fit({"deviation_low_wind": {"threshold_ms": 3.0, "scale": 0.65}})
    assert np.isfinite(plain[8:, 6:30]).all() and np.isfinite(shrink[8:, 6:30]).all()
    plain_dev = plain[8:, 6:30, 1:] - plain[8:, 6:30, 1:].mean(axis=-1, keepdims=True)
    shrink_dev = shrink[8:, 6:30, 1:] - shrink[8:, 6:30, 1:].mean(axis=-1, keepdims=True)
    np.testing.assert_allclose(shrink_dev, 0.65 * plain_dev, atol=1e-6)
    above = fit({"deviation_low_wind": {"threshold_ms": 1.0, "scale": 0.1}})
    np.testing.assert_allclose(above[8:, 6:30], plain[8:, 6:30], atol=1e-9)
    future = wind.copy()
    future[7 * STEPS_PER_DAY:] = 0.
    gated = fit_site_wind(weather, analogue, future, (fold,),
                          base_params | {"params": base_params["params"] | {
                              "deviation_only": True,
                              "deviation_low_wind": {"threshold_ms": 3.0, "scale": 0.65}}})[0]
    np.testing.assert_equal(gated[8], shrink[8])

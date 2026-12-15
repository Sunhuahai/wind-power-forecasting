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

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

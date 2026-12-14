from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pytest

from windpower.fleet import experiment
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.features import local_ifs_wind


def test_local_ifs_wind_only_uses_complete_previous_hours_and_matching_vectors():
    ifs = np.zeros((2, 36, 6))
    ifs[..., :3] = [3., 4., 5.]
    ifs[0, :6, 2] = 30.  # Context prefix must never count as an observed hour.
    ifs[0, 6:8, :2] *= -1  # Equal speed, opposite direction.
    wind = np.full((288, 10), 7.)
    wind[:12] = 20.
    wind[48:] = 60.  # D-1 08:00 and later.
    ifs[1, 0, :3] = [5., 4., 6.5]
    ifs[1, 1, 0] = np.nan
    result = local_ifs_wind(ifs, wind)
    assert np.isnan(result[0]).all()
    assert result[1, 0, 0] == 8.5  # Exactly 2 m/s from the six usable vectors.
    assert np.isnan(result[1, 1, 0])
    np.testing.assert_equal(result[1, 2:], 7.)
    wind[48:] = np.nan
    np.testing.assert_equal(local_ifs_wind(ifs, wind), result)
    wind[47, 0] = -1.  # A bad turbine reading removes the sixth matching hour.
    assert np.isnan(local_ifs_wind(ifs, wind)).all()


def test_local_ifs_wind_drops_old_hours_and_clips_negative_speed():
    ifs = np.zeros((30, 36, 6))
    ifs[..., :3] = [3., 0., 3.]
    ifs[-1, 6, :3] = [1., 0., 1.]
    wind = np.ones((30 * 144, 10))
    wind[:48] = 45.  # Just outside the last target's 28-day history.
    local = local_ifs_wind(ifs, wind)
    assert local[-1, 6, 0] == 0.
    assert local[-1, 7, 0] == 1.
    with pytest.raises(ValueError, match="aligned"):
        local_ifs_wind(ifs, wind[:-1])


def test_local_ifs_wind_is_d1_only_and_disabled_by_default(monkeypatch):
    folder = Path("configs/experiments")
    invalid = json.loads((folder / "v5_med_01_d4_ifs_ens.json").read_text())
    invalid["data"]["ifs_ens"]["local_wind_correction"] = True
    with pytest.raises(ValueError, match="D\\+1"):
        parse_experiment_config(json.dumps(invalid).encode())

    data = parse_experiment_config((folder / "v9_d1_01_ifs_local_wind.json").read_bytes()).document["data"]
    original = json.loads((folder / "v6_d1_01_ifs_ens_spatial_3x3.json").read_text())["data"]
    start, end = datetime(2025, 1, 1), datetime(2025, 1, 3)
    ensemble = np.full((2, 36, 12), 5.)
    monkeypatch.setattr(experiment, "_load_power", lambda *a: (None, (0., 0.), None))
    monkeypatch.setattr(experiment, "load_gfs", lambda *a, **kw: (None, "gfs"))
    monkeypatch.setattr(experiment, "_transformer_context", lambda *a: (None, "gfs"))
    monkeypatch.setattr(experiment, "_ensemble_context", lambda *a, **kw: (ensemble, "base", {}))

    def read(cfg, left, right, fields, **kwargs):
        assert (left, right, fields) == (start, end, ("nacelle_wind_speed_ms",))
        assert kwargs["scada_cutoff"] == datetime(2025, 1, 1, 7, 50)
        return np.full((288, 10, 1), 8.), (0., 0.)

    monkeypatch.setattr(experiment, "read_scada_matrix", read)
    result = experiment._load_day_ahead(data, start, end)
    assert result[2] != "base"
    np.testing.assert_equal(result[6][..., :-1], ensemble)
    np.testing.assert_equal(result[6][1, :, -1], 8.)
    assert result[7]["ifs_local_wind_coverage"]["covered_target_hours"] == 24
    monkeypatch.setattr(experiment, "read_scada_matrix", lambda *a, **kw: pytest.fail("unexpected SCADA read"))
    baseline = experiment._load_day_ahead(original, start, end)
    assert baseline[2] == "base" and baseline[6] is ensemble and baseline[7] == {}


def test_local_blend_gate_is_fleet_shared_and_bound_by_half():
    from windpower.fleet.experiment_training import blend_local_wind

    reference = np.array([[0., 0.], [1., 9.], [10., 10.], [30., 40.], [np.nan, 4.]])
    corrected = reference + [4., -2.]
    np.testing.assert_allclose(blend_local_wind(reference, corrected, 100., "power_ramp"),
                               [[0., 0.], [2., 8.5], [12., 9.], [32., 39.], [np.nan, np.nan]])
    np.testing.assert_allclose(blend_local_wind(reference, corrected, 100., "equal"),
                               (reference + corrected) / 2)
    with pytest.raises(ValueError, match="matching"):
        blend_local_wind(reference, corrected[:1], 100., "equal")


def test_local_blend_is_strictly_frozen_and_requires_correction():
    folder = Path("configs/experiments")
    cfg = json.loads((folder / "v10_d1_01_ifs_equal.json").read_text())
    for key, value in [("local_wind_correction", False), ("local_wind_blend", "by_actual")]:
        raw = json.loads(json.dumps(cfg))
        raw["data"]["ifs_ens"][key] = value
        with pytest.raises(ValueError, match="Local wind blending|local_wind_blend"):
            parse_experiment_config(json.dumps(raw).encode())
    del cfg["model"]["ensemble"]["frozen_weights"]
    with pytest.raises(ValueError):
        parse_experiment_config(json.dumps(cfg).encode())


@pytest.mark.parametrize("name,channels,expected", [
    ("v10_d1_02_ifs_power_ramp", 13, 1.25),
    ("v14_d1_03_centre_risk_equal", 14, 1.5),
])
def test_local_blend_reference_keeps_common_inputs_and_ignores_future_capacity(monkeypatch, name, channels, expected):
    from windpower.fleet import experiment_training as training

    cfg = parse_experiment_config(Path(f"configs/experiments/{name}.json").read_bytes())
    weather = np.arange(2 * 36 * channels).reshape(2, 36, channels)
    seen = []

    def fit(config, power, gfs, schedule, online, lead, sequence, spatial, ifs, *, observed_wind=None):
        seen.append(ifs)
        value = 2. if ifs.shape[-1] == channels else 1.
        return training.DayAheadForecast(np.full_like(power, value), None, [{}])

    monkeypatch.setattr(training, "_fit_ensemble", fit)
    schedule = (training.FitWindow(slice(0, 144), None, slice(144, 288)),)
    power = np.full((288, 10), 10.)
    power[144:] = 1.e8
    result = training.fit_day_ahead(cfg, power, None, schedule, ifs_weather=weather)
    np.testing.assert_equal(seen[0], weather)
    np.testing.assert_equal(seen[1], weather[..., :12])
    assert result.fits[0]["local_wind_blend"]["capacity_kw"] == 100.
    np.testing.assert_equal(result.turbines_kw, expected)

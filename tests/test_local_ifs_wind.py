from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pytest

from windpower.data.scada_grid import STEPS_PER_DAY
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


def test_local_ifs_wind_is_d1_or_medium_d4_and_disabled_by_default(monkeypatch):
    folder = Path("configs/experiments")
    invalid = json.loads((folder / "w5_02_ultra_short_hybrid.json").read_text())
    invalid["data"]["ifs_ens"] = {
        "snapshot": "B4R78CVRHN7JF80GASN0", "context_leads": [4], "local_wind_correction": True,
    }
    with pytest.raises(ValueError, match="D\\+1"):
        parse_experiment_config(json.dumps(invalid).encode())

    medium = json.loads((folder / "v5_med_01_d4_ifs_ens.json").read_text())
    medium["data"]["ifs_ens"]["local_wind_correction"] = True
    assert parse_experiment_config(json.dumps(medium).encode()).document["task"] == "medium_term"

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


def test_local_ifs_wind_medium_d4_uses_issue_time_cutoff():
    ifs = np.full((6, 36, 6), 5.)
    wind = np.full((6 * 144, 10), 6.)
    result = local_ifs_wind(ifs, wind, issue_days_before=4)
    # Day index 4 is the first day with a full four-day issue gap; day 5 is target D+4.
    assert np.isnan(result[3]).all()
    np.testing.assert_allclose(result[4], 6.)
    np.testing.assert_allclose(result[5], 6.)
    # Changing observations after D-4 08:00 must not affect the target-day correction.
    future = wind.copy()
    future[((5 - 4) * 24 + 8) * 6:] = 60.  # 6 samples per hour, cutoff hour is exclusive
    np.testing.assert_equal(local_ifs_wind(ifs, future, issue_days_before=4)[5], result[5])
    with pytest.raises(ValueError, match="issue lead"):
        local_ifs_wind(ifs, wind, issue_days_before=0)


def test_medium_local_wind_correction_reads_issue_safe_nacelle(monkeypatch):
    cfg = parse_experiment_config(Path("configs/experiments/v22_med_01_d4_deviation_only.json").read_bytes())
    data = cfg.document["data"]
    start, end = datetime(2025, 1, 1), datetime(2025, 1, 11)
    ensemble = np.full((10, 36, 18), 5.)
    seen = []

    def read(config, left, right, fields, **kwargs):
        seen.append((left, right, fields, kwargs))
        return np.full(((right - left).days * 144, 10, 1), 8.), (24.75, 109.75)

    def fit(ifs, analogue, nacelle, windows, settings, *, wind_grid=None, power=None, issue_days_before=1):
        seen.append((ifs.shape, windows, settings["params"]["deviation_only"], issue_days_before))
        return np.full((len(ifs), 36, 11), 8.), [{"ok": True}]

    monkeypatch.setattr(experiment, "read_scada_matrix", read)
    monkeypatch.setattr(experiment, "fit_site_wind", fit)
    schedule = ()
    corrected, digest, audit = experiment._local_wind_correction(
        data, (24.75, 109.75), ensemble, None, start, end, 4, schedule, "base")
    left, right, fields, kwargs = seen[0]
    assert (left, right, fields) == (start, end, ("nacelle_wind_speed_ms",))
    assert kwargs["scada_cutoff"] == datetime(2025, 1, 6, 7, 50)
    assert seen[1][0] == ensemble.shape and seen[1][1] is schedule and seen[1][2] is True
    assert seen[1][3] == 4
    assert corrected.shape == (10, 36, 29) and digest != "base"
    assert audit["site_wind_folds"] == [{"ok": True}]
    assert audit["nacelle_sha256"] and audit["ifs_local_wind_coverage"]


def test_medium_site_wind_schedule_keeps_lead_day_gap():
    from datetime import date
    from windpower.fleet.experiment_training import RETRAIN_SCHEDULES, site_wind_schedule

    cfg = parse_experiment_config(Path("configs/experiments/v22_med_02_d4_deviation_blend.json").read_bytes())
    outer = RETRAIN_SCHEDULES["static"](cfg, date(2026, 4, 20), additional_gap_days=3)
    folds = site_wind_schedule(cfg, outer, issue_days_before=4)
    assert len(folds) == 20
    assert all(fold.training.stop + 4 * 144 <= fold.prediction.start for fold in folds)
    assert folds[-1] == outer[-1]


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


def test_operational_12z_coexists_with_site_wind_and_local_blend(monkeypatch):
    cfg = json.loads(Path("configs/experiments/v17_d1_06_deviation_blend.json").read_text())
    cfg["data"]["ifs_oper_12z_snapshot"] = "a" * 64
    parsed = parse_experiment_config(json.dumps(cfg).encode())
    assert parsed.document["data"]["ifs_oper_12z_snapshot"] == "a" * 64

    data = parsed.document["data"]
    start, end = datetime(2025, 10, 20), datetime(2025, 10, 22)
    ensemble = np.full((2, 36, 12), 5.)
    oper = np.full((2, 36, 3), 7.)
    seen = {}

    monkeypatch.setattr(experiment, "_load_power", lambda *a: (None, (24.75, 109.75), None))
    monkeypatch.setattr(experiment, "load_gfs", lambda *a, **kw: (None, "gfs"))
    monkeypatch.setattr(experiment, "_transformer_context", lambda *a: (None, "gfs"))
    monkeypatch.setattr(experiment, "_ensemble_context", lambda *a, **kw: (ensemble, "base", {}))

    def load_oper(snapshot, grid, first, stop, model):
        assert (snapshot, grid, first, stop, model) == (
            "a" * 64, (24.75, 109.75), start.date(), end.date(), "ifs")
        seen["oper"] = True
        return oper

    monkeypatch.setattr(experiment, "load_oper_context", load_oper)
    monkeypatch.setattr(experiment, "read_scada_matrix",
                        lambda *a, **kw: (np.full((288, 10, 1), 8.), (0., 0.)))

    def fit_site(ifs, analogue, nacelle, windows, settings, **kwargs):
        seen["site_ifs"] = ifs.copy()
        return np.full((len(ifs), 36, 11), 9.), [{"ok": True}]

    monkeypatch.setattr(experiment, "fit_site_wind", fit_site)
    result = experiment._load_day_ahead(data, start, end)
    np.testing.assert_equal(seen["site_ifs"][..., :12], ensemble)
    np.testing.assert_equal(seen["site_ifs"][..., 12:15], oper)
    assert result[6].shape == (2, 36, 26)
    np.testing.assert_equal(result[6][..., :12], ensemble)
    np.testing.assert_equal(result[6][..., 12:15], oper)
    np.testing.assert_equal(result[6][..., 15:], 9.)
    assert result[2] != "base"
    assert result[7]["ifs_oper_12z_coverage"]["covered_target_hours"] == 48



def test_local_blend_night_split_uses_frozen_shares_by_beijing_hour():
    from windpower.fleet.experiment_training import blend_local_wind

    reference = np.zeros((2 * 144, 1))
    corrected = np.ones_like(reference)
    corrected[5, 0] = np.nan
    result = blend_local_wind(reference, corrected, 100., {"night_share": 0.25, "day_share": 0.5})
    np.testing.assert_allclose(result[:5, 0], 0.25)
    np.testing.assert_allclose(result[6:36, 0], 0.25)
    np.testing.assert_allclose(result[36:144, 0], 0.5)
    np.testing.assert_allclose(result[144:180, 0], 0.25)
    assert np.isnan(result[5, 0])
    with pytest.raises(ValueError, match="night_share"):
        blend_local_wind(reference, corrected, 100., {"night_share": 1.5, "day_share": 0.5})
    with pytest.raises(ValueError, match="night_share"):
        blend_local_wind(reference, corrected, 100., {"night_share": 0.5})

    cfg = json.loads(Path("configs/experiments/v17_d1_06_deviation_blend.json").read_text())
    cfg["data"]["ifs_ens"]["local_wind_blend"] = {"night_share": 0.25, "day_share": 0.5}
    assert parse_experiment_config(json.dumps(cfg).encode()).document["data"]["ifs_ens"]["local_wind_blend"] == {
        "night_share": 0.25, "day_share": 0.5}
    cfg["data"]["ifs_ens"]["local_wind_blend"] = {"night_share": 0.25}
    with pytest.raises(ValueError):
        parse_experiment_config(json.dumps(cfg).encode())


def test_local_blend_reference_can_drop_operational_12z(monkeypatch):
    from windpower.fleet import experiment_training as training

    raw = json.loads(Path("configs/experiments/v23_d1_02_ifs12z_v17_blend.json").read_text())
    schedule = (training.FitWindow(slice(0, 144), None, slice(144, 288)),)
    power = np.full((288, 10), 10.)
    weather = np.arange(2 * 36 * 26, dtype=float).reshape(2, 36, 26)
    seen = []

    def fit(config, power, gfs, schedule, online, lead, sequence, spatial, ifs, *, observed_wind=None):
        seen.append(ifs.copy())
        return training.DayAheadForecast(np.zeros_like(power), None, [{}])

    monkeypatch.setattr(training, "_fit_ensemble", fit)
    cfg = parse_experiment_config(json.dumps(raw).encode())
    result = training.fit_day_ahead(cfg, power, None, schedule, ifs_weather=weather)
    np.testing.assert_equal(seen[0], weather)
    np.testing.assert_equal(seen[1], weather[..., :15])
    assert result.fits[0]["local_wind_blend"]["reference_drop_operational"] is False
    assert result.fits[0]["local_wind_blend"]["reference_channels"] == 15

    raw["data"]["ifs_ens"]["reference_drop_operational"] = True
    cfg = parse_experiment_config(json.dumps(raw).encode())
    seen.clear()
    result = training.fit_day_ahead(cfg, power, None, schedule, ifs_weather=weather)
    np.testing.assert_equal(seen[0], weather)
    np.testing.assert_equal(seen[1], weather[..., :12])
    assert result.fits[0]["local_wind_blend"]["reference_drop_operational"] is True
    assert result.fits[0]["local_wind_blend"]["reference_channels"] == 12

    bad = json.loads(json.dumps(raw))
    del bad["data"]["ifs_oper_12z_snapshot"]
    with pytest.raises(ValueError, match="operational 12Z"):
        parse_experiment_config(json.dumps(bad).encode())
    bad = json.loads(json.dumps(raw))
    del bad["data"]["ifs_ens"]["local_wind_blend"]
    with pytest.raises(ValueError, match="operational 12Z"):
        parse_experiment_config(json.dumps(bad).encode())
    short = weather[..., :14]
    with pytest.raises(ValueError, match="pinned 12Z"):
        training.fit_day_ahead(cfg, power, None, schedule, ifs_weather=short)


def test_oof_local_blend_share_matches_gx_accuracy_and_bounds():
    from datetime import date
    from windpower.fleet.evaluation import score_d1_with_capacity
    from windpower.fleet.experiment_training import fit_local_wind_share

    rng = np.random.default_rng(42)
    days = 4
    actual = rng.uniform(50., 500., (days * 144, 2))
    actual[2 * 144 + 5, 0] = np.nan  # incomplete day must be ignored
    reference = actual + rng.normal(0., 60., actual.shape)
    reference[2 * 144 + 5, 0] = np.nan
    corrected = actual + rng.normal(0., 40., actual.shape)
    corrected[2 * 144 + 5, 0] = np.nan
    period = slice(0, days * 144)
    share, fit = fit_local_wind_share(reference, corrected, actual, 600., period)
    assert 0.5 <= share <= 1.0
    assert fit["complete_days"] == days - 1
    assert fit["share_bounds"] == [0.5, 1.0]
    blended = reference + share * (corrected - reference)
    report = score_d1_with_capacity(actual.sum(axis=1), {"blend": blended.sum(axis=1)},
                                    date(2025, 1, 1), 600.)
    assert fit["oof_mean_daily_accuracy"] == pytest.approx(
        report["models"]["blend"]["mean_daily_accuracy"], abs=1e-12)
    for bound in (0.5, 1.0):
        candidate = reference[period] + bound * (corrected[period] - reference[period])
        score = score_d1_with_capacity(actual[period].sum(axis=1), {"blend": candidate.sum(axis=1)},
                                       date(2025, 1, 1), 600.)["models"]["blend"]["mean_daily_accuracy"]
        assert fit["oof_mean_daily_accuracy"] >= score - 1e-12


def test_oof_local_blend_never_reads_validation_targets(monkeypatch):
    from windpower.fleet import experiment_training as training

    raw = json.loads(Path("configs/experiments/v23_d1_02_ifs12z_v17_blend.json").read_text())
    raw["data"]["ifs_ens"]["local_wind_blend"] = "oof"
    cfg = parse_experiment_config(json.dumps(raw).encode())
    training_days = (cfg.windows.train_end_exclusive - cfg.windows.train_start).days
    total_days = training_days + 3
    steps = total_days * 144
    index = np.arange(steps, dtype=float)[:, None]
    power = 1000. + 120. * np.sin(index / 17.) + np.arange(10)[None, :] * 5.
    schedule = (training.FitWindow(slice(0, training_days * 144), None,
                                   slice((training_days + 1) * 144, steps)),)
    seen_predictions = []

    def fake_fit(config, power, weather, schedule, online, lead, sequence, spatial, ifs, *, observed_wind=None):
        seen_predictions.extend((fold.prediction.start, fold.prediction.stop) for fold in schedule)
        if ifs is not None and ifs.shape[-1] == 26:
            estimate = power + 1800. + 90. * np.cos(np.arange(len(power))[:, None] / 23.)
        else:
            estimate = power + 2600. + 40. * np.sin(np.arange(len(power))[:, None] / 31.)
        return training.DayAheadForecast(estimate, None, [{"branch_channels": ifs.shape[-1]}])

    monkeypatch.setattr(training, "_fit_ensemble", fake_fit)
    base = cfg.document["data"]["ifs_ens"]
    # _fit_ensemble is called only with validated configuration; mock weather width 26 for full and 15 for ref.
    weather = np.zeros((total_days, 36, 26))
    result = training.fit_day_ahead(cfg, power, None, schedule, ifs_weather=weather)
    share = result.fits[0]["local_wind_blend"]["oof_share"]
    assert 0.5 <= share <= 1.0
    audit = result.fits[0]["local_wind_blend"]["oof_fit"]
    assert audit["folds"] == 4 and audit["block_days"] == 30
    assert len(audit["fold_records"]) == 4
    assert audit["oof_end_exclusive"] == cfg.windows.train_end_exclusive.isoformat()
    oof_predictions = [(start, stop) for start, stop in seen_predictions if stop <= training_days * 144]
    assert len(oof_predictions) == 8 and len(set(oof_predictions)) == 4
    assert all(start % 144 == 0 and stop % 144 == 0 for start, stop in oof_predictions)
    assert all(record["training_stop_exclusive"] < record["prediction_start"]
               for record in audit["fold_records"])

    modified = power.copy()
    modified[(training_days + 1) * 144:] *= 50.
    result_changed = training.fit_day_ahead(cfg, modified, None, schedule, ifs_weather=weather)
    assert result_changed.fits[0]["local_wind_blend"]["oof_share"] == share


def test_local_blend_oof_requires_training_folds_and_frozen_ensemble():
    raw = json.loads(Path("configs/experiments/v23_d1_02_ifs12z_v17_blend.json").read_text())
    raw["data"]["ifs_ens"]["local_wind_blend"] = "oof"
    assert parse_experiment_config(json.dumps(raw).encode()).document["data"]["ifs_ens"]["local_wind_blend"] == "oof"
    raw["data"]["windows"]["train_end_exclusive"] = "2024-03-01"
    with pytest.raises(ValueError, match="OOF local wind blending"):
        parse_experiment_config(json.dumps(raw).encode())


def test_member_drop_operational_12z_slices_only_the_12z_channels(monkeypatch):
    from windpower.fleet import experiment_training as training

    raw = json.loads(Path("configs/experiments/v23_d1_02_ifs12z_v17_blend.json").read_text())
    weather = np.arange(2 * 36 * 26, dtype=float).reshape(2, 36, 26)
    cfg = parse_experiment_config(json.dumps(raw).encode())
    dropped = training._drop_operational_12z_channels(cfg, weather)
    assert dropped.shape == (2, 36, 23)
    np.testing.assert_equal(dropped[..., :12], weather[..., :12])
    np.testing.assert_equal(dropped[..., 12:], weather[..., 15:])
    np.testing.assert_equal(training._drop_operational_12z_channels(cfg, weather[..., :15]), weather[..., :12])
    np.testing.assert_equal(training._drop_operational_12z_channels(cfg, weather[..., :12]), weather[..., :12])
    with pytest.raises(ValueError, match="channel layout"):
        training._drop_operational_12z_channels(cfg, weather[..., :20])

    raw["model"]["ensemble"]["members"][0]["drop_operational_12z"] = True
    cfg = parse_experiment_config(json.dumps(raw).encode())
    schedule = (training.FitWindow(slice(0, 144), None, slice(144, 288)),)
    power = np.full((288, 10), 10.)
    captured = []

    def fake_day_ahead(config, power, weather, schedule, *, online=None, issue_days_before=1,
                       sequence_weather=None, spatial_weather=None, ifs_weather=None, observed_wind=None):
        captured.append(ifs_weather.copy() if ifs_weather is not None else None)
        return training.DayAheadForecast(np.full_like(power, len(captured)), None, [{}])

    monkeypatch.setattr(training, "fit_day_ahead", fake_day_ahead)
    training._fit_ensemble(cfg, power, None, schedule, None, 1, None, None, weather)
    assert captured[0].shape[-1] == 26  # incumbent LightGBM keeps all channels
    assert captured[1].shape[-1] == 23  # dropping member removes only operational 12Z
    np.testing.assert_equal(captured[1][..., :12], weather[..., :12])
    np.testing.assert_equal(captured[1][..., 12:], weather[..., 15:])
    captured.clear()
    raw["model"]["ensemble"]["members"][0]["drop_operational_12z"] = False
    cfg_default = parse_experiment_config(json.dumps(raw).encode())
    training._fit_ensemble(cfg_default, power, None, schedule, None, 1, None, None, weather)
    assert [item.shape[-1] for item in captured] == [26, 26]
    bad = json.loads(json.dumps(raw))
    bad["data"].pop("ifs_oper_12z_snapshot")
    bad["model"]["ensemble"]["members"][0]["drop_operational_12z"] = True
    with pytest.raises(ValueError, match="Dropping operational 12Z"):
        parse_experiment_config(json.dumps(bad).encode())


def test_oof_member_weights_with_local_wind_blend_are_training_only(monkeypatch):
    from windpower.fleet import experiment_training as training

    raw = json.loads(Path("configs/experiments/v26_d1_01_oof_member_weights.json").read_text())
    raw["data"]["windows"] = {
        "train_start": "2025-01-01", "train_end_exclusive": "2025-04-15",
        "validation_start": "2025-04-16", "validation_end_exclusive": "2025-04-19",
        "test_start": "2025-04-19", "test_end_exclusive": "2025-04-22", "gap_days": 1,
    }
    cfg = parse_experiment_config(json.dumps(raw).encode())
    training_days = (cfg.windows.train_end_exclusive - cfg.windows.train_start).days
    total_days = training_days + 4
    steps = total_days * STEPS_PER_DAY
    index = np.arange(steps, dtype=float)[:, None]
    power = 1000. + 120. * np.sin(index / 17.) + np.arange(10)[None, :] * 5.
    schedule = (training.FitWindow(slice(0, training_days * STEPS_PER_DAY), None,
                                   slice((training_days + 1) * STEPS_PER_DAY, steps)),)
    weather = np.zeros((total_days, 36, 29))
    original_fit = training.fit_day_ahead

    def fake_fit_day_ahead(config, power, gfs, schedule, *, online=None, issue_days_before=1,
                           sequence_weather=None, spatial_weather=None, ifs_weather=None, observed_wind=None):
        if config.document["model"].get("ensemble"):
            return original_fit(config, power, gfs, schedule, online=online,
                                issue_days_before=issue_days_before, sequence_weather=sequence_weather,
                                spatial_weather=spatial_weather, ifs_weather=ifs_weather,
                                observed_wind=observed_wind)
        t = np.arange(len(power), dtype=float)[:, None]
        if config.document["model"]["type"] == "lightgbm":
            estimate = power + 160. * np.sin(t / 900.)
        else:
            estimate = power + 160. * np.cos(t / 1300.)
        return training.DayAheadForecast(estimate, None, [{}])

    monkeypatch.setattr(training, "fit_day_ahead", fake_fit_day_ahead)
    result = original_fit(cfg, power, None, schedule, ifs_weather=weather)
    main = result.fits[0]["ensemble_calibration"]
    reference = result.fits[0]["local_wind_blend"]["reference_fits"][0]["ensemble_calibration"]
    assert main["weight_source"] == reference["weight_source"] == "training_oof_fit_fleet_blend"
    assert len(main["weights"]) == 2 and len(reference["weights"]) == 2
    assert all(0. <= weight <= 1. for weight in (*main["weights"], *reference["weights"]))
    assert main["oof_end_exclusive"] == cfg.windows.train_end_exclusive.isoformat()

    changed = power.copy()
    changed[(training_days + 1) * STEPS_PER_DAY:] = changed[(training_days + 1) * STEPS_PER_DAY:] * 50. + 9000.
    modified = original_fit(cfg, changed, None, schedule, ifs_weather=weather)
    assert modified.fits[0]["ensemble_calibration"]["weights"] == main["weights"]
    assert (modified.fits[0]["local_wind_blend"]["reference_fits"][0]["ensemble_calibration"]["weights"]
            == reference["weights"])
    assert not np.array_equal(modified.turbines_kw[(training_days + 1) * STEPS_PER_DAY:],
                              result.turbines_kw[(training_days + 1) * STEPS_PER_DAY:])


def test_local_wind_aifs_blend_uses_target_hours_and_falls_back(monkeypatch):
    raw = json.loads(Path("configs/experiments/v26_d1_03_oof_weights_aifs_debias.json").read_text())
    start, end = datetime(2025, 1, 1), datetime(2025, 1, 3)
    days = 2
    ensemble = np.arange(days * 36 * 9, dtype=float).reshape(days, 36, 9) + 1.
    original = ensemble.copy()
    aifs = np.full((days, 36, 3), np.nan)
    aifs[:, 6:30, :] = 100.
    aifs[0, 10, :] = np.nan  # Missing target hour falls back to pure ENS.
    aifs[1, 20, 2] = np.nan  # Any missing target channel falls back for the whole hour.
    captured = []

    def fake_local(ifs, nacelle, *, issue_days_before=1):
        captured.append(ifs.copy())
        return np.zeros((len(ifs), 36, 1))

    monkeypatch.setattr(experiment, "local_ifs_wind", fake_local)
    monkeypatch.setattr(experiment, "read_scada_matrix",
                        lambda *a, **kw: (np.full((days * STEPS_PER_DAY, 10, 1), 8.), (0., 0.)))
    data = raw["data"]
    data["ifs_ens"].pop("site_wind_model")
    data["ifs_ens"]["local_wind_aifs_blend"] = True
    corrected, _, audit = experiment._local_wind_correction(
        data, (0., 0.), ensemble, None, start, end, 1, (), "base", aifs_wind=aifs)
    blended = captured[-1]
    ens = original[..., :6]
    expected = ens.copy()
    finite = np.isfinite(aifs).all(axis=-1, keepdims=True)
    expected[:, 6:30, :3] = np.where(
        finite[:, 6:30], 0.5 * ens[:, 6:30, :3] + 0.5 * aifs[:, 6:30], ens[:, 6:30, :3])
    assert blended.shape == (days, 36, 6)
    np.testing.assert_allclose(blended, expected)
    np.testing.assert_equal(blended[0, :6], ens[0, :6])
    np.testing.assert_equal(blended[0, 30:], ens[0, 30:])
    np.testing.assert_equal(blended[0, 10, :3], ens[0, 10, :3])
    np.testing.assert_equal(blended[1, 20, :3], ens[1, 20, :3])
    np.testing.assert_equal(ensemble, original)
    np.testing.assert_equal(corrected[..., :-1], original)
    assert audit["local_wind_aifs_blend"] is True

    data["ifs_ens"].pop("local_wind_aifs_blend")
    _, _, off_audit = experiment._local_wind_correction(
        data, (0., 0.), ensemble, None, start, end, 1, (), "base", aifs_wind=aifs)
    np.testing.assert_array_equal(captured[-1], ens)
    assert "local_wind_aifs_blend" not in off_audit


def test_local_wind_aifs_laf_blend_uses_25pct_each_and_falls_back(monkeypatch):
    raw = json.loads(Path("configs/experiments/v33_d1_02_laf_analogue_blend.json").read_text())
    assert parse_experiment_config(json.dumps(raw).encode()).document["data"]["ifs_ens"]["local_wind_aifs_blend"] == "laf"
    raw_bool = json.loads(json.dumps(raw))
    raw_bool["data"]["ifs_ens"]["local_wind_aifs_blend"] = True
    assert parse_experiment_config(json.dumps(raw_bool).encode()).document["data"]["ifs_ens"]["local_wind_aifs_blend"] is True
    invalid = json.loads(json.dumps(raw))
    invalid["data"]["ifs_ens"]["local_wind_aifs_blend"] = "latest"
    with pytest.raises(ValueError):
        parse_experiment_config(json.dumps(invalid).encode())
    for mutate in (
        lambda c: (c["data"].pop("aifs_single_18z_snapshot"),
                   c["data"].__setitem__("aifs_single_18z_causal_debias", False)),
        lambda c: c["data"].__setitem__("aifs_single_18z_causal_debias", False),
    ):
        bad = json.loads(json.dumps(raw))
        mutate(bad)
        with pytest.raises(ValueError, match="LAF"):
            parse_experiment_config(json.dumps(bad).encode())

    start, end = datetime(2025, 1, 1), datetime(2025, 1, 3)
    days = 2
    ensemble = np.zeros((days, 36, 9), dtype=float)
    ensemble[..., :6] = 10.
    original = ensemble.copy()
    aifs12 = np.zeros((days, 36, 3), dtype=float)
    aifs18 = np.zeros((days, 36, 3), dtype=float)
    aifs12[:, 6:30, :] = 20.
    aifs18[:, 6:30, :] = 30.
    aifs12[0, 10, :] = np.nan  # 12Z missing: use ENS 0.5 + 18Z 0.5.
    aifs18[0, 11, 2] = np.nan  # Any missing channel excludes 18Z for the hour.
    aifs12[0, 12, :] = np.nan
    aifs18[0, 12, :] = np.nan  # Both missing: pure ENS.
    captured = []

    def fake_local(ifs, nacelle, *, issue_days_before=1):
        captured.append(ifs.copy())
        return np.zeros((len(ifs), 36, 1))

    monkeypatch.setattr(experiment, "local_ifs_wind", fake_local)
    monkeypatch.setattr(experiment, "read_scada_matrix",
                        lambda *a, **kw: (np.full((days * STEPS_PER_DAY, 10, 1), 8.), (0., 0.)))
    data = raw["data"]
    data["ifs_ens"].pop("site_wind_model")
    data["ifs_ens"]["local_wind_aifs_blend"] = "laf"
    corrected, _, audit = experiment._local_wind_correction(
        data, (0., 0.), ensemble, None, start, end, 1, (), "base",
        aifs_wind_12z=aifs12, aifs_wind_18z=aifs18)
    blended = captured[-1]
    expected = original[..., :6].copy()
    expected[:, 6:30, :3] = 0.5 * original[:, 6:30, :3] + 0.25 * 20. + 0.25 * 30.
    expected[0, 10, :3] = 0.5 * 10. + 0.5 * 30.
    expected[0, 11, :3] = 0.5 * 10. + 0.5 * 20.
    expected[0, 12, :3] = 10.
    np.testing.assert_allclose(blended, expected)
    np.testing.assert_equal(blended[:, :6], original[:, :6, :6])
    np.testing.assert_equal(blended[:, 30:], original[:, 30:, :6])
    assert audit["local_wind_aifs_blend"] == "laf"

    data["ifs_ens"].pop("local_wind_aifs_blend")
    _, _, off_audit = experiment._local_wind_correction(
        data, (0., 0.), ensemble, None, start, end, 1, (), "base",
        aifs_wind_12z=aifs12, aifs_wind_18z=aifs18)
    np.testing.assert_array_equal(captured[-1], original[..., :6])
    assert "local_wind_aifs_blend" not in off_audit


def test_load_day_ahead_laf_passes_both_debiased_aifs_sources(monkeypatch):
    raw = json.loads(Path("configs/experiments/v33_d1_02_laf_analogue_blend.json").read_text())
    data = raw["data"]
    start, end = datetime(2025, 1, 1), datetime(2025, 1, 3)
    days = 2
    ensemble = np.full((days, 36, 24), 5.)
    captured = {}

    def fake_local(data, grid, ensemble_weather, power, start, stop, lead, site_windows, weather_hash, **kwargs):
        captured.update(kwargs)
        return ensemble_weather, weather_hash, {"local_wind_aifs_blend": "laf"}

    def fake_oper(snapshot, grid, start, stop, model, **kwargs):
        value = 20. if model == "aifs-single" else 30.
        oper = np.full((days, 36, 3), np.nan)
        oper[:, 6:30, :] = value
        return oper

    monkeypatch.setattr(experiment, "_local_wind_correction", fake_local)
    monkeypatch.setattr(experiment, "_load_power", lambda *a: (None, (24.75, 109.75), None))
    monkeypatch.setattr(experiment, "load_gfs", lambda *a, **kw: (None, "gfs"))
    monkeypatch.setattr(experiment, "_transformer_context", lambda *a: (None, "gfs"))
    monkeypatch.setattr(experiment, "_ensemble_context", lambda *a, **kw: (ensemble, "base", {}))
    monkeypatch.setattr(experiment, "load_oper_context", fake_oper)
    monkeypatch.setattr(experiment, "_causal_debias_oper",
                        lambda oper, observed, start, stop, windows, mode="scalar": (oper, {}))
    monkeypatch.setattr(experiment, "read_scada_matrix",
                        lambda *a, **kw: (np.full((days * STEPS_PER_DAY, 10, 1), 8.), (24.75, 109.75)))
    result = experiment._load_day_ahead(data, start, end)
    assert result[7]["local_wind_aifs_blend"] == "laf"
    assert np.all(captured["aifs_wind_12z"][:, 6:30, :] == 20.)
    assert np.all(captured["aifs_wind_18z"][:, 6:30, :] == 30.)


def test_medium_d4_oof_ensemble_weights_are_training_only_and_guarded(monkeypatch):
    from windpower.fleet import experiment_training as training

    cfg = parse_experiment_config(Path("configs/experiments/v33_med_01_d4_oof_weights.json").read_bytes())
    ensemble = cfg.document["model"]["ensemble"]
    assert "frozen_weights_by_lead" not in ensemble and "frozen_weights" not in ensemble
    assert ensemble["min_member_weight"] == 0.1
    training_days = (cfg.windows.train_end_exclusive - cfg.windows.train_start).days
    total_days = training_days + 4
    steps = total_days * STEPS_PER_DAY
    index = np.arange(steps, dtype=float)[:, None]
    power = 1000. + 120. * np.sin(index / 17.) + np.arange(10)[None, :] * 5.
    schedule = (training.FitWindow(slice(0, training_days * STEPS_PER_DAY), None,
                                   slice(training_days * STEPS_PER_DAY, steps)),)

    def fake_fit_day_ahead(config, power, weather, schedule, *, online=None, issue_days_before=1,
                           sequence_weather=None, spatial_weather=None, ifs_weather=None, observed_wind=None):
        if config.document["model"]["type"] == "lightgbm":
            estimate = power.copy()
        else:
            estimate = power + 500.
        return training.DayAheadForecast(estimate, None, [{}])

    monkeypatch.setattr(training, "fit_day_ahead", fake_fit_day_ahead)
    result = training._fit_ensemble(cfg, power, None, schedule, None, 4, None, None, None)
    calibration = result.fits[0]["ensemble_calibration"]
    assert calibration["weight_source"] == "training_oof_fit_fleet_blend"
    assert calibration["min_member_weight"] == 0.1
    assert calibration["oof_end_exclusive"] == cfg.windows.train_end_exclusive.isoformat()
    weights = np.asarray(calibration["weights"])
    assert len(weights) == 2 and np.all(weights >= 0.1 - 1e-12) and np.isclose(weights.sum(), 1.)
    np.testing.assert_allclose(weights, [0.9, 0.1], atol=1e-6)

    changed = power.copy()
    changed[training_days * STEPS_PER_DAY:] = changed[training_days * STEPS_PER_DAY:] * 30. + 9000.
    modified = training._fit_ensemble(cfg, changed, None, schedule, None, 4, None, None, None)
    assert modified.fits[0]["ensemble_calibration"]["weights"] == calibration["weights"]


def test_local_wind_aifs_blend_config_requires_debiased_aifs_and_correction():
    cfg = json.loads(Path("configs/experiments/v26_d1_03_oof_weights_aifs_debias.json").read_text())
    cfg["data"]["ifs_ens"]["local_wind_aifs_blend"] = True
    assert parse_experiment_config(json.dumps(cfg).encode()).document["data"]["ifs_ens"]["local_wind_aifs_blend"]
    for mutate in (
        lambda c: c["data"]["ifs_ens"].__setitem__("local_wind_correction", False),
        lambda c: c["data"].__setitem__("aifs_single_12z_causal_debias", False),
        lambda c: c["data"].pop("aifs_single_12z_snapshot"),
    ):
        bad = json.loads(json.dumps(cfg))
        mutate(bad)
        with pytest.raises(ValueError, match="Local wind AIFS blending|Causal AIFS 12Z debias"):
            parse_experiment_config(json.dumps(bad).encode())


def test_local_wind_aifs_blend_reads_debiased_aifs_without_future_leakage(monkeypatch):
    raw = json.loads(Path("configs/experiments/v26_d1_03_oof_weights_aifs_debias.json").read_text())
    data = raw["data"]
    data["ifs_ens"].pop("site_wind_model")
    data["ifs_ens"]["local_wind_aifs_blend"] = True
    start, end = datetime(2025, 9, 1), datetime(2025, 10, 2)
    days = (end - start).days
    ensemble = np.full((days, 36, 12), 5.)
    oper = np.full((days, 36, 3), np.nan)
    oper[:, 6:30, :] = [3., 4., 6.]
    observed = np.full((days * STEPS_PER_DAY, 10), 8.)
    captured = []

    def fake_local(ifs, nacelle, *, issue_days_before=1):
        captured.append(ifs.copy())
        return np.zeros((len(ifs), 36, 1))

    monkeypatch.setattr(experiment, "local_ifs_wind", fake_local)
    monkeypatch.setattr(experiment, "_load_power", lambda *a: (None, (24.75, 109.75), None))
    monkeypatch.setattr(experiment, "load_gfs", lambda *a, **kw: (None, "gfs"))
    monkeypatch.setattr(experiment, "_transformer_context", lambda *a: (None, "gfs"))
    monkeypatch.setattr(experiment, "_ensemble_context", lambda *a, **kw: (ensemble, "base", {}))
    monkeypatch.setattr(experiment, "load_oper_context", lambda *a, **kw: oper.copy())
    seed = {"observed": observed}

    def read_scada(config, left, right, fields, **kwargs):
        return seed["observed"].copy()[..., None], (24.75, 109.75)

    monkeypatch.setattr(experiment, "read_scada_matrix", read_scada)
    baseline = experiment._load_day_ahead(data, start, end)
    assert "local_wind_aifs_blend" in baseline[7]
    blended = captured[-1]
    assert blended.shape == (days, 36, 6)
    np.testing.assert_equal(blended[:, :6], 5.)
    np.testing.assert_equal(blended[:, 30:], 5.)
    np.testing.assert_allclose(blended[:14, 6:30, :3], np.broadcast_to([4., 4.5, 5.5], (14, 24, 3)))
    # Debiased AIFS speed equals observed 8 m/s from day 14 onward; u/v scale with speed.
    np.testing.assert_allclose(blended[14:, 6:30, :3], np.broadcast_to([4.5, 31. / 6., 6.5], (days - 14, 24, 3)))

    changed = observed.copy()
    changed[((16 - 1) * 24 + 8) * 6:] += 25.
    seed["observed"] = changed
    experiment._load_day_ahead(data, start, end)
    np.testing.assert_array_equal(captured[-1][:17], blended[:17])
    assert not np.allclose(captured[-1][17, 6:30, :3], blended[17, 6:30, :3])


def test_drop_operational_12z_sources_slices_exact_channels_and_validates(monkeypatch):
    from windpower.fleet import experiment_training as training

    raw = json.loads(Path("configs/experiments/v27_d1_02_ens_aifs_analogue.json").read_text())
    raw["model"]["ensemble"] = {
        "members": [raw["model"]["ensemble"]["members"][0]],
        "frozen_weights": [0.5, 0.5],
        "weight_source": "unit_test",
    }
    raw["model"]["ensemble"]["members"][0].pop("drop_operational_12z")
    raw["model"]["ensemble"]["members"][0]["drop_operational_12z_sources"] = ["ifs_oper_12z"]
    cfg = parse_experiment_config(json.dumps(raw).encode())
    assert training._ifs_channel_layout(cfg) == (12, 6, 11)
    weather = np.arange(2 * 36 * 29, dtype=float).reshape(2, 36, 29)

    # Selective isolation keeps ENS/spatial (0:12), AIFS (15:18) and local wind (18:29).
    dropped_ifs = training._drop_operational_12z_channels(cfg, weather)
    assert dropped_ifs.shape == (2, 36, 26)
    np.testing.assert_equal(dropped_ifs[..., :12], weather[..., :12])
    np.testing.assert_equal(dropped_ifs[..., 12:15], weather[..., 15:18])
    np.testing.assert_equal(dropped_ifs[..., 15:], weather[..., 18:])
    np.testing.assert_equal(training._drop_operational_12z_channels(cfg, weather[..., :18]),
                             np.concatenate((weather[..., :12], weather[..., 15:18]), axis=-1))

    # Isolating AIFS instead keeps IFS 12Z and drops only its own three channels.
    raw_aifs = json.loads(json.dumps(raw))
    raw_aifs["model"]["ensemble"]["members"][0]["drop_operational_12z_sources"] = ["aifs_single_12z"]
    cfg_aifs = parse_experiment_config(json.dumps(raw_aifs).encode())
    dropped_aifs = training._drop_operational_12z_channels(cfg_aifs, weather)
    assert dropped_aifs.shape == (2, 36, 26)
    np.testing.assert_equal(dropped_aifs[..., :15], weather[..., :15])
    np.testing.assert_equal(dropped_aifs[..., 15:], weather[..., 18:])

    # Legacy boolean still drops all six operational channels and keeps local wind.
    legacy = json.loads(json.dumps(raw))
    legacy["model"]["ensemble"]["members"][0].pop("drop_operational_12z_sources")
    legacy["model"]["ensemble"]["members"][0]["drop_operational_12z"] = True
    cfg_legacy = parse_experiment_config(json.dumps(legacy).encode())
    dropped_legacy = training._drop_operational_12z_channels(cfg_legacy, weather)
    assert dropped_legacy.shape == (2, 36, 23)
    np.testing.assert_equal(dropped_legacy[..., :12], weather[..., :12])
    np.testing.assert_equal(dropped_legacy[..., 12:], weather[..., 18:])

    # Only the Transformer member loses IFS 12Z; the incumbent LightGBM keeps all 29 channels.
    schedule = (training.FitWindow(slice(0, 144), None, slice(144, 288)),)
    power = np.full((288, 10), 10.)
    captured = []

    def fake_day_ahead(config, power, weather, schedule, *, online=None, issue_days_before=1,
                       sequence_weather=None, spatial_weather=None, ifs_weather=None, observed_wind=None):
        captured.append(ifs_weather.copy() if ifs_weather is not None else None)
        return training.DayAheadForecast(np.full_like(power, len(captured)), None, [{}])

    monkeypatch.setattr(training, "fit_day_ahead", fake_day_ahead)
    training._fit_ensemble(cfg, power, None, schedule, None, 1, None, None, weather)
    assert captured[0].shape[-1] == 29
    assert captured[1].shape[-1] == 26
    np.testing.assert_equal(captured[1][..., :12], weather[..., :12])
    np.testing.assert_equal(captured[1][..., 12:15], weather[..., 15:18])
    np.testing.assert_equal(captured[1][..., 15:], weather[..., 18:])


def test_drop_operational_12z_sources_config_validation():
    raw = json.loads(Path("configs/experiments/v28_d1_02_trans_keep_aifs.json").read_text())
    parsed = parse_experiment_config(json.dumps(raw).encode()).document
    assert parsed["model"]["ensemble"]["members"][0]["drop_operational_12z_sources"] == ["ifs_oper_12z"]
    both = json.loads(json.dumps(raw))
    both["model"]["ensemble"]["members"][0]["drop_operational_12z"] = True
    with pytest.raises(ValueError, match="mutually exclusive"):
        parse_experiment_config(json.dumps(both).encode())
    missing = json.loads(json.dumps(raw))
    missing["data"].pop("ifs_oper_12z_snapshot")
    with pytest.raises(ValueError, match="Dropping operational 12Z sources"):
        parse_experiment_config(json.dumps(missing).encode())
    empty = json.loads(json.dumps(raw))
    empty["model"]["ensemble"]["members"][0]["drop_operational_12z_sources"] = []
    with pytest.raises(ValueError):
        parse_experiment_config(json.dumps(empty).encode())
    unknown = json.loads(json.dumps(raw))
    unknown["model"]["ensemble"]["members"][0]["drop_operational_12z_sources"] = ["gfs_18z"]
    with pytest.raises(ValueError):
        parse_experiment_config(json.dumps(unknown).encode())


def test_pointwise_bypass_config_splits_trunk_and_bypass_channels(monkeypatch):
    from windpower.fleet import experiment_training as training

    raw = json.loads(Path("configs/experiments/v27_d1_02_ens_aifs_analogue.json").read_text())
    raw["model"]["ensemble"] = {
        "members": [raw["model"]["ensemble"]["members"][0]],
        "frozen_weights": [0.5, 0.5],
        "weight_source": "unit_test",
    }
    member = raw["model"]["ensemble"]["members"][0]
    member.pop("drop_operational_12z")
    member["pointwise_bypass_12z"] = True
    cfg = parse_experiment_config(json.dumps(raw).encode())
    assert training._ifs_channel_layout(cfg) == (12, 6, 11)
    weather = np.arange(2 * 36 * 29, dtype=float).reshape(2, 36, 29)
    main, bypass = training._split_operational_12z_bypass(cfg, weather)
    assert main.shape == (2, 36, 23) and bypass.shape == (2, 36, 6)
    np.testing.assert_equal(main, np.concatenate((weather[..., :12], weather[..., 18:]), axis=-1))
    np.testing.assert_equal(bypass, weather[..., 12:18])

    raw_aifs = json.loads(json.dumps(raw))
    raw_aifs["model"]["ensemble"]["members"][0]["pointwise_bypass_12z"] = ["aifs_single_12z"]
    cfg_aifs = parse_experiment_config(json.dumps(raw_aifs).encode())
    main_aifs, bypass_aifs = training._split_operational_12z_bypass(cfg_aifs, weather)
    np.testing.assert_equal(main_aifs, main)
    assert bypass_aifs.shape == (2, 36, 3)
    np.testing.assert_equal(bypass_aifs, weather[..., 15:18])
    with pytest.raises(ValueError, match="channel layout"):
        training._split_operational_12z_bypass(cfg, weather[..., :20])

    schedule = (training.FitWindow(slice(0, 144), None, slice(144, 288)),)
    power = np.full((288, 10), 10.)
    captured = []

    def fake_day_ahead(config, power, weather, schedule, *, online=None, issue_days_before=1,
                       sequence_weather=None, spatial_weather=None, ifs_weather=None, observed_wind=None,
                       bypass_weather=None):
        captured.append((None if ifs_weather is None else ifs_weather.copy(),
                         None if bypass_weather is None else bypass_weather.copy()))
        return training.DayAheadForecast(np.full_like(power, len(captured)), None, [{}])

    monkeypatch.setattr(training, "fit_day_ahead", fake_day_ahead)
    training._fit_ensemble(cfg, power, None, schedule, None, 1, None, None, weather)
    assert captured[0][0].shape[-1] == 29 and captured[0][1] is None
    assert captured[1][0].shape[-1] == 23 and captured[1][1].shape[-1] == 6
    np.testing.assert_equal(captured[1][0], main)
    np.testing.assert_equal(captured[1][1], bypass)


def test_pointwise_bypass_config_validation():
    raw = json.loads(Path("configs/experiments/v29_d1_01_pointwise_bypass_12z.json").read_text())
    parsed = parse_experiment_config(json.dumps(raw).encode()).document
    assert parsed["model"]["ensemble"]["members"][0]["pointwise_bypass_12z"] is True
    both = json.loads(json.dumps(raw))
    both["model"]["ensemble"]["members"][0]["drop_operational_12z"] = True
    with pytest.raises(ValueError, match="mutually exclusive"):
        parse_experiment_config(json.dumps(both).encode())
    both_sources = json.loads(json.dumps(raw))
    both_sources["model"]["ensemble"]["members"][0]["drop_operational_12z_sources"] = ["ifs_oper_12z"]
    with pytest.raises(ValueError, match="mutually exclusive"):
        parse_experiment_config(json.dumps(both_sources).encode())
    aifs = json.loads(Path("configs/experiments/v29_d1_02_pointwise_bypass_aifs.json").read_text())
    missing = json.loads(json.dumps(aifs))
    missing["data"].pop("aifs_single_12z_snapshot")
    missing["data"]["aifs_single_12z_causal_debias"] = False
    with pytest.raises(ValueError, match="Pointwise bypass 12Z requires pinned snapshots"):
        parse_experiment_config(json.dumps(missing).encode())
    empty = json.loads(json.dumps(raw))
    empty["model"]["ensemble"]["members"][0]["pointwise_bypass_12z"] = []
    with pytest.raises(ValueError):
        parse_experiment_config(json.dumps(empty).encode())
    unknown = json.loads(json.dumps(raw))
    unknown["model"]["ensemble"]["members"][0]["pointwise_bypass_12z"] = ["gfs_18z"]
    with pytest.raises(ValueError):
        parse_experiment_config(json.dumps(unknown).encode())


def test_day_transformer_bypass_standardizer_fits_training_days_only(monkeypatch):
    from windpower.fleet import models
    from windpower.fleet.models import DayTransformerModel, TransformerTraining

    captured = []

    def fake_train(arrays, settings):
        captured.append({key: value.copy() for key, value in arrays.items()})
        rows = len(arrays["predict_weather"])
        turbines = arrays["refit_capacity"].shape[0]
        return np.zeros((rows, turbines, STEPS_PER_DAY), dtype=np.float32), {"parameters": 0}

    monkeypatch.delenv("WINDPOWER_TORCH_PYTHON", raising=False)
    monkeypatch.setattr(models, "train_transformer", fake_train)
    days, turbines = 4, 2
    weather = np.ones((days, 36, 4))
    padding = np.zeros((days, 36), dtype=bool)
    history = np.ones((days, 24, turbines, 6))
    bypass = np.arange(days * 24 * 3, dtype=float).reshape(days, 24, 3) * .25
    bypass[0, 0, 0] = np.nan
    power = np.ones((days, turbines, STEPS_PER_DAY))
    weights = np.ones_like(power)
    training = TransformerTraining(np.array([0, 1]), np.full(turbines, 100.), 200.,
                                   weights[:2], weights[:2, :, 0])
    model = DayTransformerModel({"device": "cpu"})
    estimates, _ = model.fit_predict(
        weather, padding, history, power, training, np.array([2, 3]),
        selection=None, inner=None, early_stop={"seeds": [1]}, bypass=bypass,
    )
    assert estimates.shape == (2, turbines, STEPS_PER_DAY)
    arrays = captured[0]
    assert arrays["refit_bypass"].shape == (2, 24, 3)
    assert arrays["refit_bypass_mask"].shape == (2, 24, 3)
    assert arrays["refit_bypass_mask"].dtype == bool
    assert not arrays["refit_bypass_mask"][0, 0, 0]
    assert arrays["refit_bypass"][0, 0, 0] == 0
    training_values = bypass[:2]
    finite = np.isfinite(training_values)
    center = np.where(finite, training_values, 0.).sum(axis=(0, 1)) / finite.sum(axis=(0, 1))
    variance = (np.where(finite, (training_values - center) ** 2, 0.).sum(axis=(0, 1))
                / finite.sum(axis=(0, 1)))
    scale = np.sqrt(variance)
    expected = np.where(finite, (training_values - center) / scale, 0.)
    np.testing.assert_allclose(arrays["refit_bypass"], expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(arrays["refit_bypass_mask"], finite)
    predicted_expected = (bypass[2:] - center) / scale
    np.testing.assert_allclose(arrays["predict_bypass"], predicted_expected, rtol=1e-6, atol=1e-6)
    assert not np.allclose(center, bypass.reshape(-1, 3).mean(axis=0))


def test_local_ifs_wind_hard_kernel_matches_legacy_reference():
    rng = np.random.default_rng(5)
    days = 4
    ifs = rng.normal(size=(days, 36, 6)) * 2 + [4., 3., 5., 2., 1., 3.]
    ifs[0, 10, 0] = np.nan
    wind = np.full((days * STEPS_PER_DAY, 10), 4.)
    wind[::7] = np.nan
    from windpower.fleet.features import fleet_hourly_wind

    output = local_ifs_wind(ifs, wind, kernel="hard")
    history = ifs[:, 6:30, :3].reshape(-1, 3)
    hourly = fleet_hourly_wind(wind).ravel()
    residual = hourly - history[:, 2]
    expected = np.full((*ifs.shape[:2], 1), np.nan)
    for day in range(1, days):
        end = (day - 1) * 24 + 8
        past = slice(max(0, end - 28 * 24), end)
        delta = ifs[day, :, None, :2] - history[None, past, :2]
        similar = (np.square(delta).sum(axis=-1) <= 4.) & np.isfinite(residual[past])
        count = similar.sum(axis=1)
        total = np.where(similar, residual[past], 0.).sum(axis=1)
        bias = np.divide(total, count, out=np.full(total.shape, np.nan), where=count >= 6)
        expected[day, :, 0] = np.maximum(0., ifs[day, :, 2] + bias)
    np.testing.assert_equal(output, expected)
    with pytest.raises(ValueError, match="kernel"):
        local_ifs_wind(ifs, wind, kernel="unknown")


def test_local_ifs_wind_diurnal_gaussian_phase_weighting_fallback_and_causality():
    ifs = np.zeros((3, 36, 6))
    ifs[..., :3] = [5., 0., 5.]
    wind = np.full((3 * STEPS_PER_DAY, 10), np.nan)
    wind[:6] = 7.  # Day-0 hour 0 has residual +2 m/s.
    wind[36:42] = 3.  # Day-0 hour 6 has residual -2 m/s.
    result = local_ifs_wind(ifs, wind, kernel="diurnal_gaussian")
    expected_bias = 2. * (1. - np.exp(-2.)) / (1. + np.exp(-2.))
    assert result[1, 24, 0] == pytest.approx(5. + expected_bias)
    changed_wind = wind.copy()
    changed_wind[48:] = 100.  # After the D-1 08:00 issue cutoff.
    changed_ifs = ifs.copy()
    changed_ifs[0, 14:] = [1., 2., 3., 4., 5., 6.]  # Day-0 hours 8+ never enter history.
    np.testing.assert_array_equal(
        local_ifs_wind(changed_ifs, changed_wind, kernel="diurnal_gaussian")[1],
        result[1],
    )
    zero_wind = local_ifs_wind(ifs, np.full_like(wind, np.nan), kernel="diurnal_gaussian")
    assert zero_wind[1, 24, 0] == 5.  # No valid history falls back to the issued speed.


def test_local_wind_kernel_config_and_transformer_channel_layout():
    from dataclasses import replace
    from windpower.fleet.experiment_training import _transformer_turbine_channels

    cfg = parse_experiment_config(Path("configs/experiments/v30_d1_01_diurnal_kernel.json").read_bytes())
    assert cfg.document["data"]["ifs_ens"]["local_wind_kernel"] == "diurnal_gaussian"
    bad = json.loads(Path("configs/experiments/v30_d1_01_diurnal_kernel.json").read_text())
    bad["data"]["ifs_ens"]["local_wind_correction"] = False
    bad["data"]["ifs_ens"]["local_wind_aifs_blend"] = False
    with pytest.raises(ValueError, match="kernel"):
        parse_experiment_config(json.dumps(bad).encode())
    film = parse_experiment_config(Path("configs/experiments/v30_d1_02_turbine_film.json").read_bytes())
    member_model = film.document["model"]["ensemble"]["members"][0]
    assert member_model["drop_operational_12z"] is True
    member = replace(film, document=film.document | {"model": member_model})
    # 28 sequence + 6 GFS spatial + (12 ENS/spatial + 11 local wind, 12Z dropped) = 57.
    channels, raw = _transformer_turbine_channels(member, 57, 28)
    assert raw == 57 and channels == tuple(range(47, 57))
    # Local-wind reference removes the 11 local channels, keeping 12 ENS/spatial channels.
    reference_channels, reference_raw = _transformer_turbine_channels(member, 46, 28)
    assert reference_channels == () and reference_raw == 46
    with pytest.raises(ValueError, match="FiLM channel layout"):
        _transformer_turbine_channels(member, 55, 28)
    with pytest.raises(ValueError, match="FiLM channel layout"):
        _transformer_turbine_channels(member, 61, 28)
    invalid = json.loads(Path("configs/experiments/v30_d1_02_turbine_film.json").read_text())
    invalid["data"]["ifs_ens"]["site_wind_model"]["params"].pop("deviation_only")
    with pytest.raises(ValueError, match="FiLM"):
        parse_experiment_config(json.dumps(invalid).encode())
    invalid = json.loads(Path("configs/experiments/v30_d1_03_multiscale_conv.json").read_text())
    invalid["model"]["ensemble"]["members"][0]["params"]["num_layers"] = 1
    with pytest.raises(ValueError, match="Multi-scale"):
        parse_experiment_config(json.dumps(invalid).encode())


def test_v31_oper_speed_interpolation_and_guarded_oof_configs():
    base = Path("configs/experiments")
    scalar = parse_experiment_config((base / "v31_d1_01_scalar_speed_interp.json").read_bytes())
    assert scalar.document["data"]["oper_12z_scalar_speed_interp"] is True
    assert "ifs_oper_12z_spatial_mean" not in scalar.document["data"]
    assert "min_member_weight" not in scalar.document["model"]["ensemble"]
    combined = parse_experiment_config((base / "v31_d1_02_ifs_3x3_mean_speed.json").read_bytes())
    assert combined.document["data"]["oper_12z_scalar_speed_interp"] is True
    assert combined.document["data"]["ifs_oper_12z_spatial_mean"] is True
    guarded = parse_experiment_config((base / "v31_d1_03_diurnal_kernel_guarded_oof.json").read_bytes())
    assert guarded.document["model"]["ensemble"]["min_member_weight"] == 0.25
    assert guarded.document["data"]["ifs_ens"]["local_wind_kernel"] == "diurnal_gaussian"

    invalid = json.loads((base / "v31_d1_03_diurnal_kernel_guarded_oof.json").read_text())
    invalid["model"]["ensemble"]["min_member_weight"] = 0.6
    with pytest.raises(ValueError):
        parse_experiment_config(json.dumps(invalid).encode())
    invalid = json.loads((base / "v31_d1_02_ifs_3x3_mean_speed.json").read_text())
    del invalid["data"]["ifs_oper_12z_snapshot"]
    with pytest.raises(ValueError, match="spatial mean"):
        parse_experiment_config(json.dumps(invalid).encode())
    invalid = json.loads((base / "v31_d1_01_scalar_speed_interp.json").read_text())
    del invalid["data"]["ifs_oper_12z_snapshot"]
    del invalid["data"]["aifs_single_12z_snapshot"]
    invalid["data"]["aifs_single_12z_causal_debias"] = False
    with pytest.raises(ValueError, match="Scalar operational 12Z"):
        parse_experiment_config(json.dumps(invalid).encode())


def test_aifs_18z_channel_layout_and_transformer_isolation(monkeypatch):
    from dataclasses import replace
    from windpower.fleet import experiment_training as training

    folder = Path("configs/experiments")
    v27 = parse_experiment_config((folder / "v27_d1_02_ens_aifs_analogue.json").read_bytes())
    assert training._ifs_channel_layout(v27) == (12, 6, 11)
    only18 = parse_experiment_config((folder / "v32_d1_01_aifs18z_replace_12z.json").read_bytes())
    assert training._ifs_channel_layout(only18) == (12, 6, 11)
    both = parse_experiment_config((folder / "v32_d1_02_aifs12z_18z_both.json").read_bytes())
    assert training._ifs_channel_layout(both) == (12, 9, 11)

    member_cfg = replace(only18, document=only18.document | {"model": only18.document["model"]["ensemble"]["members"][0]})
    weather = np.arange(2 * 36 * 29, dtype=float).reshape(2, 36, 29)
    dropped = training._drop_operational_12z_channels(member_cfg, weather)
    assert dropped.shape == (2, 36, 23)
    np.testing.assert_equal(dropped, np.concatenate((weather[..., :12], weather[..., 18:]), axis=-1))

    both_member = replace(both, document=both.document | {"model": both.document["model"]["ensemble"]["members"][0]})
    weather_both = np.arange(2 * 36 * 32, dtype=float).reshape(2, 36, 32)
    dropped_both = training._drop_operational_12z_channels(both_member, weather_both)
    assert dropped_both.shape == (2, 36, 23)
    np.testing.assert_equal(dropped_both,
                            np.concatenate((weather_both[..., :12], weather_both[..., 21:]), axis=-1))

    raw_select = json.loads((folder / "v32_d1_02_aifs12z_18z_both.json").read_text())
    raw_select["model"]["ensemble"]["members"][0].pop("drop_operational_12z")
    raw_select["model"]["ensemble"]["members"][0]["drop_operational_12z_sources"] = ["aifs_single_18z"]
    select_cfg = parse_experiment_config(json.dumps(raw_select).encode())
    select_member = replace(select_cfg, document=select_cfg.document | {
        "model": select_cfg.document["model"]["ensemble"]["members"][0]})
    selected = training._drop_operational_12z_channels(select_member, weather_both)
    assert selected.shape == (2, 36, 29)
    np.testing.assert_equal(selected, np.concatenate((weather_both[..., :18], weather_both[..., 21:]), axis=-1))

    # The Transformer member drops every enabled operational source; LightGBM keeps all channels.
    raw = json.loads((folder / "v32_d1_01_aifs18z_replace_12z.json").read_text())
    raw["model"]["ensemble"] = {
        "members": [raw["model"]["ensemble"]["members"][0]],
        "frozen_weights": [0.5, 0.5],
        "weight_source": "unit_test",
    }
    cfg = parse_experiment_config(json.dumps(raw).encode())
    schedule = (training.FitWindow(slice(0, 144), None, slice(144, 288)),)
    power = np.full((288, 10), 10.)
    captured = []

    def fake_day_ahead(config, power, weather, schedule, *, online=None, issue_days_before=1,
                       sequence_weather=None, spatial_weather=None, ifs_weather=None, observed_wind=None):
        captured.append(ifs_weather.copy() if ifs_weather is not None else None)
        return training.DayAheadForecast(np.full_like(power, len(captured)), None, [{}])

    monkeypatch.setattr(training, "fit_day_ahead", fake_day_ahead)
    training._fit_ensemble(cfg, power, None, schedule, None, 1, None, None, weather)
    assert captured[0].shape[-1] == 29
    assert captured[1].shape[-1] == 23
    np.testing.assert_equal(captured[1], np.concatenate((weather[..., :12], weather[..., 18:]), axis=-1))


def test_aifs_18z_causal_debias_is_causal_and_only_changes_18z(monkeypatch):
    from windpower.fleet import experiment

    raw = json.loads(Path("configs/experiments/v32_d1_01_aifs18z_replace_12z.json").read_text())
    data = raw["data"]
    data["ifs_ens"].pop("site_wind_model")
    data["ifs_ens"]["local_wind_correction"] = False
    data["ifs_ens"]["local_wind_aifs_blend"] = False
    start, end = datetime(2025, 9, 1), datetime(2025, 10, 2)
    days = (end - start).days
    ensemble = np.full((days, 36, 12), 5.)

    def make_oper(speed):
        oper = np.full((days, 36, 3), np.nan)
        oper[:, 6:30, 0] = speed * 0.6
        oper[:, 6:30, 1] = speed * 0.8
        oper[:, 6:30, 2] = speed
        return oper

    ifs_oper, aifs18_oper = make_oper(6.), make_oper(7.)
    observed = np.full((days * STEPS_PER_DAY, 10), 8.)
    monkeypatch.setattr(experiment, "_load_power", lambda *a: (None, (24.75, 109.75), None))
    monkeypatch.setattr(experiment, "load_gfs", lambda *a, **kw: (None, "gfs"))
    monkeypatch.setattr(experiment, "_transformer_context", lambda *a: (None, "gfs"))
    monkeypatch.setattr(experiment, "_ensemble_context", lambda *a, **kw: (ensemble, "base", {}))
    monkeypatch.setattr(experiment, "load_oper_context",
                        lambda snapshot, grid, first, stop, model, **kw:
                        ifs_oper.copy() if model == "ifs" else aifs18_oper.copy())

    def read_scada(*a, **kw):
        return observed.copy()[..., None], (24.75, 109.75)

    monkeypatch.setattr(experiment, "read_scada_matrix", read_scada)
    data["aifs_single_18z_causal_debias"] = False
    baseline = experiment._load_day_ahead(data, start, end)
    assert baseline[6].shape == (days, 36, 18)
    np.testing.assert_equal(baseline[6][..., :12], ensemble)
    np.testing.assert_equal(baseline[6][..., 12:15], ifs_oper)
    np.testing.assert_equal(baseline[6][..., 15:], aifs18_oper)
    assert "aifs_single_18z_causal_debias" not in baseline[7]

    data["aifs_single_18z_causal_debias"] = True
    enabled = experiment._load_day_ahead(data, start, end)
    assert enabled[6].shape == baseline[6].shape
    np.testing.assert_equal(enabled[6][..., :15], baseline[6][..., :15])
    assert not np.array_equal(enabled[6][..., 15:], aifs18_oper)
    np.testing.assert_allclose(enabled[6][14:, 6:30, 17], 8.)
    np.testing.assert_allclose(enabled[6][:14, 6:30, 17], 7.)
    audit = enabled[7]["aifs_single_18z_causal_debias"]
    assert audit["mode"] == "scalar"
    assert audit["minimum_valid_days"] == 14
    assert audit["mean_bias_ms"] == pytest.approx(1.)
    assert "aifs_single_12z_causal_debias" not in enabled[7]

    changed = observed.copy()
    changed[((16 - 1) * 24 + 8) * 6:] += 25.
    monkeypatch.setattr(experiment, "read_scada_matrix",
                        lambda *a, **kw: (changed.copy()[..., None], (24.75, 109.75)))
    future = experiment._load_day_ahead(data, start, end)
    np.testing.assert_array_equal(future[6][:17, :, 15:], enabled[6][:17, :, 15:])
    assert not np.allclose(future[6][17, 6:30, 17], enabled[6][17, 6:30, 17])


def test_local_wind_aifs_blend_prefers_18z_and_falls_back_to_12z_then_ens(monkeypatch):
    from windpower.fleet import experiment

    start, end = datetime(2025, 1, 1), datetime(2025, 1, 3)
    days = 2
    ensemble = np.full((days, 36, 12), 5.)
    oper12 = np.full((days, 36, 3), np.nan)
    oper12[:, 6:30, :] = [2., 0., 2.]
    oper18 = np.full((days, 36, 3), np.nan)
    oper18[:, 6:30, :] = [3., 0., 3.]
    oper18[0, 10, :] = np.nan          # 18Z missing -> 12Z
    oper12[0, 11, :] = np.nan          # both missing -> pure ENS
    oper18[0, 11, :] = np.nan
    oper18[0, 12, 2] = np.nan          # partial 18Z -> 12Z for the whole hour
    captured = []

    def fake_local(ifs, nacelle, *, issue_days_before=1):
        captured.append(ifs.copy())
        return np.zeros((len(ifs), 36, 1))

    monkeypatch.setattr(experiment, "local_ifs_wind", fake_local)
    monkeypatch.setattr(experiment, "read_scada_matrix",
                        lambda *a, **kw: (np.full((days * STEPS_PER_DAY, 10, 1), 8.), (0., 0.)))
    monkeypatch.setattr(experiment, "_load_power", lambda *a: (None, (24.75, 109.75), None))
    monkeypatch.setattr(experiment, "load_gfs", lambda *a, **kw: (None, "gfs"))
    monkeypatch.setattr(experiment, "_transformer_context", lambda *a: (None, "gfs"))
    monkeypatch.setattr(experiment, "_ensemble_context", lambda *a, **kw: (ensemble.copy(), "base", {}))
    monkeypatch.setattr(experiment, "load_oper_context",
                        lambda snapshot, grid, first, stop, model, **kw:
                        oper12.copy() if model == "aifs-single" else oper18.copy())

    def load(name, sources):
        raw = json.loads(Path(f"configs/experiments/{name}.json").read_text())
        data = raw["data"]
        data["ifs_ens"].pop("site_wind_model")
        data["ifs_ens"]["local_wind_correction"] = True
        data["ifs_ens"]["local_wind_aifs_blend"] = True
        for source in ("ifs_oper_12z", "aifs_single_12z", "aifs_single_18z"):
            if source in sources:
                data[f"{source}_snapshot"] = data.get(f"{source}_snapshot", "a" * 64)
            else:
                data.pop(f"{source}_snapshot", None)
            data.pop(f"{source}_causal_debias", None)
        data["ifs_ens"]["reference_drop_operational"] = False
        return data

    both = load("v32_d1_02_aifs12z_18z_both", {"ifs_oper_12z", "aifs_single_12z", "aifs_single_18z"})
    captured.clear()
    result = experiment._load_day_ahead(both, start, end)
    blended = captured[-1]
    assert blended.shape == (days, 36, 6)
    np.testing.assert_equal(blended[:, :6], 5.)
    np.testing.assert_equal(blended[:, 30:], 5.)
    np.testing.assert_allclose(blended[0, 10, :3], [3.5, 2.5, 3.5])
    np.testing.assert_equal(blended[0, 11, :3], [5., 5., 5.])
    np.testing.assert_allclose(blended[0, 12, :3], [3.5, 2.5, 3.5])
    np.testing.assert_allclose(blended[0, 13, :3], [4., 2.5, 4.])
    assert result[7]["local_wind_aifs_blend"] is True

    only18 = load("v32_d1_01_aifs18z_replace_12z", {"ifs_oper_12z", "aifs_single_18z"})
    captured.clear()
    experiment._load_day_ahead(only18, start, end)
    expected18 = np.broadcast_to([4., 2.5, 4.], (days, 24, 3)).copy()
    expected18[0, [4, 5, 6]] = [5., 5., 5.]  # Missing 18Z hours fall back to pure ENS.
    np.testing.assert_allclose(captured[-1][:, 6:30, :3], expected18)

    only12 = load("v27_d1_02_ens_aifs_analogue", {"ifs_oper_12z", "aifs_single_12z"})
    captured.clear()
    experiment._load_day_ahead(only12, start, end)
    legacy = captured[-1]
    ens = ensemble[:, :, :3]
    target = ens.copy()
    finite = np.isfinite(oper12[:, 6:30]).all(axis=-1, keepdims=True)
    target[:, 6:30] = np.where(finite, 0.5 * ens[:, 6:30] + 0.5 * oper12[:, 6:30], ens[:, 6:30])
    np.testing.assert_array_equal(legacy[:, :, :3], target)
    assert legacy.shape == (days, 36, 6)


def test_aifs_18z_configs_and_reference_drop_operational(monkeypatch):
    from windpower.fleet import experiment_training as training

    folder = Path("configs/experiments")
    only18 = parse_experiment_config((folder / "v32_d1_01_aifs18z_replace_12z.json").read_bytes())
    both = parse_experiment_config((folder / "v32_d1_02_aifs12z_18z_both.json").read_bytes())
    assert only18.document["data"]["aifs_single_18z_causal_debias"] is True
    assert both.document["data"]["aifs_single_12z_snapshot"] != both.document["data"]["aifs_single_18z_snapshot"]
    invalid = json.loads((folder / "v32_d1_01_aifs18z_replace_12z.json").read_text())
    invalid["data"].pop("aifs_single_18z_snapshot")
    with pytest.raises(ValueError, match="Causal AIFS 18Z debias"):
        parse_experiment_config(json.dumps(invalid).encode())
    invalid = json.loads((folder / "v32_d1_01_aifs18z_replace_12z.json").read_text())
    invalid["data"]["aifs_single_18z_causal_debias"] = False
    with pytest.raises(ValueError, match="Local wind AIFS blending"):
        parse_experiment_config(json.dumps(invalid).encode())

    raw = json.loads((folder / "v32_d1_01_aifs18z_replace_12z.json").read_text())
    raw["data"]["ifs_ens"]["reference_drop_operational"] = True
    cfg = parse_experiment_config(json.dumps(raw).encode())
    schedule = (training.FitWindow(slice(0, 144), None, slice(144, 288)),)
    power = np.full((288, 10), 10.)
    weather = np.arange(2 * 36 * 29, dtype=float).reshape(2, 36, 29)
    seen = []

    def fit(config, power, gfs, schedule, online, lead, sequence, spatial, ifs, *, observed_wind=None):
        seen.append(ifs.copy())
        return training.DayAheadForecast(np.zeros_like(power), None, [{}])

    monkeypatch.setattr(training, "_fit_ensemble", fit)
    result = training.fit_day_ahead(cfg, power, None, schedule, ifs_weather=weather)
    np.testing.assert_equal(seen[0], weather)
    np.testing.assert_equal(seen[1], weather[..., :12])
    assert result.fits[0]["local_wind_blend"]["reference_drop_operational"] is True
    assert result.fits[0]["local_wind_blend"]["reference_channels"] == 12

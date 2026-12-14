import json
from contextlib import nullcontext
from datetime import date, datetime, time, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from windpower.data.scada_grid import STEP, STEPS_PER_DAY
from windpower.evaluation.guangxi import BEIJING
from windpower.fleet import data
from windpower.fleet.evaluation import compare_days, power_bands, score_native_d1_proxy, score_resampled_d1_proxy
from windpower.fleet.features import (
    curve_inputs, daily_power_history, daily_weather_context, design, feature_rows, scada_state_features,
)
from windpower.fleet.models import (
    BaseFleetModel, LightGBMFleetModel, PhysicsCurveModel, WeightedCurveModel, inverse_denominator_weights,
    suspect_operation_weights,
)
from windpower.fleet.runners import d1_gfs_turbines


def test_availability_curve_cleaning_grades_deficits_and_default_mode_is_unchanged():
    rng = np.random.default_rng(7)
    wind = rng.uniform(0., 20., 4000)
    healthy = np.clip((wind - 3.) / 9., 0., 1.) * 1000.
    power = healthy + rng.normal(0., 20., wind.shape)
    curtailed = (wind > 10.) & (rng.random(wind.shape) < .3)
    power = np.where(curtailed, power * .05, power)
    binary = {"minimum_wind_ms": 8., "maximum_power_fraction": .02, "weight_factor": .25}
    np.testing.assert_array_equal(
        suspect_operation_weights(wind, power, 1000., binary),
        np.where((wind >= 8.) & (power <= 20.), .25, 1.))
    availability = {**binary, "mode": "availability_curve"}
    weights = suspect_operation_weights(wind, power, 1000., availability)
    assert weights.shape == power.shape
    assert weights[curtailed].mean() < weights[~curtailed].mean()
    assert (weights >= .2).all() and (weights <= 1.).all()
    # Broadcast wind (one speed per hour) over turbines keeps the power shape.
    broadcast = suspect_operation_weights(wind[:, None], np.column_stack((power, power)), 1000., availability)
    assert broadcast.shape == (wind.shape[0], 2)
    sparse = suspect_operation_weights(wind[:5], power[:5], 1000., availability)
    np.testing.assert_array_equal(sparse, 1.)  # unpopulated bins fall back to neutral weights
    grouped_wind = np.repeat(wind.reshape(20, 200)[:, None, :], 3, axis=1)
    grouped_power = np.stack([power.reshape(20, 200)] * 3, axis=1)
    grouped = suspect_operation_weights(grouped_wind[:, :1], grouped_power,
                                        np.array([[1000.], [1000.], [1000.]]), availability)
    assert grouped.shape == grouped_power.shape
    assert grouped[:, 0].mean() < 1.


def test_cleaning_multiplier_uses_observed_wind_when_panel_carries_it():
    from windpower.fleet.experiment_training import FeaturePanel, _cleaning_multiplier

    rng = np.random.default_rng(11)
    count = 3000
    observed = rng.uniform(0., 20., count)
    power = np.clip((observed - 3.) / 9., 0., 1.) * 1000. + rng.normal(0., 15., count)
    curtailed = (observed > 10.) & (rng.random(count) < .4)
    power = np.where(curtailed, power * .05, power)
    forecast = observed.copy()
    forecast[(observed < 4.)] = 15.  # forecast busts the panel feature alone would punish
    base = np.column_stack((forecast, np.ones(count), np.ones(count)))
    panel = FeaturePanel(base, np.empty((0, 0)), 0, np.ones(count, bool), power, observed)
    settings = {"training_cleaning": {"minimum_wind_ms": 8., "maximum_power_fraction": .02,
                                       "weight_factor": .25, "mode": "availability_curve"}}
    weights = _cleaning_multiplier(settings, panel, slice(0, count), 1000.)
    assert weights[curtailed].mean() < .6
    assert weights[(observed < 4.) & ~curtailed].mean() > .9
    legacy = _cleaning_multiplier({"training_cleaning": {"minimum_wind_ms": 8.,
                                                         "maximum_power_fraction": .02,
                                                         "weight_factor": .25}}, panel, slice(0, count), 1000.)
    np.testing.assert_array_equal(legacy, np.where((forecast >= 8.) & (power <= 20.), .25, 1.))


def test_gfs_variables_and_release_cutoff(monkeypatch):
    start = datetime(2025, 10, 21)
    issued, valid, cutoff = data.day_times(start.date(), 18)
    grid = (24.75, 109.25)
    rows = [
        ("registered:18Z", *grid, issued, valid, cutoff, "first", "etag", 3.0, 4.0),
        ("registered:18Z", *grid, issued, valid + data.HOUR, cutoff + timedelta(seconds=1),
         "late", "etag", 30.0, 40.0),
    ]
    connection = SimpleNamespace(connection=SimpleNamespace(cursor=lambda: nullcontext(object())))
    monkeypatch.setattr(data, "local_database", lambda: SimpleNamespace(connect=lambda: nullcontext(connection)))
    monkeypatch.setattr(data, "read_rows", lambda cursor, snapshot, grid, left, right: rows)

    end = start + data.DAY
    standard, digest = data.load_gfs("registered", grid, start, end, cycle=18, allow_missing=True)
    extended, other_digest = data.load_gfs(
        "registered", grid, start, end, cycle=18, allow_missing=True,
        variables=("wind_v_100m", "wind_speed_100m", "wind_u_100m", "wind_direction_100m"),
    )
    assert standard.shape == (24, 2)
    assert extended.shape == (24, 4)
    assert standard[0, 0] == 5
    np.testing.assert_array_equal(extended[0], [4, 5, 3, standard[0, 1]])
    assert np.isnan(extended[1:]).all()
    assert other_digest == digest

    rows.extend(("registered:18Z", *grid, issued, valid + n * data.HOUR, cutoff, str(n), "etag", 3., 4.)
                for n in range(2, 24))
    with pytest.raises(ValueError, match="after cutoff"):
        data.load_gfs("registered", grid, start, end, cycle=18)
    rows[0] = (*rows[0][:3], cutoff + data.HOUR, *rows[0][4:])
    with pytest.raises(ValueError, match="Invalid archive visibility"):
        data.load_gfs("registered", grid, start, end, cycle=18, allow_missing=True)


def test_scada_query_keeps_cutoff_inclusive_and_window_end_exclusive(monkeypatch):
    start = datetime(2025, 10, 20, 8, 30)
    cutoff = start + STEP
    cursor = MagicMock()
    cursor.execute.return_value.fetchone.return_value = (24.75, 109.25)
    cursor.__iter__.return_value = [("F01", start, 70.), ("F01", cutoff, 80.)]
    connection = SimpleNamespace(connection=SimpleNamespace(
        driver_connection=SimpleNamespace(cursor=lambda **kwargs: nullcontext(cursor)),
    ))
    monkeypatch.setattr(data, "local_database", lambda: SimpleNamespace(connect=lambda: nullcontext(connection)))
    cfg = dict(turbines=["F01"], archive_sha256="registered", partition="validation")
    end = start + 3 * STEP
    result, _ = data.read_scada_matrix(cfg, start, end, ["grid_active_power_kw"], scada_cutoff=cutoff)
    query, params = cursor.execute.call_args.args
    assert "observed_at <= %s" in query
    assert params[-3:] == (start, end, cutoff)
    np.testing.assert_array_equal(result[:, 0, 0], [70., 80., np.nan])

    cursor.__iter__.return_value = [("F01", start, 70.)]
    result, _ = data.read_scada_matrix(cfg, start, end, ["grid_active_power_kw"])
    query, params = cursor.execute.call_args.args
    assert "observed_at < %s" in query
    assert "observed_at <= %s" not in query
    assert params[-2:] == (start, end)
    np.testing.assert_array_equal(result[:, 0, 0], [70., np.nan, np.nan])


def test_daily_weather_context_stays_inside_issued_day():
    speed = np.r_[np.arange(24.), np.full(24, 1000.)]
    direction = np.r_[350., 10., np.full(46, 10.)]
    context = daily_weather_context(speed, direction, np.ones(48), np.zeros(48), speed + 2)
    assert context[0, 7] == 20
    np.testing.assert_array_equal(context[23 * 6, 5:8], [1, 0, 0])
    assert context[23 * 6, 14] == 11.5
    assert context[24 * 6, 14] == 1000


def test_scada_lowdim_state_includes_0830_only_and_matches_wind_bin():
    day = STEPS_PER_DAY
    power = np.full(36 * day, 100.)
    power[27 * day + 52:] = 200.
    flags = np.ones_like(power)
    weather = np.full(36 * 24, 8.)
    target = 35 * day
    cutoff = 34 * day + 51
    features = scada_state_features(power, flags, weather)
    np.testing.assert_allclose(features[target], [200, 200, 1, 200, 200, 1, 100.])
    power[cutoff + 1:] = 9000
    flags[cutoff + 1:] = 0.
    weather[35 * 24 + 1] = 14.
    altered = scada_state_features(power, flags, weather)
    np.testing.assert_array_equal(features[target], altered[target])
    assert np.isnan(altered[target + 6, -1])
    assert np.isnan(features[0]).all()


def test_extended_weather_uses_same_grib_and_cutoff():
    cursor = MagicMock()
    begin = datetime(2025, 10, 20)
    data.read_extended_gfs_rows(cursor, "snapshot:18Z", "snapshot", (24., 109.), begin, begin + data.DAY)
    query, params = cursor.execute.call_args.args
    assert "w.issued_at = d.issued_at" in query and "w.grib_etag = d.grib_etag" in query
    assert "w.public_at <=" in query
    assert params == ("snapshot", "snapshot:18Z", 24., 109., begin, begin + data.DAY)


def test_medium_interpolation_uses_the_same_run_and_keeps_late_scheduled_hours_missing():
    origin = date(2025, 10, 20)
    issued, _, cutoff = data.day_times(origin, 18)
    target = origin + 6 * data.DAY
    rows = [
        (origin, issued, issued + data.HOUR * lead, release, lead, "grib", "etag", value, 0., 0., 0., 0.)
        for lead, release, value in [(168, cutoff, 4.), (171, cutoff, 10.), (174, cutoff + data.HOUR, 200.)]
    ]
    raw, scheduled = data.medium_weather_grid(rows, target, target + data.DAY, 18, 7)
    assert scheduled[:3].tolist() == [2, 5, 8]
    np.testing.assert_array_equal(raw[:6, 0], [4., 4., 4., 6., 8., 10.])
    assert np.isnan(raw[6:9, 0]).all()
    with pytest.raises(ValueError, match="issue and lead grid"):
        broken = [(origin, issued + data.HOUR, *rows[0][2:])]
        data.medium_weather_grid(broken, target, target + data.DAY, 18, 7)


def test_feature_rows_and_lightgbm_preserve_missing_history():
    day = STEPS_PER_DAY
    power = np.linspace(0, 500, 4 * day)
    power[2 * day + 50] = np.nan
    weather = np.column_stack((np.arange(96), np.linspace(15, 60, 96), np.ones(96)))
    base = curve_inputs(power, weather, wind_columns=(2, 1))
    np.testing.assert_array_equal(base[:, 0], 1)
    history, covered = daily_power_history(power, 1, time(8, 30))
    position = 3 * day
    assert covered[3]
    assert history[3, -1] == power[2 * day + 51]
    with pytest.raises(ValueError, match="cutoff"):
        daily_power_history(power, 1, time(8, 50))
    rows = design(base, history, np.arange(position, position + day), 1)
    assert np.isnan(rows[:, -2]).all()
    assert not feature_rows(rows).any()
    assert feature_rows(rows, allow_nan=True).all()

    model = LightGBMFleetModel(dict(n_estimators=5, min_child_samples=5, n_jobs=1, verbosity=-1), capacity_kw=500)
    assert model.fit(rows, power[position:]) is model
    assert np.isfinite(model.predict(rows)).all()
    assert np.isnan(rows[:, -2]).all()


def test_fleet_model_interface_weights_and_opt_in_postprocessing():
    with pytest.raises(TypeError):
        BaseFleetModel()
    reference = np.array([-50., 20., 100.])
    expected = np.array([25., 25., 1.])
    np.testing.assert_allclose(inverse_denominator_weights(reference, 100.), expected / expected.mean())

    x = np.linspace(1., 17., 80)[:, None]
    y = np.linspace(20., 1200., len(x))
    curve = json.loads(Path("configs/fleet_day_ahead_curve.json").read_text())
    physics = json.loads(Path("configs/physics-experiment.json").read_text())["physics"]
    tree = dict(n_estimators=10, min_child_samples=5, n_jobs=1, verbosity=-1)
    for cls, settings, options in (
        (WeightedCurveModel, curve, {}),
        (PhysicsCurveModel, physics, {}),
        (LightGBMFleetModel, tree, {"capacity_kw": 1200}),
    ):
        estimator = cls(settings, **options)
        clipped = cls(settings, **options, prediction_bounds=(0., 250.))
        assert isinstance(estimator, BaseFleetModel)
        assert estimator.fit(x, y) is estimator
        prediction = estimator.predict(x)
        assert prediction.shape == y.shape and prediction.max() > 250.
        np.testing.assert_array_equal(clipped.fit(x, y).predict(x), np.clip(prediction, 0., 250.))

    early = LightGBMFleetModel(tree, capacity_kw=1200, early_stopping_rounds=2)
    with pytest.raises(ValueError, match="validation fold"):
        early.fit(x[:60], y[:60])
    early.fit(x[:60], y[:60], validation=(x[60:], y[60:]))
    assert 1 <= early.booster_.best_iteration <= tree["n_estimators"]


def test_paired_daily_scores_keep_gaps_and_raw_bands_use_identical_points():
    day = STEPS_PER_DAY
    actual = np.full(9 * day, 1000.)
    baseline = np.full(8 * day, 550.)
    candidate = np.full(8 * day, 650.)
    candidate[3 * day] = np.nan
    models = {"base": baseline, "curve_selected": candidate}
    report = score_native_d1_proxy(actual, models, day, datetime(2025, 10, 20))
    assert report["paired_points"] == 8 * day - 1
    assert report["complete_days"] == 7
    assert report["days"][3]["proxy_accuracy"] == {}
    comparison = compare_days(report, "base")
    assert comparison["improved_days"] == comparison["newly_passing_days"] == 7
    assert comparison["accuracy_difference_95pct"] == pytest.approx([.1, .1])
    high = power_bands(actual[day:], models, 1000)["at_least_80pct"]
    assert high["n"] == high["metrics_mw"]["base"]["n"] == high["metrics_mw"]["curve_selected"]["n"]


def test_resampled_proxy_uses_overlap_and_marks_missing_intervals():
    day = date(2025, 10, 21)
    issued = datetime(2025, 10, 20, 8, 45, tzinfo=BEIJING)
    actual = np.tile([100., 400., 700.], 48)
    forecast = actual + 100.
    options = dict(issued_at=issued, capacity_kw=1000., assume_interval_start=True)
    score = score_resampled_d1_proxy(day, actual, forecast, **options)
    assert score["evaluation_scope"] == "15m_resampled_from_10m_research_proxy"
    assert score["scored_target_count"] == 96
    assert score["MAE_mw"] == pytest.approx(.1)
    assert score["GX_policy_accuracy"] == pytest.approx(1 - np.sqrt((.5**2 + (1/6)**2) / 2))

    forecast[1] = np.nan  # The middle 10-minute interval overlaps both quarter hours.
    incomplete = score_resampled_d1_proxy(day, actual, forecast, **options)
    assert incomplete["scored_target_count"] == 94
    assert incomplete["GX_policy_accuracy"] is None


def test_registered_runner_default_stops_before_test_observations(monkeypatch):
    protocol = json.loads(d1_gfs_turbines.PROTOCOL.read_text())

    def check_query(cfg, start, end, fields, **kwargs):
        assert end == datetime.fromisoformat(protocol["test_start"])
        raise StopIteration

    monkeypatch.setattr(d1_gfs_turbines, "read_scada_matrix", check_query)
    with pytest.raises(StopIteration):
        d1_gfs_turbines.run()


def test_streamed_grid_accepts_unordered_identical_revisions_and_rejects_conflicts():
    start = datetime(2026, 1, 10)
    turbines = {"F02": 0, "F01": 1}
    rows = [("F01", start + STEP, 1., None), ("F02", start, None, None),
            ("F01", start, 2., 3.), ("F01", start + STEP, 1., None)]
    values = np.full((2, 2, 2), np.nan)
    data._fill_scada_grid(values, rows, turbines, start)
    np.testing.assert_equal(values[:, 1], [[2., 3.], [1., np.nan]])
    assert np.isnan(values[:, 0]).all()
    for changed in [("F01", start + STEP, 1., 1.), ("F02", start, 0., None)]:
        with pytest.raises(ValueError, match="Conflicting"):
            data._fill_scada_grid(values, [*rows, changed], turbines, start)
    with pytest.raises(ValueError, match="all registered"):
        data._fill_scada_grid(values, rows[:1], turbines, start)
    for timestamp in [start - STEP, start + timedelta(seconds=1), start + 2 * STEP]:
        with pytest.raises(ValueError, match="outside"):
            data._fill_scada_grid(values, [("F01", timestamp, 2., 3.)], turbines, start)


def test_day_score_contributions_sum_over_complete_days_only():
    from windpower.fleet.evaluation import score_contributions_pp

    observed = np.tile([0., 20., 80.], STEPS_PER_DAY).astype(float)
    baseline = observed.copy()
    candidate = observed.copy()
    day = STEPS_PER_DAY
    baseline[:day:3] += 10.
    candidate[1:day:3] += 2.
    candidate[2 * day:] += 500.
    candidate[-1] = np.nan
    contributions = score_contributions_pp(observed, baseline, candidate, 100.)
    assert contributions["below_20pct"] > 0 > contributions["20_to_below_80pct"]
    assert contributions["at_least_80pct"] == 0.
    assert sum(contributions.values()) == pytest.approx(100 * (.5 - .1) / np.sqrt(3) / 2)
    assert score_contributions_pp(observed[-day:], baseline[-day:], candidate[-day:], 100.) is None

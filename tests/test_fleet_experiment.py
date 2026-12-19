from datetime import date, datetime, time, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from windpower.cli import app
from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet import experiment, experiment_products
from windpower.fleet.data import SITE_TZ
from windpower.fleet.experiment_comparison import compare_experiments, comparison_markdown, hourly_power_errors
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.experiment_training import _day_ahead_panel, _expanding_schedule, _fit_model

BASELINE = Path("configs/experiments/d1_gfs18z_lgbm_baseline.json")
START = date(2025, 1, 1)
VALIDATION_START = date(2025, 1, 8)
VALIDATION_END = date(2025, 1, 11)
TEST_START = date(2025, 1, 12)
TEST_END = date(2025, 1, 14)


@pytest.fixture
def synthetic_experiment(tmp_path, monkeypatch):
    config = json.loads(BASELINE.read_text())
    config["experiment_id"] = "synthetic_day_ahead"
    config["data"]["turbines"] = ["F01", "F02"]
    config["data"]["windows"] = {
        "train_start": START.isoformat(), "train_end_exclusive": "2025-01-07",
        "validation_start": VALIDATION_START.isoformat(), "validation_end_exclusive": VALIDATION_END.isoformat(),
        "test_start": TEST_START.isoformat(), "test_end_exclusive": TEST_END.isoformat(), "gap_days": 1,
    }
    config["model"]["params"].update(n_estimators=6, min_child_samples=10)
    config["evaluation"]["bootstrap"]["replicates"] = 100
    config_path = tmp_path / "synthetic.json"
    calls = []

    def load_scada(cfg, start, end, fields, *, all_partitions):
        calls.append(("scada", end.date()))
        assert start.date() == START and fields == ("grid_active_power_kw",)
        assert cfg["turbines"] == ["F01", "F02"] and all_partitions
        points = np.arange((end - start).days * STEPS_PER_DAY, dtype=float)
        observed = np.column_stack((400 + 150 * np.sin(points / 12), 600 + 50 * np.cos(points / 10)))
        observed[8 * STEPS_PER_DAY + 10, 0] = np.nan
        observed[(TEST_START - START).days * STEPS_PER_DAY:] += 10_000
        return observed[:, :, None], (24.75, 109.25)

    def load_weather(snapshot, grid, start, end, *, cycle, allow_missing, variables):
        calls.append(("gfs", end.date()))
        assert start.date() == START and cycle == 18 and allow_missing
        assert variables == ["wind_speed_100m", "wind_direction_100m"]
        hours = np.arange((end - start).days * 24)
        weather = np.column_stack((5 + hours % 10, hours % 360)).astype(float)
        weather[8 * 24 + 3] = np.nan
        return weather, sha256(weather.tobytes()).hexdigest()

    monkeypatch.setattr(experiment, "read_scada_matrix", load_scada)
    monkeypatch.setattr(experiment, "load_gfs", load_weather)
    return config, config_path, calls


def _invoke_run(config, config_path, directory, *options):
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    result = CliRunner().invoke(app, ["run-exp", str(config_path), "--out-dir", str(directory), *options])
    assert result.exit_code == 0, (result.output, result.exception)
    return pl.read_parquet(directory / "predictions.parquet")


def test_run_exp_test_gate_and_artifact_roundtrip(synthetic_experiment, tmp_path):
    config, config_path, calls = synthetic_experiment
    config["evaluation"].update(compare_15m=True, assume_10m_interval_start=True)
    locked, unlocked = tmp_path / "locked", tmp_path / "unlocked"
    frame = _invoke_run(config, config_path, locked)
    assert calls == [("scada", VALIDATION_END), ("gfs", VALIDATION_END)]
    assert set(p.name for p in locked.iterdir()) == {"manifest.json", "metrics.json", "per_day.csv", "predictions.parquet"}
    manifest = json.loads((locked / "manifest.json").read_text())
    assert not manifest["test_unlocked"] and manifest["scored_splits"] == ["validation"]
    assert manifest["config"] == config and manifest["config_sha256"] == sha256(config_path.read_bytes()).hexdigest()
    assert sha256(manifest["config_text"].encode()).hexdigest() == manifest["config_sha256"]
    assert manifest["read_end_exclusive"] == VALIDATION_END.isoformat()
    assert manifest["rated_power_kw"]["per_turbine"] == {"F01": 5270, "F02": 5270}
    assert manifest["rated_power_kw"]["fleet_sum_kw"] == 10540
    assert manifest["training_capacity_kw"]["fleet_sum_kw"] != 10540
    assert manifest["official_site_accuracy"] is None
    assert len(manifest["data_sha256"]) == len(manifest["weather_sha256"]) == 64
    assert frame.height == 2 * 3 * STEPS_PER_DAY
    assert frame["split"].unique().to_list() == ["validation"]
    assert frame["actual_kw"].null_count() == 1
    assert frame["prediction_kw"].null_count() == 12
    assert frame["valid_at"].min() == datetime.combine(VALIDATION_START, time.min, SITE_TZ)
    assert frame["issued_at"].min() == datetime(2025, 1, 7, 8, 45, tzinfo=SITE_TZ)
    assert frame["actual_kw"].max() < 1000
    assert frame.schema["prediction_kw"] == frame.schema["actual_kw"] == pl.Float64

    daily = pl.read_csv(locked / "per_day.csv")
    assert daily.height == 9 and daily["split"].unique().to_list() == ["validation"]
    assert set(daily["status_15m"]) == {"complete", "incomplete"}
    metrics = json.loads((locked / "metrics.json").read_text())
    assert list(metrics) == ["validation"]
    assert metrics["validation"]["fleet_sum"]["complete_days"] == 2

    open_frame = _invoke_run(config, config_path, unlocked, "--unlock-test")
    assert calls[-2:] == [("scada", TEST_END), ("gfs", TEST_END)]
    manifest = json.loads((unlocked / "manifest.json").read_text())
    assert manifest["test_unlocked"] and manifest["scored_splits"] == ["validation", "test"]
    assert set(json.loads((unlocked / "metrics.json").read_text())) == {"validation", "test"}
    assert set(pl.read_csv(unlocked / "per_day.csv")["split"]) == {"validation", "test"}
    assert open_frame.filter(pl.col("split") == "validation").equals(frame)
    test_rows = open_frame.filter(pl.col("split") == "test")
    assert test_rows.height == 2 * 2 * STEPS_PER_DAY and test_rows["actual_kw"].min() > 10_000
    assert test_rows["valid_at"].min().date() == TEST_START

    runner = CliRunner()
    locked_report = runner.invoke(app, ["compare-exp", str(unlocked), str(unlocked)])
    assert locked_report.exit_code == 0, locked_report.output
    assert "## validation" in locked_report.output and "## test" not in locked_report.output
    unlocked_report = runner.invoke(app, ["compare-exp", str(unlocked), str(unlocked), "--unlock-test"])
    assert unlocked_report.exit_code == 0 and "## test" in unlocked_report.output
    denied = runner.invoke(app, ["compare-exp", str(locked), str(unlocked), "--unlock-test"])
    assert denied.exit_code == 1 and "Both experiment manifests" in denied.output

    existing = runner.invoke(app, ["run-exp", str(config_path), "--out-dir", str(locked), "--unlock-test"])
    assert existing.exit_code == 1 and "Output already exists" in existing.output
    assert pl.read_parquet(locked / "predictions.parquet").equals(frame)


def test_hourly_power_errors_match_validation_runs_and_skip_incomplete_hours(synthetic_experiment, tmp_path):
    config, path, _ = synthetic_experiment
    configs = []
    for name in ("reference", "local"):
        config["experiment_id"] = name
        directory = tmp_path / name
        frame = _invoke_run(config, path, directory)
        configs.append(parse_experiment_config(path.read_bytes()))
        frame.reverse().with_columns((pl.col("actual_kw") + 3).alias("prediction_kw")).write_parquet(
            directory / "predictions.parquet")
    first, second = hourly_power_errors(tmp_path, configs, VALIDATION_START, VALIDATION_END)
    assert first.shape == (3, 24) and np.isnan(first[1, 1])
    np.testing.assert_allclose(first[np.isfinite(first)], 6.)
    np.testing.assert_equal(first, second)
    with pytest.raises(ValueError, match="validation dates"):
        hourly_power_errors(tmp_path, configs, VALIDATION_START, VALIDATION_END + timedelta(days=1))
    frame.with_columns((pl.col("actual_kw") + 1).alias("actual_kw")).write_parquet(directory / "predictions.parquet")
    with pytest.raises(ValueError, match="SCADA actuals"):
        hourly_power_errors(tmp_path, configs, VALIDATION_START, VALIDATION_END)
    with pytest.raises(ValueError, match="matching validation-only"):
        hourly_power_errors(tmp_path, [parse_experiment_config(path.read_bytes() + b" ")],
                            VALIDATION_START, VALIDATION_END)


def test_compare_pairs_native_keys_and_uses_common_complete_days(synthetic_experiment, tmp_path):
    config, config_path, _ = synthetic_experiment
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    frame = _invoke_run(config, config_path, baseline)
    config["experiment_id"] = "candidate"
    _invoke_run(config, config_path, candidate)
    date_col = pl.col("valid_at").dt.date()
    # Use known labels and forecast errors so the expected daily scores are analytic.
    low_to_high = np.array([100., 500., 900.]).repeat(48)
    actual = np.tile(low_to_high, 6)
    manifest = json.loads((baseline / "manifest.json").read_text())
    scale = np.repeat([manifest["training_capacity_kw"]["per_turbine"][name] for name in ("F01", "F02")],
                      3 * STEPS_PER_DAY)
    normalizer = np.maximum(actual, 0.2 * scale)
    base_error = np.tile(np.repeat([.50, .25, .50], STEPS_PER_DAY), 2) * normalizer
    cand_error = np.tile(np.repeat([.25, .50, .50], STEPS_PER_DAY), 2) * normalizer
    labels = frame.with_columns(pl.Series("actual_kw", actual))
    drop = (pl.col("turbine") == "F01") & (date_col == date(2025, 1, 10)) & (pl.col("valid_at").dt.hour() == 0)
    missing = (pl.col("turbine") == "F02") & (date_col == date(2025, 1, 10)) & (pl.col("valid_at").dt.minute() == 10)
    common = labels.select(~(drop | missing)).to_series().to_numpy()
    base_error[~common] += 10_000
    labels.with_columns(pl.Series("prediction_kw", actual + base_error)).write_parquet(baseline / "predictions.parquet")
    (labels.with_columns(pl.Series("prediction_kw", actual + cand_error))
     .with_columns(pl.when(missing).then(None).otherwise("prediction_kw").alias("prediction_kw"))
     .filter(~drop).reverse().write_parquet(candidate / "predictions.parquet"))

    comparison = compare_experiments(baseline, candidate)
    report = comparison["periods"]["validation"]
    for turbine in ("F01", "F02"):
        scores = report["per_turbine"][turbine]
        own = (labels["turbine"] == turbine).to_numpy()
        assert scores["baseline"]["paired_points"] == int((own & common).sum())
        assert scores["baseline_coverage"]["complete_days"] == 3
        assert scores["candidate_coverage"]["complete_days"] == scores["baseline"]["complete_days"] == 2
        assert scores["baseline"]["raw_errors_kw"]["MAE"] == pytest.approx(base_error[own & common].mean())
        assert scores["candidate"]["raw_errors_kw"]["RMSE"] == pytest.approx(np.sqrt((cand_error[own & common]**2).mean()))
        assert sum(row["n"] for row in scores["baseline"]["power_bands_mw"].values()) == int((own & common).sum())
        paired = scores["paired_daily_comparison"]
        assert paired["newly_passing_days"] == paired["newly_failing_days"] == 1
        assert paired["accuracy_difference_95pct"] == pytest.approx([0., 0.])
    fleet = report["fleet_sum"]
    assert fleet["baseline"]["paired_points"] == int(common.reshape(2, -1).all(axis=0).sum())
    assert fleet["baseline"]["complete_days"] == 2
    result = CliRunner().invoke(app, ["compare-exp", str(baseline), str(candidate)])
    assert result.exit_code == 0, result.output
    assert "95% CI pp" in result.output and "单侧完整日覆盖率" in result.output and "Δ RMSE MW" in result.output
    bands = fleet["baseline"]["power_bands_mw"]
    bands["below_20pct"]["n"] = 29
    bands["20_to_below_80pct"]["n"] = 30
    bands["at_least_80pct"]["n"] = 0
    output = comparison_markdown(comparison).splitlines()
    for label, count in (("<20%", 29), ("20%–<80%", 30), ("≥80%", 0)):
        line = next(line for line in output if line.startswith(f"| 2 台求和 | {label} | {count} |"))
        assert ("样本过少，仅作描述性参考" in line) == (count < 30)

    bad = pl.read_parquet(candidate / "predictions.parquet")
    pl.concat([bad, bad.head(1)]).write_parquet(candidate / "predictions.parquet")
    with pytest.raises(ValueError, match="Duplicate forecast keys"):
        compare_experiments(baseline, candidate)
    bad.with_columns(pl.col("actual_kw") + 1.).write_parquet(candidate / "predictions.parquet")
    with pytest.raises(ValueError, match="SCADA actuals disagree"):
        compare_experiments(baseline, candidate)


def test_pooled_inner_fold_and_feature_nan(synthetic_experiment, tmp_path):
    config, config_path, _ = synthetic_experiment
    config["features"]["missing_policy"] = "allow_feature_nan"
    config["model"].update(scope="pooled", weight_mode="uniform",
                           early_stopping={"rounds": 2, "inner_validation_days": 1},
                           prediction_bounds_kw={"min": 0, "max": 300})
    directory = tmp_path / "pooled"
    frame = _invoke_run(config, config_path, directory)
    assert frame["prediction_kw"].null_count() == 12
    assert frame["prediction_kw"].max() == 300
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["fits"] == [{"training_points": {"pooled": 2 * 4 * STEPS_PER_DAY},
                                 "train_end_exclusive": "2025-01-05"}]


def test_w1_missing_scada_and_capacity_clipping_preserve_weather_availability():
    config = json.loads(BASELINE.read_text())
    config["features"]["missing_policy"] = "allow_feature_nan"
    power = np.full(4 * STEPS_PER_DAY, 30.)
    power[0] = np.nan
    weather = np.full((4 * 24, 2), 8.)
    weather[2 * 24 + 1] = np.nan
    panel = _day_ahead_panel(power, weather, config)
    args = np.array([2 * STEPS_PER_DAY])
    assert panel.eligible[args].all() and np.isnan(panel.at(args, None)[0, 3])
    assert not panel.eligible[2 * STEPS_PER_DAY + 6:2 * STEPS_PER_DAY + 12].any()

    settings = config["model"] | {"clip_to_training_capacity": True}
    train = np.arange(10.)[:, None], np.full(10, -20.)
    model = _fit_model(settings, 40., train, None)
    np.testing.assert_array_equal(model.predict(train[0]), 0.)


def test_config_rejects_future_history_and_reserved_schedule(synthetic_experiment, tmp_path):
    config, config_path, calls = synthetic_experiment
    config["features"]["groups"]["history_window"] = {"days": 2, "last_at": "08:50"}
    with pytest.raises(ValueError, match="by D-1 08:45"):
        parse_experiment_config(json.dumps(config).encode())
    config["features"]["groups"]["history_window"]["last_at"] = "08:30"
    config.update(retrain_mode="rolling", retrain_schedule={"step_days": 7, "lookback_days": 30})
    config_path.write_text(json.dumps(config))
    result = CliRunner().invoke(app, ["run-exp", str(config_path), "--out-dir", str(tmp_path / "reserved")])
    assert result.exit_code == 1 and "scheduler supports static and expanding" in result.output
    assert not calls


def test_expanding_refit_gaps_and_test_labels(synthetic_experiment):
    config, _, _ = synthetic_experiment
    config.update(retrain_mode="expanding", retrain_schedule={"step_days": 2})
    parsed = parse_experiment_config(json.dumps(config).encode())
    step = STEPS_PER_DAY
    windows = _expanding_schedule(parsed, VALIDATION_END)
    assert [(w.training, w.prediction) for w in windows] == [
        (slice(0, 6 * step), slice(7 * step, 9 * step)),
        (slice(0, 8 * step), slice(9 * step, 10 * step)),
    ]
    future = _expanding_schedule(parsed, date(2025, 2, 1))
    assert all(w.training.stop <= w.prediction.start - step for w in future)
    assert max(w.training.stop for w in future) == 11 * step


def test_training_cleaning_counts_only_high_wind_near_zero_training_labels(monkeypatch):
    from windpower.fleet.models import LightGBMFleetModel

    seen = {}

    def fit(model, x, y, *, validation, training_multiplier):
        seen.update(y=y, validation=validation, multiplier=training_multiplier)
        return model

    monkeypatch.setattr(LightGBMFleetModel, "fit", fit)
    settings = json.loads(BASELINE.read_text())["model"]
    settings["training_cleaning"] = {"minimum_wind_ms": 8, "maximum_power_fraction": .02, "weight_factor": .25}
    wind = np.array([[8.], [7.99], [10.], [10.]])
    power = np.array([20., -5., -80., 20.01])
    inner = (wind, -power)
    model = _fit_model(settings, 1000., (wind, power), inner)
    assert seen["y"] is power and seen["validation"] is inner
    np.testing.assert_array_equal(seen["multiplier"], [.25, 1., .25, 1.])
    assert model.downweighted_points_ == 2


def test_weight_search_uses_initial_inner_fold_and_refits_all_past_labels(synthetic_experiment, tmp_path):
    config, path, _ = synthetic_experiment
    config["model"]["early_stopping"] = {"rounds": 2, "inner_validation_days": 1}
    config["model"]["weight_search"] = {"exponents": [0., 2.], "floors": [.2, .25],
                                        "objectives": ["regression", "huber"], "regularization": [10.]}
    config.update(retrain_mode="expanding", retrain_schedule={"step_days": 2})
    output = tmp_path / "weight_search"
    _invoke_run(config, path, output)
    first, second = json.loads((output / "manifest.json").read_text())["fits"]
    assert first["train_end_exclusive"] == "2025-01-07"
    assert first["training_points"]["F01"] == 4 * STEPS_PER_DAY
    assert second["training_points"]["F01"] == 6 * STEPS_PER_DAY
    assert first["weight_search_profiles"] == second["weight_search_profiles"]
    assert first["weight_search_profiles"]["F01"]["n_estimators"] >= 1


def test_normalized_pool_uses_training_max_and_restores_each_turbine_units(synthetic_experiment, monkeypatch, tmp_path):
    from windpower.fleet import experiment_training

    config, path, _ = synthetic_experiment
    config["model"]["scope"] = "pooled_normalized"
    seen = {}

    class Constant:
        def predict(self, x):
            np.testing.assert_array_equal(x[:, -2:].sum(axis=1), 1.)
            return np.full(len(x), .5)

    def fit(settings, capacity, train, inner, *, multiplier=None):
        seen.update(capacity=capacity, labels=train[1], x=train[0])
        return Constant()

    monkeypatch.setattr(experiment_training, "_fit_model", fit)
    output = tmp_path / "pooled_normalized"
    frame = _invoke_run(config, path, output)
    manifest = json.loads((output / "manifest.json").read_text())
    scales = manifest["fits"][0]["pooled_target_scale_kw"]
    assert scales["F01"] <= 550 and scales["F02"] <= 650
    assert seen["capacity"] == 1 and seen["labels"].max() <= 1
    for turbine, capacity in scales.items():
        values = frame.filter(pl.col("turbine") == turbine)["prediction_kw"].drop_nulls()
        np.testing.assert_array_equal(values, .5 * capacity)


def test_direct_fleet_forecast_is_scored_without_overwriting_turbine_panel(synthetic_experiment, tmp_path):
    config, path, _ = synthetic_experiment
    config["model"]["params"]["min_child_samples"] = 40
    base_dir, direct_dir = tmp_path / "sum", tmp_path / "direct"
    initial = _invoke_run(config, path, base_dir)
    config["model"]["fleet_head"] = "direct"
    forecast = _invoke_run(config, path, direct_dir)
    assert initial.equals(forecast)
    direct = pl.read_parquet(direct_dir / "fleet_predictions.parquet")
    assert direct["turbine"].unique().to_list() == ["__fleet__"]
    scored = json.loads((direct_dir / "metrics.json").read_text())["validation"]["fleet_sum"]
    comparison = compare_experiments(base_dir, direct_dir)
    assert comparison["fleet_prediction_sources"] == ["turbine_sum", "direct"]
    fleet = comparison["periods"]["validation"]["fleet_sum"]
    assert fleet["candidate"]["mean_daily_accuracy"] == scored["mean_daily_accuracy"]
    assert fleet["candidate"]["mean_daily_accuracy"] != fleet["baseline"]["mean_daily_accuracy"]


def test_fleet_residual_folds_exclude_outer_validation_and_keep_temporal_gap(synthetic_experiment, tmp_path):
    config, path, _ = synthetic_experiment
    config["model"].update(fleet_head="reconcile", reconcile={"block_days": 1, "folds": 2, "ridge_alpha": 10.})
    output = tmp_path / "reconcile"
    _invoke_run(config, path, output)
    manifest = json.loads((output / "manifest.json").read_text())
    fitted = manifest["fits"][0]["fleet_calibration"]
    assert fitted["oof_dates"] == [
        ["2025-01-04", "2025-01-05", "2025-01-06"],
        ["2025-01-05", "2025-01-06", "2025-01-07"],
    ]
    assert fitted["training_points"] == 2 * STEPS_PER_DAY


@pytest.mark.parametrize("kind,params", [
    ("catboost", {"iterations": 4, "depth": 3, "verbose": False}),
    ("hist_gradient_boosting", {"max_iter": 4, "min_samples_leaf": 4}),
])
def test_heterogeneous_trees_retain_missing_scada_rows_and_bounds(kind, params):
    if kind == "catboost":
        pytest.importorskip("catboost")
    settings = json.loads(BASELINE.read_text())["model"]
    settings.update(type=kind, params=params, clip_to_training_capacity=True,
                    training_cleaning={"minimum_wind_ms": 8, "maximum_power_fraction": .02, "weight_factor": .25})
    features = np.column_stack((np.arange(180) % 12, np.where(np.arange(180) % 3, 400., np.nan)))
    power = np.where(np.arange(180) % 2, 100., 0.)
    model = _fit_model(settings, 100., (features, power), None)
    prediction = model.predict(features)
    assert np.isfinite(prediction).all()
    assert prediction.min() >= 0. and prediction.max() <= 100.
    assert model.downweighted_points_ == 30


@pytest.mark.parametrize("kind,params", [
    ("day_ridge", {"alpha": 100.}),
    ("day_torch", {"hidden_size": 4, "epochs": 1, "batch_size": 4, "learning_rate": .01, "random_state": 21}),
])
def test_day_sequence_skips_incomplete_weather_day_and_never_reads_target_labels(
    kind, params, synthetic_experiment, monkeypatch, tmp_path,
):
    if kind == "day_torch":
        if os.environ.get("WINDPOWER_TORCH_PYTHON"):
            params = params | {"device": "cuda"}
        else:
            pytest.importorskip("torch")
    config, path, _ = synthetic_experiment
    config["model"].update(type=kind, params=params)
    config["features"]["missing_policy"] = "allow_feature_nan"
    original_loader = experiment.read_scada_matrix
    first = _invoke_run(config, path, tmp_path / "before")
    if kind == "day_torch":
        manifest = json.loads((tmp_path / "before" / "manifest.json").read_text())
        assert manifest["environment"]["sequence"]["device"] == params.get("device", "cpu")

    def changed(*args, **kwargs):
        power, grid = original_loader(*args, **kwargs)
        power[7 * STEPS_PER_DAY:] += 1e6
        return power, grid

    monkeypatch.setattr(experiment, "read_scada_matrix", changed)
    second = _invoke_run(config, path, tmp_path / "after")
    assert first["prediction_kw"].null_count() == 2 * STEPS_PER_DAY
    # The first validation day has identical training and 48-hour history inputs.
    np.testing.assert_array_equal(first["prediction_kw"][:STEPS_PER_DAY], second["prediction_kw"][:STEPS_PER_DAY])


def test_nonnegative_ensemble_ignores_incomplete_days_and_keeps_incumbent_fallback():
    from windpower.fleet.models import blend_with_incumbent, fit_fleet_blend

    y = np.full(2 * STEPS_PER_DAY, 100.)
    candidates = np.column_stack((y - 10, y + 30, y + 1e6))
    candidates[-1, 2] = np.nan
    weights, complete = fit_fleet_blend(y, candidates, 120.)
    assert complete == 1 and (weights >= 0).all() and weights.sum() == pytest.approx(1)
    np.testing.assert_allclose(candidates[0] @ weights, 100., atol=.001)
    combined = blend_with_incumbent([np.array([90., 80., np.nan]), np.array([110., np.nan, 200.])], [.5, .5])
    np.testing.assert_array_equal(combined, [100., 80., np.nan])


def test_ensemble_folds_fit_inside_initial_training_window(synthetic_experiment, tmp_path):
    config, path, _ = synthetic_experiment
    alternate = config["model"] | {"type": "day_ridge", "params": {"alpha": 100.}}
    config["model"]["ensemble"] = {"block_days": 1, "folds": 2, "members": [alternate]}
    path_output = tmp_path / "ensemble"
    _invoke_run(config, path, path_output)
    fitted = json.loads((path_output / "manifest.json").read_text())["fits"][0]["ensemble_calibration"]
    assert len(fitted["member_oof_fits"]) == 2 and fitted["common_oof_complete_days"] == 2
    assert fitted["oof_end_exclusive"] == "2025-01-07"


def test_policy_replay_preserves_predictions_and_uses_common_96_point_days(synthetic_experiment, monkeypatch, tmp_path):
    config, path, _ = synthetic_experiment
    source, output = tmp_path / "synthetic_day_ahead", tmp_path / "policy"
    before = _invoke_run(config, path, source)
    config["experiment_id"] = "policy"
    config["evaluation"].update(compare_15m=True, assume_10m_interval_start=True, replay_from=source.name)

    def fail(*args, **kwargs):
        raise AssertionError("A scoring-only replay must not fit a model")

    monkeypatch.setattr(experiment, "fit_day_ahead", fail)
    after = _invoke_run(config, path, output)
    assert before.equals(after)
    policy = compare_experiments(source, output)["periods"]["validation"]["policy_15m"]
    assert 0 < policy["shared_complete_days"] < 3
    assert policy["days_10m"]["mean_accuracy_difference"] == policy["days_15m"]["mean_accuracy_difference"] == 0.


def test_ultra_short_rolling_predictions_use_only_prior_scada(synthetic_experiment, tmp_path):
    config, path, _ = synthetic_experiment
    config.update(task="ultra_short", product={"lags": [1, 2, 6], "training_issue_stride": 6})
    config["data"].pop("gfs")
    config["model"].update(type="persistence", params={}, weight_mode="uniform")
    source = tmp_path / "rolling_persistence"
    frame = _invoke_run(config, path, source)
    assert set(frame["lead"].unique()) == set(range(10, 241, 10))
    row = frame.filter((pl.col("lead") == 240) & (pl.col("turbine") == "F01")).row(0, named=True)
    assert (row["valid_at"] - row["issued_at"]) == timedelta(minutes=240)
    last_visible = (VALIDATION_START - START).days * STEPS_PER_DAY - 25
    assert row["prediction_kw"] == pytest.approx(400 + 150 * np.sin(last_visible / 12))
    roundtrip = compare_experiments(source, source)["periods"]["validation"]
    assert list(roundtrip["by_lead"]) == list(range(10, 241, 10))
    assert roundtrip["fleet_sum"]["paired_daily_comparison"]["mean_accuracy_difference"] == 0


def test_ultra_oof_calibrates_on_horizon_safe_training_folds(synthetic_experiment, monkeypatch):
    config, _, _ = synthetic_experiment
    model = config["model"]
    member = model | {"type": "day_torch"}
    model["ensemble"] = {"block_days": 1, "folds": 2, "members": [member]}
    config["data"].pop("gfs")
    config.update(task="ultra_short", product={"lags": [1, 2], "training_issue_stride": 6,
                                               "persistence_through_minutes": 30})
    config = parse_experiment_config(json.dumps(config).encode())
    power = (1. + np.arange(10 * STEPS_PER_DAY))[:, None].repeat(2, axis=1)
    original = power.copy()
    power[7 * STEPS_PER_DAY:] *= 100
    rows = []

    def members(model, inputs, targets, future, horizons, capacity):
        rows.append((targets.max(), capacity))
        exact = future[:, :1] + horizons + 1
        return (exact, exact - 1000), {}

    monkeypatch.setattr(experiment_products, "_rolling_members", members)
    schedule = experiment_products.training_oof_schedule(config, 1, 2)
    assert all(fold.training.stop + STEPS_PER_DAY == fold.prediction.start for fold in schedule)
    weights, fit = experiment_products._calibrate_ultra_weights(config, power, model["ensemble"])
    assert fit["common_oof_complete_days"] == 2
    np.testing.assert_allclose(weights, [1., 0.], atol=1e-10)
    assert len(rows) == 4
    for fold, (last_label, capacity) in zip(schedule, rows[::2], strict=True):
        assert last_label <= fold.training.stop and capacity == fold.training.stop
    weights_original, _ = experiment_products._calibrate_ultra_weights(config, original, model["ensemble"])
    np.testing.assert_array_equal(weights, weights_original)


def test_medium_term_tracks_issuance_and_training_gap_by_lead(synthetic_experiment, monkeypatch, tmp_path):
    config, path, _ = synthetic_experiment
    config["task"] = "medium_term"
    config["features"]["missing_policy"] = "allow_feature_nan"
    config["data"]["gfs"]["source"] = "postgres_gfs_7d"
    windows = config["data"]["windows"]
    windows.update(train_end_exclusive="2025-01-14", validation_start="2025-01-15",
                   validation_end_exclusive="2025-01-17", test_start="2025-01-17", test_end_exclusive="2025-01-19")

    def weather(snapshot, grid, start, end, *, cycle, lead_day, variables, allow_missing):
        assert end.date() == date(2025, 1, 17)
        hours = np.arange((end - start).days * 24)
        return np.column_stack((8 + hours % 5, np.full(len(hours), 180.))), f"weather-{lead_day}"

    monkeypatch.setattr(experiment, "load_medium_gfs", weather)
    output = tmp_path / "medium"
    frame = _invoke_run(config, path, output)
    assert set(frame["lead"].unique()) == set(range(1, 8))
    row = frame.filter(pl.col("lead") == 4).row(0, named=True)
    assert row["issued_at"] == datetime(2025, 1, 11, 8, 45, tzinfo=SITE_TZ)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["fits"]["4"][0]["train_end_exclusive"] == "2025-01-11"
    assert manifest["capacity_train_end_exclusive"] == "2025-01-08"
    metrics = json.loads((output / "metrics.json").read_text())["validation"]
    assert metrics["fleet_sum"]["threshold"] == .40
    assert metrics["by_lead"]["3"]["fleet_sum"]["threshold_scope"] == "research_only"
    comparison = compare_experiments(output, output)
    period = comparison["periods"]["validation"]
    assert period["by_lead"][4]["fleet_sum"]["paired_daily_comparison"]["mean_accuracy_difference"] == 0
    assert period["fleet_sum"]["baseline"]["threshold"] == .40
    assert period["by_lead"][5]["fleet_sum"]["candidate"]["threshold"] == .60
    assert "40%" in comparison_markdown(comparison)


def test_medium_proxy_applies_forty_percent_only_to_day_four():
    from windpower.fleet.experiment_evaluation import native_metrics

    actual = np.full(STEPS_PER_DAY, 100.)
    predictions = {"same": np.full(STEPS_PER_DAY, 50.)}
    for task, lead, expected in (("medium_term", 4, 1), ("medium_term", 3, 0),
                                 ("day_ahead", 0, 0), ("ultra_short", 0, 0)):
        report, scores = native_metrics(actual, predictions, START, 100., task=task, lead=lead)
        assert report["product"] == task
        assert scores["same"]["mean_daily_accuracy"] == .50
        assert scores["same"]["passing_days"] == expected
    with pytest.raises(ValueError, match="lead day"):
        native_metrics(actual, predictions, START, 100., task="medium_term")


@pytest.mark.parametrize("spatial_active", [False, True])
def test_medium_expanding_dual_transformer_uses_lead_weights_and_registered_early_stop(
    synthetic_experiment, monkeypatch, tmp_path, spatial_active,
):
    from windpower.fleet.experiment_training import DayTransformerModel

    config, path, calls = synthetic_experiment
    config.update(task="medium_term", retrain_mode="expanding", retrain_schedule={"step_days": 2})
    config["features"]["missing_policy"] = "allow_feature_nan"
    config["data"]["gfs"].update(source="postgres_gfs_7d", dual_cycle=True)
    if spatial_active:
        config["data"]["gfs"]["spatial_context_leads"] = [4]
    config["data"]["windows"].update(
        train_end_exclusive="2025-01-23", validation_start="2025-01-24",
        validation_end_exclusive="2025-01-28", test_start="2025-01-28", test_end_exclusive="2025-02-01",
    )
    settings = json.loads(Path("configs/experiments/w4_04_gx_transformer.json").read_text())["model"]
    weights = {str(lead): [1 - lead / 10, lead / 10] for lead in range(1, 8)}
    config["model"]["ensemble"] = {
        "members": [settings], "frozen_weights_by_lead": weights, "weight_source": "synthetic_oof"
    }

    def weather(snapshot, grid, start, end, *, cycle, lead_day, variables, allow_missing):
        return np.tile([8., 180.], ((end - start).days * 24, 1)), str(lead_day)

    def context(snapshot, grid, start, end, *, cycle, dual_cycle, lead_day):
        calls.append(("context", lead_day))
        assert dual_cycle and end == date(2025, 1, 28)
        return np.full(((end - start).days, 36, 10), 3.), str(lead_day)

    def spatial(snapshot, grid, start, end, lead_day):
        calls.append(("spatial", lead_day))
        assert lead_day == 4 and end == date(2025, 1, 28)
        return np.full(((end - start).days, 36, 6), 2.), str(lead_day)

    def fit(self, weather, padding, history, power, refit, prediction, *, selection, inner, early_stop=None, memory=None):
        current_lead = next(lead for name, lead in reversed(calls) if name == "context")
        assert weather.shape[-1] == (34 if spatial_active and current_lead == 4 else 28) and not padding.any()
        return np.full((len(prediction), 2, STEPS_PER_DAY), 90.), {"seeds": [1]}

    monkeypatch.setattr(experiment, "load_medium_gfs", weather)
    monkeypatch.setattr(experiment, "load_gfs_day_context", context)
    monkeypatch.setattr(experiment, "load_spatial_context", spatial)
    monkeypatch.setattr(DayTransformerModel, "fit_predict", fit)
    output = tmp_path / "medium_dual"
    _invoke_run(config, path, output)
    manifest = json.loads((output / "manifest.json").read_text())
    assert [value for label, value in calls if label == "context"] == list(range(1, 8))
    assert [value for label, value in calls if label == "spatial"] == ([4] if spatial_active else [])
    for lead in range(1, 8):
        fit = manifest["fits"][str(lead)][0]["ensemble_calibration"]
        assert fit["weights"] == weights[str(lead)]
        for member_fit in fit["member_final_fits"]["1"]:
            earliest_issue = date.fromisoformat(member_fit["forecast_start"]) - timedelta(days=lead)
            assert date.fromisoformat(member_fit["train_end_exclusive"]) <= earliest_issue
            assert member_fit["inner_end_exclusive"] <= "2025-01-23"

def test_ultra_expanding_refits_keep_all_labels_before_first_issue(synthetic_experiment, monkeypatch):
    config, _, _ = synthetic_experiment
    config.update(task="ultra_short", retrain_mode="expanding", retrain_schedule={"step_days": 2},
                  product={"lags": [1, 2], "training_issue_stride": 6, "persistence_through_minutes": 30})
    config["data"].pop("gfs")
    parsed = parse_experiment_config(json.dumps(config).encode())
    windows = _expanding_schedule(parsed, VALIDATION_END)
    power = (1. + np.arange(10 * STEPS_PER_DAY))[:, None].repeat(2, axis=1)
    train_limits = []

    def members(model, inputs, targets, future, horizons, capacity):
        train_limits.append((int(targets.max()) - 1, int(future[0, 0])))
        return (future[:, :1] + horizons + 1,), {}

    monkeypatch.setattr(experiment_products, "_rolling_members", members)
    forecasts = experiment_products.fit_ultra_short(parsed, power, windows)
    assert len(windows) == 2 and windows[1].training.stop > windows[0].training.stop
    for window, (last_label_index, first_issue) in zip(windows, train_limits[::2], strict=True):
        assert last_label_index < window.training.stop <= first_issue
        assert first_issue == window.prediction.start - 24
    first_score = windows[0].prediction.start
    assert np.isnan(forecasts[10].turbines_kw[:first_score]).all()
    np.testing.assert_array_equal(forecasts[10].turbines_kw[first_score:], power[first_score - 2:-2])


def test_point_quantile_ensemble_calibration_is_registered_training_only():
    from windpower.fleet.experiment_training import training_oof_schedule

    path = Path("configs/experiments/v3_d1_03b_point_quantile_ensemble.json")
    config = parse_experiment_config(path.read_bytes())
    ensemble = config.document["model"]["ensemble"]
    point, quantiles = (member["params"] for member in ensemble["members"])
    assert "quantiles" not in point and len(quantiles["quantiles"]) == 19
    folds = training_oof_schedule(config, ensemble["block_days"], ensemble["folds"])
    assert len(folds) == 2
    registered_stop = (config.windows.train_end_exclusive - config.windows.train_start).days * STEPS_PER_DAY
    assert folds[-1].prediction.stop == registered_stop
    for fold in folds:
        assert fold.training.stop + STEPS_PER_DAY <= fold.prediction.start
        assert fold.prediction.stop - fold.prediction.start == 42 * STEPS_PER_DAY


def test_fit_fleet_blend_min_member_weight_clamps_and_validates():
    from windpower.fleet.models import fit_fleet_blend

    y = np.full(2 * STEPS_PER_DAY, 100.)
    candidates = np.column_stack((y - 10, y - 50))
    free, complete = fit_fleet_blend(y, candidates, 120.)
    assert complete == 2
    np.testing.assert_allclose(free, [1., 0.], atol=1e-4)
    default = fit_fleet_blend(y, candidates, 120., min_member_weight=0.0)
    np.testing.assert_array_equal(default[0], free)
    clamped, _ = fit_fleet_blend(y, candidates, 120., min_member_weight=0.25)
    np.testing.assert_allclose(clamped, [0.75, 0.25], atol=1e-4)
    assert sum(clamped) == pytest.approx(1.0)
    for bad in (-0.01, 0.51, float("nan"), True):
        with pytest.raises(ValueError, match="min_member_weight"):
            fit_fleet_blend(y, candidates, 120., min_member_weight=bad)


def test_ensemble_min_member_weight_is_audited(synthetic_experiment, tmp_path):
    config, path, _ = synthetic_experiment
    alternate = config["model"] | {"type": "day_ridge", "params": {"alpha": 100.}}
    config["model"]["ensemble"] = {"block_days": 1, "folds": 2, "members": [alternate],
                                   "min_member_weight": 0.25}
    output = tmp_path / "guarded_ensemble"
    _invoke_run(config, path, output)
    calibration = json.loads((output / "manifest.json").read_text())["fits"][0]["ensemble_calibration"]
    assert calibration["min_member_weight"] == 0.25
    assert sum(calibration["weights"]) == pytest.approx(1.0)
    assert all(0.25 - 1e-9 <= weight <= 0.75 + 1e-9 for weight in calibration["weights"])


def test_online_ensemble_is_audited_in_manifest_and_metrics(synthetic_experiment, tmp_path):
    config, path, _ = synthetic_experiment
    alternate = config["model"] | {"type": "day_ridge", "params": {"alpha": 100.}}
    config["model"]["ensemble"] = {
        "members": [alternate],
        "online_aggregation": {"mode": "online_boa"},
    }
    output = tmp_path / "online_ensemble"
    _invoke_run(config, path, output)
    manifest = json.loads((output / "manifest.json").read_text())
    calibration = manifest["fits"][0]["ensemble_calibration"]
    assert calibration["weight_source"] == "online_boa"
    audit = calibration["online_aggregation"]
    assert audit["mode"] == "online_boa" and audit["target_days"] == 3
    assert audit["first_weights"] == [0.5, 0.5]
    assert audit["updates_applied"] == 1
    assert sum(audit["last_weights"]) == pytest.approx(1.0)
    assert all(weight >= 0.2 - 1e-12 for weight in audit["last_weights"])
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["validation"]["online_ensemble_weights"]["mode"] == "online_boa"
    assert manifest["scored_splits"] == ["validation"] and manifest["test_unlocked"] is False

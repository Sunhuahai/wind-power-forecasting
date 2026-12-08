"""Run a self-contained fleet experiment and publish its evaluation artifacts."""
from __future__ import annotations

import hashlib
import json
import os
import platform
from datetime import UTC, datetime, time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet.data import SITE_TZ, load_gfs, read_scada_matrix, training_capacity_kw
from windpower.fleet.evaluation import GX_RULE
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.experiment_evaluation import (
    ARTIFACT_VERSION, FLEET_KEY, SCORE_SCOPE, prediction_grid, score_experiment_split,
)
from windpower.fleet.experiment_training import DayAheadForecast, RETRAIN_SCHEDULES, fit_day_ahead
from windpower.fleet.runners import source_commit

def _load_day_ahead(data: dict, start, stop, *, use_online=False):
    scada = data["scada"]
    cfg = {"archive_sha256": scada["archive_sha256"], "partition": scada["partition"], "turbines": data["turbines"]}
    fields = ("grid_active_power_kw", "generating_h") if use_online else ("grid_active_power_kw",)
    observations, grid = read_scada_matrix(cfg, start, stop, fields,
                                           all_partitions=scada["partition"] is None)
    gfs = data["gfs"]
    weather, weather_hash = load_gfs(gfs["snapshot"], grid, start, stop, cycle=gfs["cycle_utc"],
                                    allow_missing=gfs["allow_missing"], variables=gfs["variables"])
    online = observations[:, :, 1] if use_online else None
    if online is not None:
        online = np.where(np.isfinite(online) & (online >= 0), (online > 0).astype(float), np.nan)
    return observations[:, :, 0], weather, weather_hash, online


TASKS = {"day_ahead": (_load_day_ahead, fit_day_ahead, score_experiment_split)}


def _available_output(path: Path) -> None:
    if path.is_symlink() or (path.exists() and (not path.is_dir() or any(path.iterdir()))):
        raise ValueError(f"Output already exists: {path}. Choose an empty --out-dir for this run.")


def _write_json(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _replay_forecast(cfg, source, power, data_hash, weather_hash):
    from windpower.fleet.experiment_comparison import _align, _fleet_forecast, _load_manifest

    manifest, registered = _load_manifest(source)
    if manifest.get("test_unlocked") or manifest["scored_splits"] != ["validation"]:
        raise ValueError("Evaluation replay requires a validation-only source")
    if any(cfg.document.get(key) != registered.document.get(key)
           for key in ("data", "task", "model", "features", "retrain_mode", "retrain_schedule")):
        raise ValueError("Evaluation replay must preserve its source modeling configuration")
    if (data_hash, weather_hash) != (manifest["data_sha256"], manifest["weather_sha256"]):
        raise ValueError("Local SCADA or GFS differs from the source run")
    first, stop = cfg.windows.splits(False)["validation"]
    turbines = cfg.document["data"]["turbines"]
    grid = prediction_grid(turbines, first, stop)
    actual, estimate = _align(source, "validation", grid, first, stop, len(turbines))
    period = slice((first - cfg.windows.train_start).days * STEPS_PER_DAY,
                   (stop - cfg.windows.train_start).days * STEPS_PER_DAY)
    if not np.array_equal(actual, power[period], equal_nan=True):
        raise ValueError("Frozen predictions are paired with different SCADA observations")
    values = np.full_like(power, np.nan)
    values[period] = estimate
    fleet = None
    if manifest.get("fleet_prediction_source"):
        fleet = np.full(len(power), np.nan)
        fleet[period] = _fleet_forecast(source, manifest, actual, estimate, "validation", first, stop)
    return DayAheadForecast(values, fleet, manifest["fits"]), manifest


def run_experiment(config_path: Path, out_dir: Path | None = None, *, unlock_test: bool = False) -> Path:
    started_at = datetime.now(UTC)
    timer = perf_counter()
    cfg = parse_experiment_config(config_path.read_bytes())
    config = cfg.document
    task = config["task"]
    if task not in TASKS:
        raise ValueError(f"Task {task} is reserved by the schema; its data, fit and score handlers are pending")
    mode = config["retrain_mode"]
    if mode not in RETRAIN_SCHEDULES:
        raise ValueError(f"Retrain mode {mode} is reserved by the schema; the scheduler supports static and expanding")
    out_dir = out_dir if out_dir is not None else Path("runs") / config["experiment_id"]
    _available_output(out_dir)
    commit = source_commit()
    replay_from = config["evaluation"].get("replay_from")
    if replay_from and (unlock_test or replay_from == config["experiment_id"]):
        raise ValueError("Evaluation replay requires a different validation-only experiment")

    splits = cfg.windows.splits(unlock_test)
    read_end = list(splits.values())[-1][1]
    start = cfg.windows.train_start
    schedule = RETRAIN_SCHEDULES[mode](cfg, read_end)
    load, fit, score = TASKS[task]
    data = config["data"]
    use_online = config["features"]["groups"].get("scada_lowdim_state", False)
    power, weather, weather_hash, online = load(
        data, datetime.combine(start, time.min), datetime.combine(read_end, time.min), use_online=use_online,
    )
    power = np.asarray(power, dtype=float)
    turbines = data["turbines"]
    expected_days = (read_end - start).days
    if power.shape != (expected_days * STEPS_PER_DAY, len(turbines)) or weather.shape != (
        expected_days * 24, len(data["gfs"]["variables"]),
    ):
        raise ValueError("SCADA or GFS shape differs from the registered calendar and variables")

    data_hash = hashlib.sha256(np.asarray(power, dtype="<f8", order="C").tobytes()).hexdigest()
    replay_manifest = None
    if replay_from:
        forecast, replay_manifest = _replay_forecast(cfg, out_dir.parent / replay_from, power, data_hash, weather_hash)
    else:
        forecast = fit(cfg, power, weather, schedule, online=online)
    training = power[:(cfg.windows.train_end_exclusive - start).days * STEPS_PER_DAY]
    capacities = {
        "per_turbine": {name: training_capacity_kw(values) for name, values in zip(turbines, training.T, strict=True)},
        "fleet_sum_kw": training_capacity_kw(training.sum(axis=1)),
    }
    metrics, days, prediction_frames, fleet_frames = {}, [], [], []
    for split, (first, stop) in splits.items():
        period = slice((first - start).days * STEPS_PER_DAY, (stop - start).days * STEPS_PER_DAY)
        actual, predicted = power[period], forecast.turbines_kw[period]
        fleet_estimate = forecast.fleet_kw[period] if forecast.fleet_kw is not None else None
        metrics[split], daily = score(actual, predicted, turbines, first, split, capacities,
                                      config["evaluation"], data["gfs"]["cycle_utc"], fleet_forecast=fleet_estimate)
        days.extend(daily)
        prediction_frames.append(prediction_grid(turbines, first, stop).with_columns(
            pl.lit(split).alias("split"),
            pl.Series("actual_kw", actual.T.ravel(), nan_to_null=True),
            pl.Series("prediction_kw", predicted.T.ravel(), nan_to_null=True),
        ))
        if fleet_estimate is not None:
            metrics[split]["fleet_sum"]["prediction_source"] = (
                "ensemble" if config["model"].get("ensemble") else config["model"]["fleet_head"]
            )
            fleet_frames.append(prediction_grid([FLEET_KEY], first, stop).with_columns(
                pl.lit(split).alias("split"),
                pl.Series("actual_kw", actual.sum(axis=1), nan_to_null=True),
                pl.Series("prediction_kw", fleet_estimate, nan_to_null=True),
            ))
    manifest = {
        "artifact_version": ARTIFACT_VERSION, "experiment_id": config["experiment_id"], "task": task,
        "git_commit": commit, "config": config, "config_text": cfg.text, "config_sha256": cfg.sha256,
        "data_sha256": data_hash,
        "weather_sha256": weather_hash, "archive_sha256": data["scada"]["archive_sha256"],
        "read_end_exclusive": read_end.isoformat(), "scored_splits": list(splits), "test_unlocked": unlock_test,
        "rule_version": GX_RULE, "score_scope": SCORE_SCOPE, "official_site_accuracy": None,
        "timezone": SITE_TZ.key, "training_capacity_kw": capacities, "fits": forecast.fits,
        "started_at_utc": started_at.isoformat(),
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            **{name: version(name) for name in ("numpy", "polars", "lightgbm", "scikit-learn", "psycopg")},
            "thread_env": {name: os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
        },
    }
    if online is not None:
        manifest["online_state_sha256"] = hashlib.sha256(np.asarray(online, dtype="<f8", order="C").tobytes()).hexdigest()
    if fleet_frames:
        manifest["fleet_prediction_source"] = "ensemble" if config["model"].get("ensemble") else config["model"]["fleet_head"]
    if config["model"]["type"] == "catboost":
        manifest["environment"]["catboost"] = version("catboost")
    if config["model"]["type"] == "day_torch":
        manifest["environment"]["sequence"] = forecast.fits[0]["sequence_runtime"]
    if replay_manifest is not None:
        with (out_dir.parent / replay_from / "predictions.parquet").open("rb") as predictions_file:
            frozen_digest = hashlib.file_digest(predictions_file, "sha256").hexdigest()
        manifest["replayed_from"] = {
            "experiment_id": replay_manifest["experiment_id"], "config_sha256": replay_manifest["config_sha256"],
            "predictions_sha256": frozen_digest,
        }
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".windpower-exp-", dir=out_dir.parent) as temporary:
        staging = Path(temporary) / "run"
        staging.mkdir()
        pl.concat(prediction_frames).write_parquet(staging / "predictions.parquet")
        if fleet_frames:
            pl.concat(fleet_frames).write_parquet(staging / "fleet_predictions.parquet")
        pl.DataFrame(days, infer_schema_length=None).write_csv(staging / "per_day.csv")
        _write_json(staging / "metrics.json", metrics)
        manifest["finished_at_utc"] = datetime.now(UTC).isoformat()
        manifest["elapsed_seconds"] = perf_counter() - timer
        _write_json(staging / "manifest.json", manifest)
        _available_output(out_dir)
        staging.rename(out_dir)
    return out_dir

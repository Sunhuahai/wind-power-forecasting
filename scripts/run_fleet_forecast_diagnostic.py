"""Fixed D+1 input ablation. Forecast vintages are not known in this archive."""
import argparse
import csv
import io
import json
import shutil
import tarfile
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from tempfile import TemporaryFile
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.run_fleet_scada_baseline import CONFIG, _load_grid, _pool
from windpower.data.quality_scada import parse_number
from windpower.data.scada_f01 import sha256_of
from windpower.data.scada_grid import STEP, STEP_MINUTES, STEPS_PER_DAY
from windpower.evaluation.guangxi import POLICIES
from windpower.evaluation.scada_scores import basic_metrics

STEPS_PER_HOUR = STEPS_PER_DAY // 24
POWER_LAG = 2 * STEPS_PER_DAY
GX_RULE = "GX_WIND_PUBLIC_2025"
DAY_AHEAD_FIRST_LEAD = 15 * 60 + 15  # 前一日 08:45 至目标日 00:00


def read_weather(archive, start, end, turbines):
    grids = {turbine: np.full(((end - start).days * 24, 2), np.nan) for turbine in turbines}
    seen = set()
    (member,) = [
        entry for entry in archive.getmembers() if entry.isfile()
        and PurePosixPath(entry.name).name == "ALL_10_TURBINES_WEATHER.csv"
    ]
    with io.TextIOWrapper(archive.extractfile(member), encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            valid = datetime.strptime(row["time"], "%Y/%m/%d %H:%M")
            if not start <= valid < end:
                continue
            turbine = row["turbine_id"]
            if turbine not in grids or valid.minute != 0 or valid.second != 0:
                raise ValueError("Unexpected turbine or non-hourly weather timestamp")
            hour = (valid - start) // (STEP * STEPS_PER_HOUR)
            key = (turbine, hour)
            if key in seen:
                raise ValueError("Duplicate turbine/hour in forecast export")
            seen.add(key)
            speed, _ = parse_number(row["wind_speed_100m"])
            direction, _ = parse_number(row["wind_direction_100m"])
            if speed is not None and speed >= 0 and direction is not None and 0 <= direction <= 360:
                grids[turbine][hour] = speed, direction
    return grids


def score(grid, weather, split, *, fit_stop=None):
    if fit_stop is None:
        fit_stop = split
    if not 0 < fit_stop <= split:
        raise ValueError("Training must end at or before validation")
    target = np.arange(POWER_LAG, len(grid))
    speed, direction = weather[target // STEPS_PER_HOUR].T
    phase = 2 * np.pi * (target % STEPS_PER_DAY) / STEPS_PER_DAY
    angle = np.deg2rad(direction)
    history, actual = grid[target - POWER_LAG], grid[target]
    control = np.column_stack((history, np.sin(phase), np.cos(phase)))
    features = np.column_stack((control, speed, speed**2, speed*np.sin(angle), speed*np.cos(angle)))
    eligible = np.isfinite(actual) & np.isfinite(history)
    paired = eligible & np.isfinite(features).all(axis=1)
    train = paired & (target < fit_stop)
    validation = paired & (target >= split)
    if not train.any() or not validation.any():
        raise ValueError("No paired training or validation points")

    scoreable_input = (target >= split) & np.isfinite(features).all(axis=1)
    result = {}
    predictions = {}
    for name, inputs in (("history", control), ("history_forecast", features)):
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(inputs[train], actual[train])
        prediction = np.full(len(grid) - split, np.nan)
        prediction[target[scoreable_input] - split] = model.predict(inputs[scoreable_input])
        predictions[name] = prediction
        result[name] = basic_metrics(actual[validation], prediction[target[validation] - split])
    metrics = dict(train_points=int(train.sum()), validation_points=int(validation.sum()),
                   validation_power_pairs=int((eligible & (target >= split)).sum()), models=result)
    return metrics, predictions


def score_fleet_policy_proxy(power, models, split, validation_start, *, scale_end=None):
    """Apply the published D+1 formula to the complete native fleet days."""
    return dict(
        **score_native_d1_proxy(power, models, split, validation_start, scale_end=scale_end),
        score_scope="10m_ten_turbine_sum_research_proxy",
        scale_source="training_period_max_simultaneous_ten_turbine_net_power",
    )


def score_native_d1_proxy(power, models, split, validation_start, *, scale_end=None, diagnostics=True):
    """Score complete common 10-minute days using a training-only capacity proxy."""
    if scale_end is None:
        scale_end = split
    if not 0 < scale_end <= split:
        raise ValueError("Capacity proxy must come from the training period")
    train_power = power[:scale_end]
    train_available = np.isfinite(train_power)
    if not train_available.any():
        raise ValueError("No usable training power for the policy proxy")
    capacity_kw = float(train_power[train_available].max())
    if capacity_kw <= 0:
        raise ValueError("Training maximum must be positive for the policy proxy")
    actual = power[split:].reshape(-1, STEPS_PER_DAY)
    reference_available = np.isfinite(actual)
    threshold = POLICIES[GX_RULE]["thresholds"]["day_ahead"]
    paired = reference_available.copy()
    predicted = {name: values.reshape(actual.shape) for name, values in models.items()}
    for values in predicted.values():
        paired &= np.isfinite(values)
    complete = paired.all(axis=1)
    days = []
    for index, paired_day in enumerate(paired):
        days.append(dict(
            target_day=str(validation_start.date() + timedelta(days=index)),
            paired_points=int(paired_day.sum()),
            missing_reference_points=int((~reference_available[index]).sum()),
            missing_prediction_points={
                name: int((~np.isfinite(values[index])).sum()) for name, values in predicted.items()
            },
            proxy_accuracy={},
        ))

    metrics = {}
    for name, values in predicted.items():
        relative_error = (values[complete] - actual[complete]) / np.maximum(
            actual[complete], 0.2 * capacity_kw
        )
        scores = 1 - np.sqrt(np.mean(relative_error**2, axis=1))
        for index, value in zip(np.flatnonzero(complete), scores, strict=True):
            days[index]["proxy_accuracy"][name] = float(value)
        metrics[name] = dict(
            mean_daily_accuracy=float(scores.mean()) if len(scores) else None,
            passing_days=int((scores >= threshold).sum()),
            pass_share=float((scores >= threshold).mean()) if len(scores) else None,
        )
        if not diagnostics:
            continue
        metrics[name].update(
            raw_actual_metrics_mw=(basic_metrics(actual[paired] / 1000, values[paired] / 1000)
                                   if paired.any() else None),
            per_lead_mw=[
                dict(lead_minutes=DAY_AHEAD_FIRST_LEAD + STEP_MINUTES * lead,
                     **basic_metrics(a[mask] / 1000, b[mask] / 1000))
                for lead, (a, b, mask) in enumerate(zip(actual.T, values.T, paired.T, strict=True))
                if mask.any()
            ],
        )
    return dict(
        rule_version=GX_RULE, product="day_ahead", threshold=threshold,
        scale_kw=capacity_kw, interval_minutes=STEP_MINUTES,
        points_per_day=STEPS_PER_DAY, expected_days=len(actual), complete_days=int(complete.sum()),
        expected_points=int(actual.size), paired_points=int(paired.sum()),
        scored_points=int(complete.sum()) * STEPS_PER_DAY,
        official_reporting_rate=None, models=metrics, days=days,
    )


def load_delivery(path, cfg, start, end):
    digest = sha256_of(path)
    if digest != cfg["archive_sha256"]:
        raise ValueError(f"Expected the registered archive, got {digest}")
    power_by_turbine = {}
    with tarfile.open(path) as outer, TemporaryFile() as stage:
        weather = read_weather(outer, start, end, cfg["turbines"])
        (inner,) = [entry for entry in outer.getmembers() if entry.isfile() and entry.name.endswith(".zip")]
        with outer.extractfile(inner) as stream:
            shutil.copyfileobj(stream, stage)
        stage.seek(0)
        with ZipFile(stage, metadata_encoding="gb18030") as zipped:
            for turbine in cfg["turbines"]:
                (member,) = [m for m in zipped.namelist() if PurePosixPath(m).parent.name == cfg["partition"]
                             and PurePosixPath(m).name == f"{turbine}号风机十分钟数据.csv"]
                power_by_turbine[turbine] = _load_grid(zipped, member, turbine, start, end)
    return digest, power_by_turbine, weather


def run(path):
    cfg = json.loads(CONFIG.read_text())
    start, validation, end = (
        datetime.fromisoformat(cfg[key]) for key in ("train_start", "validation_start", "validation_end")
    )
    split = (validation - start) // STEP
    digest, power_by_turbine, weather = load_delivery(path, cfg, start, end)
    turbines = {}
    prediction_by_turbine = {}
    for turbine, power in power_by_turbine.items():
        turbines[turbine], predictions = score(power, weather[turbine], split)
        for name, values in predictions.items():
            prediction_by_turbine.setdefault(name, []).append(values)
    proxy = score_fleet_policy_proxy(
        np.sum(list(power_by_turbine.values()), axis=0),
        {name: np.sum(values, axis=0) for name, values in prediction_by_turbine.items()},
        split, validation,
    )
    return dict(
        task="target_time_forecast_diagnostic",
        archive_sha256=digest,
        split={key: cfg[key] for key in ("train_start", "validation_start", "validation_end")},
        availability_verified=False,
        GX_policy_accuracy=None,
        GX_day_ahead_proxy=proxy,
        turbine=turbines,
        fleet={m: _pool([v["models"][m] for v in turbines.values()])
               for m in ("history", "history_forecast")},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), ensure_ascii=False, indent=2, allow_nan=False))

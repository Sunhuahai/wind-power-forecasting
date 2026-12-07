"""Development-only variants for the 80% ten-turbine day-ahead policy target."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import tarfile
from datetime import datetime
from pathlib import Path, PurePosixPath
from subprocess import check_output
from tempfile import TemporaryFile
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer, StandardScaler

from scripts.import_fleet_gfs_d1 import confirmed_grid
from scripts.run_fleet_d1_wind_response import fit_tree, load_period, make_inputs
from scripts.run_fleet_day_ahead_curve import curve_inputs, fit_curves, power_bands
from scripts.run_fleet_forecast_diagnostic import STEPS_PER_HOUR, score_fleet_policy_proxy
from scripts.run_fleet_gfs_d1 import load_gfs
from windpower.data.quality_scada import parse_number
from windpower.data.scada_grid import STEP, STEPS_PER_DAY

PROTOCOL = Path("configs/fleet_d1_accuracy80.json")
STATE_FIELDS = (
    "平均风速(m/s)", "风机故障时间(h)", "风机维护时间(h)", "风机发电时间(h)",
)


def observed_state(archive_path, cfg, start, end, *, by_turbine=False):
    shape = ((end - start) // STEP, len(cfg["turbines"]), len(STATE_FIELDS))
    values = np.full(shape, np.nan)
    with tarfile.open(archive_path) as archive, TemporaryFile() as stage:
        inner, = [m for m in archive.getmembers() if m.isfile() and m.name.endswith(".zip")]
        with archive.extractfile(inner) as source:
            shutil.copyfileobj(source, stage)
        stage.seek(0)
        with ZipFile(stage, metadata_encoding="gb18030") as zipped:
            for i, turbine in enumerate(cfg["turbines"]):
                filename, = [m for m in zipped.namelist()
                             if PurePosixPath(m).parent.name == cfg["partition"]
                             and PurePosixPath(m).name == f"{turbine}号风机十分钟数据.csv"]
                with io.TextIOWrapper(zipped.open(filename), encoding="gb18030", newline="") as stream:
                    rows = csv.reader(stream)
                    header = next(rows)
                    stamp = header.index("统计时间")
                    indices = [header.index(field) for field in STATE_FIELDS]
                    for row in rows:
                        when = datetime.fromisoformat(row[stamp].replace("/", "-"))
                        if start <= when < end:
                            index = (when - start) // STEP
                            for j, column in enumerate(indices):
                                value, _ = parse_number(row[column])
                                if value is not None and value >= 0:
                                    values[index, i, j] = value if j == 0 else float(value > 0)
    return values if by_turbine else fleet_state(values)


def fleet_state(values):
    state = np.full((len(values), len(STATE_FIELDS)), np.nan)
    for j, feature in enumerate(values.transpose(2, 0, 1)):
        usable = np.isfinite(feature).any(axis=1)
        reducer = np.nanmedian if j == 0 else np.nanmean
        state[usable, j] = reducer(feature[usable], axis=1)
    return state


def prior_state(power, observed, windows):
    source = np.column_stack((power, observed))
    daily = np.full((len(power) // STEPS_PER_DAY, len(windows) * (source.shape[1] + 2)), np.nan)
    for day in range(1, len(daily)):
        stop = (day - 1) * STEPS_PER_DAY + 52  # Include source 08:30, leave 15 min to issue.
        next_column = 0
        for width in windows:
            recent = source[max(0, stop - width):stop]
            for column, series in enumerate(recent.T):
                measured = series[np.isfinite(series)]
                if len(measured) >= width // 3:
                    daily[day, next_column + column] = measured.mean()
                    if column < 2:
                        daily[day, next_column + source.shape[1] + column] = measured.std()
            next_column += source.shape[1] + 2
    return np.repeat(daily, STEPS_PER_DAY, axis=0)


def model_inputs(context, extra, gfs, power, state, cfg):
    daily_gfs = gfs[:, 0].reshape(-1, 24)
    gfs_angle = np.deg2rad(gfs[:, 1])
    gfs_features = np.column_stack((
        gfs[:, 0], gfs[:, 0] * np.sin(gfs_angle), gfs[:, 0] * np.cos(gfs_angle),
        np.repeat(daily_gfs.mean(axis=1), 24), np.repeat(daily_gfs.std(axis=1), 24),
    ))
    with_state = np.column_stack((
        context, np.repeat(extra[:, 2:], STEPS_PER_HOUR, axis=0),
        prior_state(power, state, cfg["state_windows"]),
    ))
    dual_weather = np.column_stack((with_state, np.repeat(gfs_features, STEPS_PER_HOUR, axis=0)))
    return with_state, dual_weather


def fill_context(inputs, base, train, cutoff):
    filled = inputs.copy()
    for column in filled[:, base.shape[1]:].T:
        train_values = column[:cutoff][train]
        train_values = train_values[np.isfinite(train_values)]
        column[~np.isfinite(column)] = np.median(train_values) if len(train_values) else 0.0
    return filled


def fit_daily(inputs, power, cutoff, left, train, capacity, cfg, curve):
    """IRLS for the daily norm of policy-scaled residuals."""
    eligible = np.isfinite(inputs[left:]).all(axis=1)
    train_input = inputs[:cutoff][train]
    valid_input = inputs[left:][eligible]
    spline = SplineTransformer(n_knots=curve["curve_quantile_knots"],
                              degree=curve["curve_degree"], knots="quantile",
                              extrapolation="constant", include_bias=False)
    train_design = np.column_stack((spline.fit_transform(train_input[:, :1]), train_input[:, 1:]))
    eval_design = np.column_stack((spline.transform(valid_input[:, :1]), valid_input[:, 1:]))
    scaler = StandardScaler()
    train_design = scaler.fit_transform(train_design)
    eval_design = scaler.transform(eval_design)
    y = power[:cutoff][train]
    day = np.flatnonzero(train) // STEPS_PER_DAY
    denominator = np.maximum(y / capacity, 0.2)
    counts = np.maximum(np.bincount(day), 1)
    daily_weight = np.ones_like(y)
    ridge = Ridge(alpha=curve["ridge_alpha"])
    for _ in range(cfg["daily_irls_iterations"]):
        weights = daily_weight / denominator**2
        ridge.fit(train_design, y, sample_weight=weights / weights.mean())
        error = (ridge.predict(train_design) - y) / (capacity * denominator)
        per_day = np.sqrt(np.bincount(day, weights=error**2) / counts)
        daily_weight = 1 / (counts[day] * np.maximum(per_day[day], cfg["daily_normalized_rmse_floor"]))
    predicted = np.full(len(power) - left, np.nan)
    predicted[eligible] = ridge.predict(eval_design)
    return predicted


def observed_wind_diagnostic(power, state, delivered_weather, cutoff, left, validation, curve, baseline):
    hourly = state[:, 0].reshape(-1, STEPS_PER_HOUR)
    wind = np.full(len(hourly), np.nan)
    usable = np.isfinite(hourly).any(axis=1)
    wind[usable] = np.nanmean(hourly[usable], axis=1)
    oracle_weather = np.column_stack((wind, delivered_weather[:, 1]))
    oracle = curve_inputs(power, oracle_weather)
    forecast, _ = fit_curves(oracle, power, cutoff, left, len(power), [2], curve)
    return score_fleet_policy_proxy(power, {"forecast_context": baseline,
                                            "target_wind_diagnostic": forecast[2]},
                                   left, validation, scale_end=cutoff)


def run(archive):
    cfg = json.loads(PROTOCOL.read_text())
    reference = json.loads(Path(cfg["reference_protocol"]).read_text())
    fleet = json.loads(Path(reference["base_protocol"]).read_text())
    curve = json.loads(Path(reference["curve_protocol"]).read_text())
    start, validation, end = [datetime.fromisoformat(fleet[key])
                              for key in ("train_start", "validation_start", "validation_end")]
    cutoff = (datetime.fromisoformat(reference["fit_end_exclusive"]) - start) // STEP
    left = (validation - start) // STEP
    digest, power, weather, extra = load_period(
        archive, fleet, start, end, dict(reference, weather_columns=cfg["weather_columns"]),
    )
    state = observed_state(archive, fleet, start, end)
    gfs, gfs_digest = load_gfs(cfg["public_gfs_snapshot"], confirmed_grid(archive, fleet), start, end)
    base, context = make_inputs(power, weather, extra[:, :2], reference)
    train = np.isfinite(base[:cutoff]).all(axis=1) & np.isfinite(power[:cutoff])
    capacity = float(np.nanmax(power[:cutoff]))
    state_input, dual = model_inputs(context, extra, gfs, power, state, cfg)
    context, state_input, dual = [fill_context(x, base, train, cutoff) for x in (context, state_input, dual)]
    forecasts = {}
    for name, inputs in (("context_curve", context), ("state_curve", state_input), ("dual_weather_curve", dual)):
        pred, n = fit_curves(inputs, power, cutoff, left, len(power), [2], curve)
        if n != int(train.sum()):
            raise RuntimeError("Candidate fit sample differs from frozen baseline")
        forecasts[name] = pred[2]
    forecasts["daily_context"] = fit_daily(context, power, cutoff, left, train, capacity, cfg, curve)
    forecasts["daily_state_curve"] = fit_daily(state_input, power, cutoff, left, train, capacity, cfg, curve)
    for name, inputs in (("state_tree", state_input), ("dual_weather_tree", dual)):
        forecasts[name] = fit_tree(inputs, power, train, left, len(power), capacity, reference["tree"])
    forecasts["state_curve_tree_mix"] = (forecasts["state_curve"] + forecasts["state_tree"]) / 2
    forecasts["weather_tree_mix"] = (forecasts["state_tree"] + forecasts["dual_weather_tree"]) / 2
    baseline = forecasts["context_curve"]
    if any(not np.array_equal(np.isfinite(values), np.isfinite(baseline)) for values in forecasts.values()):
        raise RuntimeError("Candidate coverage differs from frozen baseline")
    report = score_fleet_policy_proxy(power, forecasts, left, validation, scale_end=cutoff)
    winner = max(cfg["candidate_order"], key=lambda name: (
        report["models"][name]["mean_daily_accuracy"],
        -report["models"][name]["raw_actual_metrics_mw"]["RMSE"],
    ))
    accuracy = report["models"][winner]["mean_daily_accuracy"]
    diagnostic = observed_wind_diagnostic(power, state, weather, cutoff, left, validation, curve, baseline)
    return dict(experiment=cfg["experiment"], git_commit=check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                archive_sha256=digest, config_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
                public_gfs_sha256=gfs_digest, train_points=int(train.sum()), best_candidate=winner,
                target_mean_daily_accuracy=cfg["target_mean_daily_proxy_accuracy"],
                validation_target_met=accuracy >= cfg["target_mean_daily_proxy_accuracy"],
                days_above_80={
                    m: sum(day["proxy_accuracy"].get(m, -1) >= cfg["target_mean_daily_proxy_accuracy"]
                           for day in report["days"]) for m in report["models"]
                },
                validation=report,
                power_bands=power_bands(power[left:], forecasts, report["scale_kw"]),
                observed_wind_diagnostic=diagnostic, test_opened=False, GX_policy_accuracy=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), ensure_ascii=False, indent=2, allow_nan=False))

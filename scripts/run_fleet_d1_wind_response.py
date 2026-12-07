"""Optimize the registered ten-turbine D+1 curve and gate an independent holdout."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import tarfile
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from subprocess import check_output

import numpy as np
from lightgbm import LGBMRegressor

from scripts.run_fleet_day_ahead_curve import compare_days, curve_inputs, fit_curves, power_bands
from scripts.run_fleet_forecast_diagnostic import (
    STEPS_PER_HOUR, load_delivery, score_fleet_policy_proxy,
)
from scripts.run_fleet_gfs_d1 import compare_raw_errors, shared_vendor_weather
from windpower.data.quality_scada import parse_number
from windpower.data.scada_grid import STEP, STEP_MINUTES, STEPS_PER_DAY

PROTOCOL = Path("configs/fleet_d1_wind_response.json")
BASELINE = "policy_curve"


def read_extra_weather(archive_path, start, end, columns):
    totals = np.zeros(((end - start) // timedelta(hours=1), len(columns)))
    counts = np.zeros(totals.shape, dtype=int)
    with tarfile.open(archive_path) as archive:
        weather, = [entry for entry in archive.getmembers() if entry.isfile()
                    and PurePosixPath(entry.name).name == "ALL_10_TURBINES_WEATHER.csv"]
        with io.TextIOWrapper(archive.extractfile(weather), encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                valid = datetime.strptime(row["time"], "%Y/%m/%d %H:%M")
                if not start <= valid < end:
                    continue
                hour = (valid - start) // timedelta(hours=1)
                for j, column in enumerate(columns):
                    value, _ = parse_number(row[column])
                    if value is not None and value >= 0:
                        totals[hour, j] += value
                        counts[hour, j] += 1
    return np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)


def load_period(archive, cfg, start, end, protocol):
    digest, turbines, weather = load_delivery(archive, cfg, start, end)
    return (
        digest, np.sum(list(turbines.values()), axis=0), shared_vendor_weather(weather),
        read_extra_weather(archive, start, end, protocol["weather_columns"]),
    )


def make_inputs(power, weather, extra_weather, cfg):
    base = curve_inputs(power, weather)
    speed = weather[:, 0]
    near_surface, gust = extra_weather.T
    hourly_day = speed.reshape(-1, 24)
    earlier = np.column_stack((hourly_day[:, :1], hourly_day[:, :-1]))
    later = np.column_stack((hourly_day[:, 1:], hourly_day[:, -1:]))
    tendency = later - earlier
    contrasts = np.column_stack((speed - near_surface, gust - speed, tendency.ravel()))
    contrasts[~np.isfinite(contrasts)] = 0

    clock = cfg["recent_power"]
    last = (clock["hour"] * 60 + clock["last_source_minute"]) // STEP_MINUTES
    windows = power.reshape(-1, STEPS_PER_DAY)[:-1, last - clock["lookback_steps"] + 1:last + 1]
    recent = np.full(len(hourly_day), np.nan)
    for day, window in enumerate(windows, start=1):
        available = window[np.isfinite(window)]
        if len(available) >= clock["minimum_observations"]:
            recent[day] = np.median(available)
    context = np.column_stack((
        base, np.repeat(contrasts, STEPS_PER_HOUR, axis=0), np.repeat(recent, STEPS_PER_DAY),
    ))
    return base, context


def fit_weighted_tree(features, y, capacity, params):
    model = LGBMRegressor(**params)
    weights = np.maximum(y / capacity, 0.2) ** -2
    model.fit(features, y, sample_weight=weights / weights.mean())
    return model.booster_


def fit_tree(context, power, train, left, right, capacity, params):
    model = fit_weighted_tree(context[:len(train)][train], power[:len(train)][train], capacity, params)
    inputs = context[left:right]
    usable = np.isfinite(inputs).all(axis=1)
    forecast = np.full(right - left, np.nan)
    forecast[usable] = model.predict(inputs[usable], num_threads=1)
    return forecast


def predict(base, context, power, cutoff, left, right, names, protocol, curve):
    train = np.isfinite(base[:cutoff]).all(axis=1) & np.isfinite(power[:cutoff])
    needs_wind_blend = any(name.startswith("wind_blend") for name in names)
    baseline, n = fit_curves(base, power, cutoff, left, right, [0, 2] if needs_wind_blend else [2], curve)
    predictions = {BASELINE: baseline[2]}
    if any("blend_25" in name or "blend_50" in name for name in names):
        ramp = protocol["wind_ramp"]
        low, high = np.quantile(base[:cutoff, 0][train], [ramp["lower_quantile"], ramp["upper_quantile"]])
        wind = base[left:right, 0]
        mixing = np.clip((wind - low) / (high - low), 0, 1)

    context_names = [name for name in names if name.startswith("context")]
    if context_names:
        context = context[:right].copy()
        context_power = context[:, -1]
        seen = context_power[:cutoff][train]
        context_power[~np.isfinite(context_power)] = np.nanmedian(seen)
        needs_context_blend = any(name.startswith("context_blend") for name in context_names)
        if "context_curve" in context_names or needs_context_blend:
            predictions_context, count = fit_curves(
                context, power, cutoff, left, right, [0, 2] if needs_context_blend else [2], curve,
            )
            if count != n:
                raise RuntimeError("Baseline and context curve training masks differ")
        if any(name.startswith("context_tree") for name in context_names):
            tree = fit_tree(
                context, power, train, left, right, float(np.nanmax(power[:cutoff])), protocol["tree"],
            )

    for name in names:
        if name.startswith("wind_blend"):
            share = int(name.rsplit("_", 1)[1]) / 100
            predictions[name] = baseline[2] + share * mixing * (baseline[0] - baseline[2])
        elif name.startswith("context_blend"):
            share = int(name.rsplit("_", 1)[1]) / 100
            predictions[name] = predictions_context[2] + share * mixing * (
                predictions_context[0] - predictions_context[2]
            )
        elif name == "context_curve":
            predictions[name] = predictions_context[2]
        elif name == "context_tree":
            predictions[name] = tree
        elif name == "context_tree_blend":
            predictions[name] = (tree + baseline[2]) / 2
        else:
            raise ValueError(f"Unknown registered candidate {name}")
    if any(not np.array_equal(np.isfinite(values), np.isfinite(baseline[2]))
           for values in predictions.values()):
        raise RuntimeError("Candidate visibility differs from the baseline")
    return predictions, n


def raw_bands(report, model):
    return {
        band: report[band]["metrics_mw"][model]["MAE"]
        for band in ("below_20pct", "20_to_below_80pct")
    }


def assess(power, preds, cutoff, left, when, settings):
    actual = power[left:]
    report = score_fleet_policy_proxy(power, preds, left, when, scale_end=cutoff)
    if not report["complete_days"]:
        raise RuntimeError("No complete days for proxy scoring")
    bands = power_bands(actual, preds, report["scale_kw"])
    raw_deltas = compare_raw_errors(
        actual, preds, when, settings, [(name, BASELINE) for name in preds if name != BASELINE],
    )
    policy_deltas = {
        name: compare_days(report, BASELINE, settings, candidate=name)
        for name in preds if name != BASELINE
    }
    return {"proxy": report, "power_bands": bands, "raw_deltas_mw": raw_deltas,
            "policy_deltas": policy_deltas}


def validation_gate(metrics, protocol):
    models = metrics["proxy"]["models"]
    bands = metrics["power_bands"]
    base = models[BASELINE]
    baseline_bands = raw_bands(bands, BASELINE)
    thresholds = protocol["gates"]
    gates = {}
    for raw in metrics["raw_deltas_mw"]:
        name = raw["candidate"]
        model = models[name]
        candidate_bands = raw_bands(bands, name)
        comparisons = {
            "mean_accuracy": model["mean_daily_accuracy"] - base["mean_daily_accuracy"]
            > thresholds["minimum_daily_accuracy_gain"],
            "passing_days": model["passing_days"] - base["passing_days"]
            >= thresholds["minimum_change_in_passing_days"],
            "middle_mae": baseline_bands["20_to_below_80pct"] - candidate_bands["20_to_below_80pct"]
            >= thresholds["minimum_middle_mae_gain_mw"],
            "low_mae": candidate_bands["below_20pct"] - baseline_bands["below_20pct"]
            <= thresholds["maximum_low_mae_increase_mw"],
            "rmse_ci": raw["delta_RMSE_high"] <= thresholds["maximum_rmse_ci_upper_mw"],
        }
        gates[name] = dict(passed=all(comparisons.values()), criteria=comparisons)
    eligible = [name for name in protocol["candidate_order"] if gates[name]["passed"]]
    winner = max(eligible, key=lambda name: (
        models[name]["mean_daily_accuracy"], -models[name]["raw_actual_metrics_mw"]["RMSE"],
    ), default=None)
    return dict(selected=winner, candidates=gates)


def inner_scores(base, context, power, start, protocol, curve):
    folds = []
    names = protocol["candidate_order"]
    for lower, upper in curve["inner_windows"]:
        when = datetime.fromisoformat(lower)
        left = (when - start) // STEP
        right = (datetime.fromisoformat(upper) - start) // STEP
        cutoff = left - curve["fit_gap_days"] * STEPS_PER_DAY
        predictions, n = predict(
            base[:right], context[:right], power[:right], cutoff, left, right, names, protocol, curve,
        )
        proxy = score_fleet_policy_proxy(power[:right], predictions, left, when, scale_end=cutoff)
        folds.append(dict(start=lower, end_exclusive=upper, train_points=n,
                          complete_days=proxy["complete_days"], paired_points=proxy["paired_points"],
                          models={name: {k: result[k] for k in ("mean_daily_accuracy", "passing_days",
                                                                "raw_actual_metrics_mw")}
                                  for name, result in proxy["models"].items()}))
    return folds


def run(archive, validation_file=None):
    protocol = json.loads(PROTOCOL.read_text())
    cfg_path, curve_path = map(Path, (protocol["base_protocol"], protocol["curve_protocol"]))
    cfg, curve = [json.loads(path.read_text()) for path in (cfg_path, curve_path)]
    start, validation, end = [datetime.fromisoformat(cfg[field])
                              for field in ("train_start", "validation_start", "validation_end")]
    cutoff = (datetime.fromisoformat(protocol["fit_end_exclusive"]) - start) // STEP
    digest, power, weather, extras = load_period(archive, cfg, start, end, protocol)
    base, context = make_inputs(power, weather, extras, protocol)
    manifest = dict(
        experiment=protocol["experiment"], archive_sha256=digest,
        git_commit=check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        config_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in (PROTOCOL, cfg_path, curve_path)},
        GX_policy_accuracy=None, GX_ultra_short_policy_accuracy=None,
        field_receipt_verified=False,
    )
    left = (validation - start) // STEP
    validation_preds, n = predict(
        base, context, power, cutoff, left, len(power), protocol["candidate_order"], protocol, curve,
    )
    metrics = assess(power, validation_preds, cutoff, left, validation, curve["uncertainty"])
    gate = validation_gate(metrics, protocol)
    if validation_file is None:
        return dict(**manifest, test_opened=False, train_points=n, validation_gate=gate,
                    training_folds=inner_scores(base, context, power, start, protocol, curve),
                    validation=metrics)
    stored_bytes = validation_file.read_bytes()
    previous = json.loads(stored_bytes)
    if any(previous[key] != manifest[key] for key in ("experiment", "archive_sha256", "config_sha256",
                                                       "git_commit")) or previous["validation_gate"] != gate:
        raise RuntimeError("Frozen validation gate and run manifest do not match")
    winner = gate["selected"]
    if winner is None:
        raise RuntimeError("No candidate passed the registered gate. Holdout remains locked.")
    hold = protocol["holdout"]
    context_start, test_start, test_end = [datetime.fromisoformat(hold[k])
                                          for k in ("context_start", "start", "end_exclusive")]
    if context_start != end:
        raise ValueError("Holdout context must follow the validation grid")
    _, late_power, late_weather, late_extra = load_period(
        archive, dict(cfg, partition=hold["partition"]), context_start, test_end, protocol,
    )
    if len(late_power) != (test_end - end) // STEP:
        raise ValueError("Unexpected holdout grid")
    power = np.concatenate((power, late_power))
    base, context = make_inputs(power, np.vstack((weather, late_weather)),
                                np.vstack((extras, late_extra)), protocol)
    test_left = (test_start - start) // STEP
    predictions, count = predict(
        base, context, power, cutoff, test_left, len(power), [winner], protocol, curve,
    )
    if count != n:
        raise RuntimeError("Frozen fit used a different number of training points")
    return dict(**manifest, test_opened=True, train_points=n, selected=winner,
                frozen_validation_sha256=hashlib.sha256(stored_bytes).hexdigest(),
                holdout=assess(power, predictions, cutoff, test_left, test_start, curve["uncertainty"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--holdout-from", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive, args.holdout_from), ensure_ascii=False, indent=2, allow_nan=False))

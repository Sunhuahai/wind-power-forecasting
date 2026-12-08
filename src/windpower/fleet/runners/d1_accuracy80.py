"""Development-only variants for the 80% ten-turbine day-ahead policy target."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from subprocess import check_output

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer, StandardScaler

from windpower.data.scada_grid import STEP, STEPS_PER_DAY
from windpower.fleet.data import confirmed_grid, load_gfs, load_period, observed_state
from windpower.fleet.evaluation import power_bands, score_fleet_policy_proxy
from windpower.fleet.features import (
    STEPS_PER_HOUR, curve_inputs, fill_context, make_inputs, model_inputs,
)
from windpower.fleet.models import fit_curves, fit_tree

PROTOCOL = Path("configs/fleet_d1_accuracy80.json")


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), ensure_ascii=False, indent=2, allow_nan=False))

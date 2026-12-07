"""Test whether issue-time wind calibration reduces the gap to the policy target."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from subprocess import check_output

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge

from scripts.import_fleet_gfs_d1 import confirmed_grid
from scripts.run_fleet_d1_accuracy80 import fill_context, model_inputs, observed_state
from scripts.run_fleet_d1_wind_response import fit_tree, load_period, make_inputs
from scripts.run_fleet_day_ahead_curve import curve_inputs, fit_curves, power_bands
from scripts.run_fleet_forecast_diagnostic import STEPS_PER_HOUR, score_fleet_policy_proxy
from scripts.run_fleet_gfs_d1 import load_gfs
from windpower.data.scada_grid import STEP

PROTOCOL = Path("configs/fleet_d1_wind_calibration.json")


def hourly_average(ticks):
    rows = ticks.reshape(-1, STEPS_PER_HOUR, ticks.shape[-1])
    counts = np.isfinite(rows).sum(axis=1)
    return np.divide(np.nansum(rows, axis=1), counts,
                     out=np.full(counts.shape, np.nan), where=counts > 0)


def timing_diagnostic(observed, sources):
    aligned = {}
    for name, series in sources.items():
        by_shift = {}
        for shift in range(-8, 9):
            cutoff = abs(shift)
            if shift > 0:
                actual, forecast = observed[:-cutoff], series[cutoff:]
            elif shift < 0:
                actual, forecast = observed[cutoff:], series[:-cutoff]
            else:
                actual, forecast = observed, series
            common = np.isfinite(actual) & np.isfinite(forecast)
            by_shift[shift] = float(np.corrcoef(actual[common], forecast[common])[0, 1])
        aligned[name] = by_shift
    return aligned


def calibrate(hourly, observed, raw_wind, left_hour, cutoff_hour, cfg):
    use = np.isfinite(hourly).all(axis=1)
    fit = use[:cutoff_hour] & np.isfinite(observed[:cutoff_hour])
    x, y = hourly[:cutoff_hour][fit], observed[:cutoff_hour][fit]
    evaluation = hourly[left_hour:]
    available = use[left_hour:]
    wind = []
    for quantile in cfg["quantiles"]:
        tree = LGBMRegressor(objective="quantile", alpha=quantile, **cfg["wind_tree"])
        tree.fit(x, y)
        values = np.full(len(evaluation), np.nan)
        values[available] = np.maximum(tree.booster_.predict(evaluation[available], num_threads=1), 0)
        wind.append(values)
    q = np.sort(wind, axis=0)
    linear = Ridge().fit(raw_wind[:cutoff_hour][fit, None], y)
    comparable = available & np.isfinite(observed[left_hour:]) & np.isfinite(raw_wind[left_hour:])
    true_wind = observed[left_hour:][comparable]
    raw_prediction = linear.predict(raw_wind[left_hour:][comparable, None])
    accuracy = dict(
        n=int(comparable.sum()), fit_hours=int(fit.sum()),
        affine_vendor_rmse_ms=float(np.sqrt(np.mean((raw_prediction - true_wind)**2))),
        calibrated_median_rmse_ms=float(np.sqrt(np.mean((q[1, comparable] - true_wind)**2))),
        quantile_coverage=float(np.mean((q[0, comparable] <= true_wind) & (true_wind <= q[-1, comparable]))),
    )
    return q, accuracy


def run(archive):
    cfg = json.loads(PROTOCOL.read_text())
    first = json.loads(Path(cfg["reference_protocol"]).read_text())
    ref = json.loads(Path(first["reference_protocol"]).read_text())
    fleet = json.loads(Path(ref["base_protocol"]).read_text())
    curve = json.loads(Path(ref["curve_protocol"]).read_text())
    start, validation, end = [datetime.fromisoformat(fleet[k])
                              for k in ("train_start", "validation_start", "validation_end")]
    left = (validation - start) // STEP
    cutoff = (datetime.fromisoformat(ref["fit_end_exclusive"]) - start) // STEP
    digest, power, weather, extra = load_period(
        archive, fleet, start, end, dict(ref, weather_columns=first["weather_columns"]),
    )
    state = observed_state(archive, fleet, start, end)
    gfs, gfs_digest = load_gfs(first["public_gfs_snapshot"], confirmed_grid(archive, fleet), start, end)
    base, context = make_inputs(power, weather, extra[:, :2], ref)
    train = np.isfinite(base[:cutoff]).all(axis=1) & np.isfinite(power[:cutoff])
    state_input, dual = model_inputs(context, extra, gfs, power, state, first)
    state_input, dual = [fill_context(x, base, train, cutoff) for x in (state_input, dual)]
    strength = float(np.nanmax(power[:cutoff]))
    curve_state, n = fit_curves(state_input, power, cutoff, left, len(power), [2], curve)
    tree_state = fit_tree(state_input, power, train, left, len(power), strength, ref["tree"])
    benchmark = (curve_state[2] + tree_state) / 2

    measured = hourly_average(state[:, :1])[:, 0]
    left_hour, cutoff_hour = left // STEPS_PER_HOUR, cutoff // STEPS_PER_HOUR
    quantiles, accuracy = calibrate(hourly_average(dual), measured, weather[:, 0], left_hour, cutoff_hour, cfg)
    prior_cols = len(first["state_windows"]) * (state.shape[1] + 3)
    scenarios = []
    for wind in quantiles:
        calibrated = np.concatenate((measured[:left_hour], wind))
        scenario_weather = np.column_stack((calibrated, weather[:, 1]))
        inputs = np.column_stack((curve_inputs(power, scenario_weather), state_input[:, -prior_cols:]))
        predicted, _ = fit_curves(inputs, power, cutoff, left, len(power), [2], curve)
        scenarios.append(predicted[2])
    scenarios = np.array(scenarios)
    weighted = np.array(cfg["scenario_weights"])[:, None] / np.maximum(scenarios / strength, 0.2)**2
    scenario_power = (weighted * scenarios).sum(axis=0) / weighted.sum(axis=0)
    predictions = dict(
        previous_development_best=benchmark, calibrated_median=scenarios[1],
        calibrated_scenarios=scenario_power,
        median_mix=(scenarios[1] + benchmark) / 2,
        scenario_mix=(scenario_power + benchmark) / 2,
    )
    if any(not np.array_equal(np.isfinite(pred), np.isfinite(benchmark)) for pred in predictions.values()):
        raise RuntimeError("Calibrated wind changes the comparable validation coverage")
    report = score_fleet_policy_proxy(power, predictions, left, validation, scale_end=cutoff)
    winner = max(report["models"], key=lambda name: report["models"][name]["mean_daily_accuracy"])
    return dict(experiment=cfg["experiment"], git_commit=check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                archive_sha256=digest, public_gfs_sha256=gfs_digest, train_points=n,
                config_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
                best_candidate=winner, validation=report,
                validation_target_met=report["models"][winner]["mean_daily_accuracy"]
                >= first["target_mean_daily_proxy_accuracy"],
                power_bands=power_bands(power[left:], predictions, report["scale_kw"]),
                wind_diagnostic=accuracy,
                timing_diagnostic=timing_diagnostic(
                    measured[:cutoff_hour], {"vendor": weather[:cutoff_hour, 0], "gfs": gfs[:cutoff_hour, 0]}),
                test_opened=False, GX_policy_accuracy=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), ensure_ascii=False, indent=2, allow_nan=False))

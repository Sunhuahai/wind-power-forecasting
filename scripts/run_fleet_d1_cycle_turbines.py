"""Compare fresher GFS and turbine-resolved D+1 forecasts on the locked development set."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from subprocess import check_output

import numpy as np
from lightgbm import LGBMRegressor

from scripts.import_fleet_gfs_d1 import confirmed_grid
from scripts.run_fleet_d1_accuracy80 import (
    fill_context, fleet_state, model_inputs, observed_state, prior_state,
)
from scripts.run_fleet_d1_wind_response import fit_tree, make_inputs, read_extra_weather
from scripts.run_fleet_day_ahead_curve import curve_inputs, fit_curves, power_bands
from scripts.run_fleet_forecast_diagnostic import (
    STEPS_PER_HOUR, load_delivery, score_fleet_policy_proxy,
)
from scripts.run_fleet_gfs_d1 import load_gfs, shared_vendor_weather
from windpower.data.scada_grid import STEP

PROTOCOL = Path("configs/fleet_d1_cycle_turbines.json")


def per_turbine_curves(local, targets, fleet_power, cutoff, left, curve):
    forecasts, bounded = [], []
    for features, actual in zip(local, targets, strict=True):
        result, _ = fit_curves(features, actual, cutoff, left, len(fleet_power), [2], curve,
                               policy_reference=fleet_power)
        forecasts.append(result[2])
        train = np.isfinite(features[:cutoff]).all(axis=1) & np.isfinite(fleet_power[:cutoff])
        support = actual[:cutoff][train]
        bounded.append(np.clip(result[2], support.min(), support.max()))
    return np.sum(forecasts, axis=0), np.sum(bounded, axis=0)


def pooled_tree(local, targets, fleet_power, cutoff, left, train, capacity, tree_params):
    train_features, validation_features, labels = [], [], []
    for turbine, (features, actual) in enumerate(zip(local, targets, strict=True)):
        with_id = np.column_stack((features, np.full(len(features), turbine)))
        train_features.append(with_id[:cutoff][train])
        validation_features.append(with_id[left:])
        labels.append(actual[:cutoff][train])
    weights = np.maximum(fleet_power[:cutoff][train] / capacity, 0.2) ** -2
    model = LGBMRegressor(**tree_params)
    training = np.vstack(train_features)
    model.fit(training, np.concatenate(labels), sample_weight=np.tile(weights / weights.mean(), len(local)),
              categorical_feature=[training.shape[1] - 1])
    forecasts = []
    for features in validation_features:
        available = np.isfinite(features).all(axis=1)
        forecast = np.full(len(features), np.nan)
        forecast[available] = model.booster_.predict(features[available], num_threads=1)
        forecasts.append(forecast)
    return np.sum(forecasts, axis=0)


def local_features(power, observed, weather, common, base, cutoff, train, windows):
    base_turbine = curve_inputs(power, weather)
    added = np.column_stack((common, prior_state(power, observed, windows)))
    features = fill_context(np.column_stack((base_turbine, added)), base, train, cutoff)
    features[:cutoff][~train] = np.nan
    return features


def local_oracle(features, states, weather):
    rounded = []
    for design, observed in zip(features, states.transpose(1, 0, 2), strict=True):
        grouped = observed[:, 0].reshape(-1, STEPS_PER_HOUR)
        n = np.isfinite(grouped).sum(axis=1)
        hour = np.divide(np.nansum(grouped, axis=1), n, out=np.full(len(n), np.nan), where=n > 0)
        wind = np.repeat(hour, STEPS_PER_HOUR)
        angle = np.repeat(np.deg2rad(weather[:, 1]), STEPS_PER_HOUR)
        inputs = design.copy()
        inputs[:, :3] = np.column_stack((wind, wind * np.sin(angle), wind * np.cos(angle)))
        rounded.append(inputs)
    return rounded


def wind_errors(state, early, late, cutoff, left):
    measured = state[:, 0].reshape(-1, STEPS_PER_HOUR)
    n = np.isfinite(measured).sum(axis=1)
    hourly = np.divide(np.nansum(measured, axis=1), n, out=np.full(len(n), np.nan), where=n > 0)
    cutoff_hour, left_hour = cutoff // STEPS_PER_HOUR, left // STEPS_PER_HOUR
    train = np.isfinite(hourly[:cutoff_hour])
    valid = np.isfinite(hourly[left_hour:])
    output = {"n": int(valid.sum())}
    for name, wind in (("12Z", early), ("18Z", late)):
        raw = wind[:, 0]
        slope, intercept = np.polyfit(raw[:cutoff_hour][train], hourly[:cutoff_hour][train], 1)
        predicted = slope * raw[left_hour:][valid] + intercept
        residual = predicted - hourly[left_hour:][valid]
        output[name] = {"rmse_ms": float(np.sqrt(np.mean(residual**2))),
                        "mae_ms": float(np.mean(np.abs(residual)))}
    return output


def run(archive, late_snapshot=None):
    cfg = json.loads(PROTOCOL.read_text())
    ref = json.loads(Path(cfg["reference"]).read_text())
    settings = json.loads(Path(ref["reference_protocol"]).read_text())
    fleet = json.loads(Path(settings["base_protocol"]).read_text())
    curve = json.loads(Path(settings["curve_protocol"]).read_text())
    start, validation, end = [datetime.fromisoformat(fleet[k])
                              for k in ("train_start", "validation_start", "validation_end")]
    left = (validation - start) // STEP
    cutoff = (datetime.fromisoformat(settings["fit_end_exclusive"]) - start) // STEP
    digest, turbines, delivery = load_delivery(archive, fleet, start, end)
    weather = shared_vendor_weather(delivery)
    actual = list(turbines.values())
    power = np.sum(actual, axis=0)
    state_rows = observed_state(archive, fleet, start, end, by_turbine=True)
    state = fleet_state(state_rows)
    extra = read_extra_weather(archive, start, end, ref["weather_columns"])
    grid = confirmed_grid(archive, fleet)
    early, early_digest = load_gfs(ref["public_gfs_snapshot"], grid, start, end)
    base, context = make_inputs(power, weather, extra[:, :2], settings)
    train = np.isfinite(base[:cutoff]).all(axis=1) & np.isfinite(power[:cutoff])
    capacity = float(np.nanmax(power[:cutoff]))
    state_input, early_features = model_inputs(context, extra, early, power, state, ref)
    state_input = fill_context(state_input, base, train, cutoff)

    state_curve, n = fit_curves(state_input, power, cutoff, left, len(power), [2], curve)
    state_tree = fit_tree(state_input, power, train, left, len(power), capacity, settings["tree"])
    previous = (state_curve[2] + state_tree) / 2
    turbines_x = [
        local_features(p, x, weather, state_input[:, 6:], base, cutoff, train, ref["state_windows"])
        for p, x in zip(actual, state_rows.transpose(1, 0, 2), strict=True)
    ]
    for features in turbines_x:
        if not np.isfinite(features[:cutoff][train]).all():
            raise ValueError("Local inputs reduced the common fleet training set")
    local_curve, bounded = per_turbine_curves(turbines_x, actual, power, cutoff, left, curve)
    local_tree = pooled_tree(
        turbines_x, actual, power, cutoff, left, train, capacity,
        dict(settings["tree"], min_child_samples=cfg["pooled_tree_min_child_samples"]),
    )
    forecasts = dict(previous_development_best=previous, local_curve=local_curve,
                     bounded_local_curve=bounded, bounded_local_curve_mix=(previous + bounded) / 2,
                     local_tree=local_tree, local_curve_mix=(previous + local_curve) / 2,
                     local_tree_mix=(previous + local_tree) / 2)
    hashes = {"12Z": early_digest}
    wind = None
    if late_snapshot:
        later, hashes["18Z"] = load_gfs(late_snapshot, grid, start, end, cycle=18)
        _, late_features = model_inputs(context, extra, later, power, state, ref)
        for cycle, inputs in (("12Z", early_features), ("18Z", late_features)):
            inputs = fill_context(inputs, base, train, cutoff)
            tree = fit_tree(inputs, power, train, left, len(power), capacity, settings["tree"])
            forecasts["weather_tree_" + cycle] = tree
            forecasts["weather_curve_mix_" + cycle] = (state_curve[2] + tree) / 2
        forecasts["late_weather_mix"] = (
            previous + forecasts["weather_curve_mix_18Z"]
        ) / 2
        wind = wind_errors(state, early, later, cutoff, left)
    if any(not np.array_equal(np.isfinite(values), np.isfinite(previous)) for values in forecasts.values()):
        raise RuntimeError("Model comparisons require the frozen validation coverage")
    report = score_fleet_policy_proxy(power, forecasts, left, validation, scale_end=cutoff)
    winner = max(report["models"], key=lambda name: (
        report["models"][name]["mean_daily_accuracy"],
        -report["models"][name]["raw_actual_metrics_mw"]["RMSE"],
    ))

    oracle, bounded_oracle = per_turbine_curves(local_oracle(turbines_x, state_rows, weather),
                                                actual, power, cutoff, left, curve)
    diagnostic = score_fleet_policy_proxy(
        power, {"previous_development_best": previous, "observed_local_wind_diagnostic": oracle,
                "bounded_observed_local_wind_diagnostic": bounded_oracle},
        left, validation, scale_end=cutoff,
    )
    return dict(experiment=cfg["experiment"], git_commit=check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                archive_sha256=digest, config_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
                weather_sha256=hashes, train_points=n, best_candidate=winner,
                validation_target_met=report["models"][winner]["mean_daily_accuracy"] >= cfg["target_mean_daily_proxy_accuracy"],
                validation=report, power_bands=power_bands(power[left:], forecasts, report["scale_kw"]),
                calibrated_wind_errors=wind, observed_wind_diagnostic=diagnostic,
                test_opened=False, GX_policy_accuracy=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--late-snapshot")
    args = parser.parse_args()
    print(json.dumps(run(args.archive, args.late_snapshot), ensure_ascii=False, indent=2, allow_nan=False))

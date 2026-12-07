"""Compare raw SCADA history windows for the fixed GFS 18Z LightGBM baseline."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time
from functools import partial
from pathlib import Path
from subprocess import check_output

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from scripts.run_fleet_d1_gfs_database import read_scada_matrix
from scripts.run_fleet_d1_gfs_turbines import score_period_d1, validate_turbine
from scripts.run_fleet_d1_wind_response import fit_weighted_tree
from scripts.run_fleet_day_ahead_curve import curve_inputs
from scripts.run_fleet_forecast_diagnostic import GX_RULE
from scripts.run_fleet_gfs_d1 import load_gfs
from windpower.data.scada_grid import STEP, STEP_MINUTES, STEPS_PER_DAY

PROTOCOL = Path("configs/fleet_d1_gfs_history_windows.json")


def daily_power_history(power, days, last_at):
    """One history row per target day, ending at the previous day's SCADA cutoff."""
    minute = last_at.hour * 60 + last_at.minute
    if minute % STEP_MINUTES or last_at.second or last_at.microsecond or last_at.tzinfo is not None:
        raise ValueError("Last SCADA time must be a local ten-minute timestamp")
    width = days * STEPS_PER_DAY
    first = (np.arange(len(power) // STEPS_PER_DAY) - 1) * STEPS_PER_DAY + minute // STEP_MINUTES - width + 1
    covered = first >= 0
    history = np.full((len(first), width), np.nan, dtype=power.dtype)
    history[covered] = sliding_window_view(power, width)[first[covered]]
    return history, covered


def design(base, history, positions, days):
    width = days * STEPS_PER_DAY
    matrix = np.empty((len(positions), base.shape[1] + width), dtype=base.dtype)
    matrix[:, :base.shape[1]] = base[positions]
    if width:
        matrix[:, base.shape[1]:] = history[positions // STEPS_PER_DAY, -width:]
    return matrix


def fit_turbine_windows(item, *, weather, cutoff, left, days, last_at, params):
    turbine, power = item
    working_power = power.astype(np.float32)
    base = curve_inputs(working_power, weather).astype(np.float32)
    history, calendar = daily_power_history(working_power, max(days), last_at)
    available = np.isfinite(base).all(axis=1) & np.repeat(calendar, STEPS_PER_DAY)
    fit_at = np.flatnonzero(available[:cutoff] & np.isfinite(power[:cutoff]))
    predict_at = left + np.flatnonzero(available[left:])
    y = power[fit_at]
    capacity = float(power[:cutoff][np.isfinite(power[:cutoff])].max())
    forecasts = {}
    for n in days:
        model = fit_weighted_tree(design(base, history, fit_at, n), y, capacity, params)
        prediction = np.full(len(power) - left, np.nan)
        for begin in range(0, len(predict_at), 7 * STEPS_PER_DAY):
            positions = predict_at[begin:begin + 7 * STEPS_PER_DAY]
            prediction[positions - left] = model.predict(design(base, history, positions, n),
                                                         num_threads=params["n_jobs"])
        if not np.array_equal(np.isfinite(prediction), available[left:]):
            raise ValueError(f"Prediction coverage differs for {turbine}, window {n}")
        forecasts[f"history_{n}d" if n else "one_point"] = prediction
        print(f"{turbine} history={n}d fit={len(fit_at)} forecasts={len(predict_at)}", file=sys.stderr, flush=True)
    return forecasts, len(fit_at), int(fit_at[0])


def run(workers=2, threads=4):
    protocol = json.loads(PROTOCOL.read_text())
    base_path = Path(protocol["base_protocol"])
    base = json.loads(base_path.read_text())
    scada_path, tree_path = (Path(base[key]) for key in ("scada_protocol", "tree_protocol"))
    cfg, tree = (json.loads(path.read_text()) for path in (scada_path, tree_path))
    start, fit_end, validation, test, end = (datetime.fromisoformat(base[key]) for key in (
        "data_start", "fit_end_exclusive", "validation_start", "test_start", "test_end_exclusive",
    ))
    cutoff, left, middle = ((value - start) // STEP for value in (fit_end, validation, test))
    obs, grid = read_scada_matrix(cfg, start, end, ("grid_active_power_kw",), all_partitions=True)
    weather, digest = load_gfs(base["gfs_snapshot"], grid, start, end, cycle=base["gfs_cycle_utc"], allow_missing=True)
    power = obs[:, :, 0]
    tree_settings = dict(tree["tree"], n_jobs=threads, force_col_wise=True)
    worker = partial(fit_turbine_windows, weather=weather, cutoff=cutoff, left=left, days=protocol["history_days"],
                     last_at=time.fromisoformat(protocol["last_scada_preceding_day"]), params=tree_settings)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fitted = dict(zip(cfg["turbines"], pool.map(worker, zip(cfg["turbines"], power.T, strict=True)), strict=True))

    forecasts = {turbine: result[0] for turbine, result in fitted.items()}
    period_scores, period_means, period_errors = {}, {}, {}
    for period, a, b, date in (("validation", left, middle, validation), ("test", middle, len(power), test)):
        predictions = {turbine: {name: values[a-left:b-left] for name, values in prediction.items()}
                       for turbine, prediction in forecasts.items()}
        reports = {turbine: validate_turbine(observed[a:b], predictions[turbine])
                   for turbine, observed in zip(cfg["turbines"], power.T, strict=True)}
        period_scores[period] = score_period_d1(power[:b], predictions, cutoff, a, date)
        period_errors[period] = reports
        period_means[period] = {
            name: {key: float(np.mean([r["models"][name]["errors_kw"][key] for r in reports.values()]))
                   for key in ("MAE", "RMSE", "Bias")}
            for name in next(iter(predictions.values()))
        }
    ranking = sorted(period_means["validation"], key=lambda name: (
        -period_scores["validation"]["turbine_equal_mean"][name]["mean_daily_accuracy"],
        period_means["validation"][name]["MAE"], list(period_means["validation"]).index(name),
    ))
    return dict(
        experiment=protocol["experiment"], git_commit=check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        config_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (PROTOCOL, base_path, scada_path, tree_path)},
        weather_sha256=digest, windows=protocol["history_days"], last_scada_preceding_day=protocol["last_scada_preceding_day"],
        tree_params=tree_settings, training_points={name: n for name, (_, n, _) in fitted.items()},
        first_training_target={name: (start + first * STEP).isoformat() for name, (_, _, first) in fitted.items()},
        validation_rank=ranking, official_site_accuracy=None, rule_version=GX_RULE,
        mean_per_turbine_errors_kw=period_means, per_turbine_errors=period_errors, guangxi_d1=period_scores,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", default=2, type=int, help="Turbines fitted concurrently")
    parser.add_argument("--threads", default=4, type=int, help="LightGBM threads per turbine")
    args = parser.parse_args()
    if min(args.workers, args.threads) < 1:
        parser.error("Worker and thread counts must be positive")
    print(json.dumps(run(args.workers, args.threads), ensure_ascii=False, indent=2, allow_nan=False))

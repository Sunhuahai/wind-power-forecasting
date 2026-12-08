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

import numpy as np

from windpower.data.scada_grid import STEP, STEPS_PER_DAY
from windpower.fleet.data import load_gfs, read_scada_matrix
from windpower.fleet.evaluation import GX_RULE, score_period_d1, validate_turbine
from windpower.fleet.features import curve_inputs, daily_power_history, design, feature_rows
from windpower.fleet.models import LightGBMFleetModel
from windpower.fleet.runners import source_commit

PROTOCOL = Path("configs/fleet_d1_gfs_history_windows.json")


def fit_turbine_windows(item, *, weather, cutoff, left, days, last_at, params):
    turbine, power = item
    working_power = power.astype(np.float32)
    base = curve_inputs(working_power, weather).astype(np.float32)
    history, calendar = daily_power_history(working_power, max(days), last_at)
    available = feature_rows(base) & np.repeat(calendar, STEPS_PER_DAY)
    fit_at = np.flatnonzero(available[:cutoff] & np.isfinite(power[:cutoff]))
    predict_at = left + np.flatnonzero(available[left:])
    y = power[fit_at]
    capacity = float(power[:cutoff][np.isfinite(power[:cutoff])].max())
    forecasts = {}
    for n in days:
        model = LightGBMFleetModel(params, capacity_kw=capacity, prediction_threads=params["n_jobs"])
        model.fit(design(base, history, fit_at, n), y)
        prediction = np.full(len(power) - left, np.nan)
        for begin in range(0, len(predict_at), 7 * STEPS_PER_DAY):
            positions = predict_at[begin:begin + 7 * STEPS_PER_DAY]
            prediction[positions - left] = model.predict(design(base, history, positions, n))
        if not np.array_equal(np.isfinite(prediction), available[left:]):
            raise ValueError(f"Prediction coverage differs for {turbine}, window {n}")
        forecasts[f"history_{n}d" if n else "one_point"] = prediction
        print(f"{turbine} history={n}d fit={len(fit_at)} forecasts={len(predict_at)}", file=sys.stderr, flush=True)
    return forecasts, len(fit_at), int(fit_at[0])


def run(workers=2, threads=4, *, unlock_test=False):
    protocol = json.loads(PROTOCOL.read_text())
    base_path = Path(protocol["base_protocol"])
    base = json.loads(base_path.read_text())
    scada_path, tree_path = (Path(base[key]) for key in ("scada_protocol", "tree_protocol"))
    cfg, tree = (json.loads(path.read_text()) for path in (scada_path, tree_path))
    start, fit_end, validation, test, end = (datetime.fromisoformat(base[key]) for key in (
        "data_start", "fit_end_exclusive", "validation_start", "test_start", "test_end_exclusive",
    ))
    cutoff, left, middle = ((value - start) // STEP for value in (fit_end, validation, test))
    read_end = end if unlock_test else test
    obs, grid = read_scada_matrix(cfg, start, read_end, ("grid_active_power_kw",), all_partitions=True)
    weather, digest = load_gfs(base["gfs_snapshot"], grid, start, read_end, cycle=base["gfs_cycle_utc"], allow_missing=True)
    power = obs[:, :, 0]
    tree_settings = dict(tree["tree"], n_jobs=threads, force_col_wise=True)
    worker = partial(fit_turbine_windows, weather=weather, cutoff=cutoff, left=left, days=protocol["history_days"],
                     last_at=time.fromisoformat(protocol["last_scada_preceding_day"]), params=tree_settings)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fitted = dict(zip(cfg["turbines"], pool.map(worker, zip(cfg["turbines"], power.T, strict=True)), strict=True))

    forecasts = {turbine: result[0] for turbine, result in fitted.items()}
    period_scores, period_means, period_errors = {}, {}, {}
    periods = [("validation", left, middle, validation)]
    if unlock_test:
        periods.append(("test", middle, len(power), test))
    for period, a, b, date in periods:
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
        experiment=protocol["experiment"], git_commit=source_commit(),
        config_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (PROTOCOL, base_path, scada_path, tree_path)},
        weather_sha256=digest, windows=protocol["history_days"], last_scada_preceding_day=protocol["last_scada_preceding_day"],
        tree_params=tree_settings, training_points={name: n for name, (_, n, _) in fitted.items()},
        first_training_target={name: (start + first * STEP).isoformat() for name, (_, _, first) in fitted.items()},
        validation_rank=ranking, official_site_accuracy=None, rule_version=GX_RULE,
        mean_per_turbine_errors_kw=period_means, per_turbine_errors=period_errors, guangxi_d1=period_scores,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", default=2, type=int, help="Turbines fitted concurrently")
    parser.add_argument("--threads", default=4, type=int, help="LightGBM threads per turbine")
    parser.add_argument("--unlock-test", action="store_true", help="Include the registered test period in the report")
    args = parser.parse_args()
    if min(args.workers, args.threads) < 1:
        parser.error("Worker and thread counts must be positive")
    print(json.dumps(run(args.workers, args.threads, unlock_test=args.unlock_test),
                     ensure_ascii=False, indent=2, allow_nan=False))

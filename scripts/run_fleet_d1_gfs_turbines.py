"""Read GFS and SCADA from PostgreSQL and predict each turbine separately."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path
from subprocess import check_output

import numpy as np

from scripts.import_fleet_gfs_d1 import HOUR, SITE_TZ, day_times
from scripts.run_fleet_d1_gfs_database import read_scada_matrix
from scripts.run_fleet_d1_wind_response import fit_tree
from scripts.run_fleet_day_ahead_curve import curve_inputs, fit_curves
from scripts.run_fleet_forecast_diagnostic import GX_RULE, score_native_d1_proxy
from scripts.run_fleet_gfs_d1 import load_gfs
from windpower.data.scada_grid import STEP, STEPS_PER_DAY
from windpower.evaluation.scada_scores import basic_metrics
from windpower.models.physics import PhysicsCurve

PROTOCOL = Path("configs/fleet_d1_gfs_turbines.json")
MODELS = ("weighted_curve", "physics_curve", "lightgbm")
DAY = timedelta(days=1)


def source_commit():
    marker = Path(__file__).resolve().parents[1] / "SOURCE_COMMIT"
    if marker.is_file():
        return marker.read_text().strip()
    return check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def fit_turbine(power, weather, cutoff, left, curve_settings, physics_settings, tree_settings, *, score_training=False):
    inputs = curve_inputs(power, weather)
    train = np.isfinite(inputs[:cutoff]).all(axis=1) & np.isfinite(power[:cutoff])
    scale = float(np.max(power[:cutoff][train], initial=0))
    if scale <= 0:
        raise ValueError("Each turbine needs positive power in its training data")
    weighted_curve = np.full(len(power) - left, np.nan)
    lightgbm = np.full_like(weighted_curve, np.nan)
    if np.isfinite(inputs[left:]).all(axis=1).any():
        weighted, _ = fit_curves(inputs, power, cutoff, left, len(power), [2], curve_settings,
                                 include_training=score_training)
        weighted_curve = weighted[2][left:] if score_training else weighted[2]
        predict_start = 0 if score_training else left
        training_power = power[:cutoff]
        capacity = float(training_power[np.isfinite(training_power)].max())
        tree = fit_tree(inputs, power, train, predict_start, len(power), capacity, tree_settings)
        lightgbm = tree[left-predict_start:]
        if not np.array_equal(np.isfinite(lightgbm), np.isfinite(weighted_curve)):
            raise ValueError("LightGBM and the weighted curve must predict the same targets")
    elif score_training:
        raise ValueError("No usable forecast inputs to evaluate the fitted weighted curve")
    actual = power[:cutoff][train] / scale
    physical = PhysicsCurve.fit(inputs[:cutoff, 0][train], actual, physics_settings,
                                allow_negative_labels=True)
    forecast_speed = inputs[left:, 0]
    good_wind = np.isfinite(forecast_speed)
    curve = np.full(len(forecast_speed), np.nan)
    curve[good_wind] = scale * physical.predict(forecast_speed[good_wind])
    fit = {
        "training_points": int(train.sum()), "training_max_kw": scale,
        **physical.parameters(), "plateau_kw": physical.plateau * scale,
    }
    if score_training:
        fit["training_errors_kw"] = {
            "weighted_curve": basic_metrics(power[:cutoff][train], weighted[2][:cutoff][train]),
            "physics_curve": basic_metrics(power[:cutoff][train], scale * physical.predict(inputs[:cutoff, 0][train])),
            "lightgbm": basic_metrics(power[:cutoff][train], tree[:cutoff][train]),
        }
    return {"weighted_curve": weighted_curve, "physics_curve": curve, "lightgbm": lightgbm}, fit


def validate_turbine(actual, predictions):
    paired = np.isfinite(actual)
    for values in predictions.values():
        paired &= np.isfinite(values)
    if not paired.any():
        raise ValueError("No common validation points for turbine")
    return dict(
        expected_points=len(actual), actual_points=int(np.isfinite(actual).sum()),
        paired_points=int(paired.sum()), complete_paired_days=int(paired.reshape(-1, STEPS_PER_DAY).all(axis=1).sum()),
        models={name: dict(
            predicted_points=int(np.isfinite(values).sum()),
            errors_kw=basic_metrics(actual[paired], values[paired]),
        ) for name, values in predictions.items()},
    )


def score_period_d1(power, forecasts, cutoff, left, start):
    """Score each turbine and the sum of the already predicted turbine outputs."""
    models = tuple(next(iter(forecasts.values())))
    per_turbine = {
        turbine: score_native_d1_proxy(actual, predictions, left, start, scale_end=cutoff, diagnostics=False)
        for actual, (turbine, predictions) in zip(power.T, forecasts.items(), strict=True)
    }
    aggregate = {model: np.sum([predictions[model] for predictions in forecasts.values()], axis=0)
                 for model in models}
    fleet = score_native_d1_proxy(power.sum(axis=1), aggregate, left, start, scale_end=cutoff, diagnostics=False)
    available = [result for result in per_turbine.values() if result["complete_days"]]
    means = {name: {
        key: float(np.mean([r["models"][name][key] for r in available])) if available else None
        for key in ("mean_daily_accuracy", "pass_share")
    } for name in models}
    return dict(per_turbine=per_turbine, ten_turbine_sum=fleet, turbine_equal_mean=means,
                turbines_with_scored_days=len(available))


def run(target_day=None):
    protocol = json.loads(PROTOCOL.read_text())
    paths = tuple(Path(protocol[key + "_protocol"]) for key in ("scada", "curve", "physics", "tree"))
    cfg, curve_settings, physics_settings, tree_settings = (json.loads(path.read_text()) for path in paths)
    start, fit_end, validation, test, end = (datetime.combine(date.fromisoformat(protocol[key]), time()) for key in (
        "data_start", "fit_end_exclusive", "validation_start", "test_start", "test_end_exclusive",
    ))
    if not start < fit_end <= validation - DAY < test - DAY < end - DAY:
        raise ValueError("Expected chronological training, validation and test dates with a fit gap")
    cutoff = (fit_end - start) // STEP
    cycle = protocol["gfs_cycle_utc"]
    observed_before = None
    if target_day is not None:
        target = datetime.combine(target_day, time())
        if not validation <= target < end:
            raise ValueError(f"Target day must be within {validation.date()} to {(end-DAY).date()}")
        validation, end = target, target + DAY
        # Read only observations available by the previous day's forecast cutoff.
        _, _, issue_cutoff = day_times(target_day, cycle)
        observed_before = issue_cutoff.astimezone(SITE_TZ).replace(tzinfo=None)

    left = (validation - start) // STEP
    data, grid = read_scada_matrix(cfg, start, end, ("grid_active_power_kw",),
                                   observed_before=observed_before, all_partitions=True)
    snapshot = protocol["gfs_snapshot"]
    weather, weather_hash = load_gfs(snapshot, grid, start, end, cycle=cycle, allow_missing=True)
    split = (test - validation) // STEP
    forecasts, reports = {}, {}
    for turbine, power in zip(cfg["turbines"], data[:, :, 0].T, strict=True):
        try:
            predicted, fitted = fit_turbine(power, weather, cutoff, left, curve_settings, physics_settings["physics"],
                                            tree_settings["tree"], score_training=target_day is None)
            if target_day is None:
                reports[turbine] = dict(**fitted, validation=validate_turbine(
                    power[left:left+split], {name: values[:split] for name, values in predicted.items()}
                ), test=validate_turbine(
                    power[left+split:], {name: values[split:] for name, values in predicted.items()}
                ))
        except ValueError as error:
            raise ValueError(f"{turbine}: {error}") from error
        forecasts[turbine] = predicted
    if target_day is not None:
        return forecasts

    power = data[:, :, 0]
    policy_periods = {}
    for period, begin, stop, start_date in (
        ("validation", left, left+split, validation), ("test", left+split, len(power), test),
    ):
        predictions = {turbine: {name: values[begin-left:stop-left] for name, values in prediction.items()}
                       for turbine, prediction in forecasts.items()}
        policy_periods[period] = score_period_d1(power[:stop], predictions, cutoff, begin, start_date)
    guangxi_d1 = dict(
        rule_version=GX_RULE, scope="native_10m_research_proxy", official_site_accuracy=None,
        turbine_scale_source="training_max_turbine_net_power",
        fleet_scale_source="training_max_simultaneous_ten_turbine_net_power",
        **policy_periods,
    )
    means = {}
    for period in ("train", "validation", "test"):
        errors = [report["training_errors_kw"] if period == "train" else
                  {name: model["errors_kw"] for name, model in report[period]["models"].items()}
                  for report in reports.values()]
        means[period] = {name: {
            metric: float(np.mean([row[name][metric] for row in errors])) for metric in ("MAE", "RMSE", "Bias")
        } for name in MODELS}
    unavailable_hours = np.flatnonzero(~np.isfinite(weather).all(axis=1))
    return dict(
        experiment=protocol["experiment"], git_commit=source_commit(),
        config_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in (PROTOCOL, *paths)},
        archive_sha256=cfg["archive_sha256"], gfs_snapshot=snapshot, gfs_cycle_utc=cycle, weather_sha256=weather_hash,
        data_start=start.isoformat(), fit_end_exclusive=fit_end.isoformat(), validation_start=validation.isoformat(),
        test_start=test.isoformat(), test_end_exclusive=end.isoformat(), timezone=SITE_TZ.key,
        unavailable_gfs_hours=[(start + int(hour)*HOUR).isoformat() for hour in unavailable_hours], per_turbine=reports,
        mean_per_turbine_errors_kw=means, guangxi_d1=guangxi_d1,
    )


def write_forecasts(target_day, forecasts, model, stream):
    midnight = datetime.combine(target_day, time())
    writer = csv.writer(stream)
    writer.writerow(("turbine", "valid_at", "prediction_kw", "model"))
    for turbine, predictions in forecasts.items():
        for point, value in enumerate(predictions[model]):
            writer.writerow((turbine, (midnight + point * STEP).isoformat(),
                             f"{value:.6f}" if np.isfinite(value) else "", model))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-day", type=date.fromisoformat, help="Output this validation or test day's forecasts as CSV")
    parser.add_argument("--model", choices=MODELS, default="weighted_curve", help="Model used for CSV forecasts")
    args = parser.parse_args()
    result = run(args.target_day)
    if args.target_day is None:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        write_forecasts(args.target_day, result, args.model, sys.stdout)


if __name__ == "__main__":
    main()

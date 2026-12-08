"""Read GFS and SCADA from PostgreSQL and predict each turbine separately."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import date, datetime, time
from pathlib import Path

import numpy as np

from windpower.data.scada_grid import STEP
from windpower.fleet.data import DAY, HOUR, SITE_TZ, day_times, load_gfs, read_scada_matrix
from windpower.fleet.evaluation import GX_RULE, score_period_d1, validate_turbine
from windpower.fleet.models import MODELS, fit_turbine
from windpower.fleet.runners import source_commit

PROTOCOL = Path("configs/fleet_d1_gfs_turbines.json")


def run(target_day=None, *, unlock_test=False):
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
    scada_cutoff = None
    if target_day is not None:
        target = datetime.combine(target_day, time())
        if not validation <= target < end:
            raise ValueError(f"Target day must be within {validation.date()} to {(end-DAY).date()}")
        validation, end = target, target + DAY
        # Read only observations available by the previous day's forecast cutoff.
        _, _, issue_cutoff = day_times(target_day, cycle)
        scada_cutoff = issue_cutoff.astimezone(SITE_TZ).replace(tzinfo=None)

    left = (validation - start) // STEP
    read_end = end if unlock_test or target_day is not None else test
    data, grid = read_scada_matrix(cfg, start, read_end, ("grid_active_power_kw",),
                                   scada_cutoff=scada_cutoff, all_partitions=True)
    snapshot = protocol["gfs_snapshot"]
    weather, weather_hash = load_gfs(snapshot, grid, start, read_end, cycle=cycle, allow_missing=True)
    split = (test - validation) // STEP
    periods = [("validation", left, left + split, validation)]
    if unlock_test:
        periods.append(("test", left + split, len(data), test))
    forecasts, reports = {}, {}
    for turbine, power in zip(cfg["turbines"], data[:, :, 0].T, strict=True):
        try:
            predicted, fitted = fit_turbine(power, weather, cutoff, left, curve_settings, physics_settings["physics"],
                                            tree_settings["tree"], score_training=target_day is None)
            if target_day is None:
                reports[turbine] = dict(**fitted, **{
                    period: validate_turbine(
                        power[begin:stop], {name: values[begin-left:stop-left] for name, values in predicted.items()},
                    )
                    for period, begin, stop, _ in periods
                })
        except ValueError as error:
            raise ValueError(f"{turbine}: {error}") from error
        forecasts[turbine] = predicted
    if target_day is not None:
        return forecasts

    power = data[:, :, 0]
    policy_periods = {}
    for period, begin, stop, start_date in periods:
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
    for period in ("train", *policy_periods):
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
    parser.add_argument("--unlock-test", action="store_true", help="Include the registered test period in the report")
    args = parser.parse_args()
    result = run(args.target_day, unlock_test=args.unlock_test)
    if args.target_day is None:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        write_forecasts(args.target_day, result, args.model, sys.stdout)

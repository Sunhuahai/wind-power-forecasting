"""Compare public GFS and delivered weather on the registered common ten-turbine grid."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from subprocess import check_output

import numpy as np
import polars as pl

from scripts.import_fleet_gfs_d1 import HOUR, confirmed_grid, day_times, local_database, read_rows, snapshot_key
from scripts.run_fleet_day_ahead_curve import curve_inputs, fit_curves, power_bands
from scripts.run_fleet_forecast_diagnostic import load_delivery, score, score_fleet_policy_proxy
from windpower.data.scada_grid import STEP, STEPS_PER_DAY
from windpower.evaluation.paired import paired_comparison

PROTOCOL = Path("configs/fleet_gfs_d1.json")


def load_gfs(snapshot, grid, start, end, *, cycle=12, allow_missing=False):
    left = day_times(start.date())[1]
    right = day_times(end.date())[1]
    with local_database().connect() as conn, conn.connection.cursor() as cursor:
        rows = read_rows(cursor, snapshot_key(snapshot, cycle), grid, left, right)
    expected = [left + i * HOUR for i in range((end - start) // HOUR)]
    if not allow_missing and [row[4] for row in rows] != expected:
        raise ValueError(f"Snapshot is incomplete: have {len(rows)} of {len(expected)} hours")
    weather = np.full((len(expected), 2), np.nan)
    for row in rows:
        hour, remainder = divmod(row[4] - left, HOUR)
        issued, valid_start, cutoff = day_times((start + hour * HOUR).date(), cycle)
        if remainder or not 0 <= hour < len(expected) or row[3] != issued or (
            row[4] != valid_start + (hour % 24) * HOUR or row[5] < issued
        ):
            raise ValueError(f"Invalid archive visibility at hour {hour}")
        if row[5] > cutoff:
            if allow_missing:
                continue
            raise ValueError(f"Archive timestamp after cutoff at hour {hour}")
        u, v = row[-2:]
        if not np.isfinite([u, v]).all():
            raise ValueError("The archive snapshot has non-finite winds")
        weather[hour] = np.hypot(u, v), np.degrees(np.arctan2(-u, -v)) % 360
    digest = hashlib.sha256(json.dumps(rows, default=str, separators=(",", ":")).encode()).hexdigest()
    return weather, digest


def shared_vendor_weather(weather):
    first, *remaining = weather.values()
    if any(not np.array_equal(first, series, equal_nan=True) for series in remaining):
        raise ValueError("The registered delivered-weather baseline requires shared weather")
    return first


def compare_raw_errors(actual, predictions, validation, settings, comparisons=(
    ("ridge_gfs", "ridge_delivered"), ("curve_gfs", "curve_delivered"),
    ("ridge_gfs", "ridge_history"),
)):
    paired = np.isfinite(actual)
    for values in predictions.values():
        paired &= np.isfinite(values)
    target_days = np.repeat(
        np.datetime64(validation.date()) + np.arange(len(actual) // STEPS_PER_DAY), STEPS_PER_DAY
    )
    frame = pl.DataFrame({
        "origin": target_days[paired].tolist(),
        "actual": actual[paired] / 1000,
        **{name: values[paired] / 1000 for name, values in predictions.items()},
    }, schema_overrides={"origin": pl.Date})
    return [paired_comparison(
        frame, candidate, baseline, replicates=settings["replicates"],
        block_days=settings["calendar_block_days"], seed=settings["seed"],
    ) for candidate, baseline in comparisons]


def run(archive, snapshot):
    protocol = json.loads(PROTOCOL.read_text())
    cfg_path = Path(protocol["base_protocol"])
    cfg = json.loads(cfg_path.read_text())
    curve_path = Path(protocol["curve_protocol"])
    curve = json.loads(curve_path.read_text())
    start, validation, end = (datetime.fromisoformat(cfg[key])
                              for key in ("train_start", "validation_start", "validation_end"))
    fit_stop = (datetime.fromisoformat(protocol["fit_end_exclusive"]) - start) // STEP
    split = (validation - start) // STEP
    grid = confirmed_grid(archive, cfg)
    gfs, weather_digest = load_gfs(snapshot, grid, start, end)
    archive_digest, power_by_turbine, delivered_weather = load_delivery(archive, cfg, start, end)
    vendor = shared_vendor_weather(delivered_weather)
    common = np.isfinite(vendor).all(axis=1) & np.isfinite(gfs).all(axis=1)
    source_weather = {
        "delivered": np.where(common[:, None], vendor, np.nan),
        "gfs": np.where(common[:, None], gfs, np.nan),
    }
    predictions = {}
    turbine_samples = {}
    for turbine, power in power_by_turbine.items():
        delivered_report, delivered = score(power, source_weather["delivered"], split, fit_stop=fit_stop)
        public_report, public = score(power, source_weather["gfs"], split, fit_stop=fit_stop)
        if delivered_report["train_points"] != public_report["train_points"] or not np.array_equal(
            delivered["history"], public["history"], equal_nan=True
        ):
            raise ValueError("The history-only fit differs between weather sources")
        turbine_samples[turbine] = {
            key: delivered_report[key] for key in ("train_points", "validation_points")
        }
        for name, prediction in (
            ("ridge_history", delivered["history"]),
            ("ridge_delivered", delivered["history_forecast"]),
            ("ridge_gfs", public["history_forecast"]),
        ):
            predictions.setdefault(name, []).append(prediction)
    predictions = {name: np.sum(series, axis=0) for name, series in predictions.items()}
    total = np.sum(list(power_by_turbine.values()), axis=0)
    exponent = protocol["curve_exponent"]
    fit_points = {}
    for source, weather in source_weather.items():
        curve_predictions, fit_points[source] = fit_curves(
            curve_inputs(total, weather), total, fit_stop, split, len(total), [exponent], curve
        )
        predictions["curve_" + source] = curve_predictions[exponent]
    if len(set(fit_points.values())) != 1:
        raise ValueError("The curve fits used different training samples")
    report = score_fleet_policy_proxy(total, predictions, split, validation, scale_end=fit_stop)
    if not report["complete_days"]:
        raise ValueError("No complete common validation day")
    return {
        "experiment": protocol["experiment"],
        "git_commit": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "input_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in (PROTOCOL, cfg_path, curve_path)},
        "archive_sha256": archive_digest,
        "nwp_snapshot": snapshot,
        "database_weather_sha256": weather_digest,
        "weather": {"source": protocol["source"], "grid_cells": 1, "gfs_hours": len(gfs),
                    "common_weather_hours": int(common.sum()),
                    "missing_delivered_hours": int((~np.isfinite(vendor).all(axis=1)).sum()),
                    "public_archive_availability_verified": True, "field_receipt_verified": False},
        "split": {key: cfg[key] for key in ("train_start", "validation_start", "validation_end")},
        "fit_end_exclusive": protocol["fit_end_exclusive"],
        "weighted_curve_exponent": exponent,
        "weighted_curve_train_points": fit_points,
        "turbine_samples": turbine_samples,
        "GX_day_ahead_proxy": report,
        "validation_power_bands": power_bands(total[split:], predictions, report["scale_kw"]),
        "paired_raw_error_differences_mw": compare_raw_errors(
            total[split:], predictions, validation, curve["uncertainty"]
        ),
        "GX_policy_accuracy": None,
        "GX_ultra_short_policy_accuracy": None,
        "test_opened": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--snapshot", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.archive, args.snapshot), ensure_ascii=False, indent=2, allow_nan=False))

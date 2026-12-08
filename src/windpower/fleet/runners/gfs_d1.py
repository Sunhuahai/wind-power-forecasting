"""Compare public GFS and delivered weather on the registered common ten-turbine grid."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from subprocess import check_output

import numpy as np

from windpower.data.scada_grid import STEP
from windpower.fleet.data import confirmed_grid, load_delivery, load_gfs, shared_vendor_weather
from windpower.fleet.evaluation import compare_raw_errors, power_bands, score_fleet_policy_proxy
from windpower.fleet.features import curve_inputs
from windpower.fleet.models import fit_curves, score

PROTOCOL = Path("configs/fleet_gfs_d1.json")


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--snapshot", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.archive, args.snapshot), ensure_ascii=False, indent=2, allow_nan=False))

"""Compare four weather inputs for independent per-turbine fits in the research DB."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from subprocess import check_output

import numpy as np

from windpower.data.scada_grid import STEP, STEPS_PER_DAY
from windpower.fleet.data import gfs_archived_counts, load_gfs, load_ifs, read_research_data
from windpower.fleet.evaluation import coverage, validate_turbine
from windpower.fleet.features import STEPS_PER_HOUR, curve_inputs, wind_features
from windpower.fleet.models import fit_curves

PROTOCOL = Path("configs/fleet_d1_multisource.json")
CANDIDATES = ("gfs18", "gfs12_and_18", "gfs_and_ifs", "all_four")


def fit_common(power, early, late, ifs, field, cutoff, left, curve):
    base = curve_inputs(power, late)
    panels = [base, wind_features(early), wind_features(ifs), wind_features(field)]
    complete = np.isfinite(np.column_stack(panels)).all(axis=1)
    predictions, counts = {}, set()
    for width, candidate in enumerate(CANDIDATES, 1):
        inputs = np.column_stack(panels[:width])
        inputs[~complete] = np.nan
        forecast, n = fit_curves(inputs, power, cutoff, left, len(power), [2], curve)
        predictions[candidate] = forecast[2]
        counts.add(n)
    if counts != {int((complete[:cutoff] & np.isfinite(power[:cutoff])).sum())}:
        raise RuntimeError("Weather comparisons must share their training targets")
    return predictions, counts.pop()


def run(*, unlock_test=False):
    protocol = json.loads(PROTOCOL.read_text())
    cfg = json.loads(Path(protocol["scada_protocol"]).read_text())
    curve = json.loads(Path(protocol["curve_protocol"]).read_text())
    start, fit_end, develop, dev_end, late_start, end = (datetime.fromisoformat(protocol[key]) for key in
        ("start", "fit_end_exclusive", "development_start", "development_end_exclusive", "late_start", "end_exclusive"))
    if not start < fit_end <= develop < dev_end <= late_start < end:
        raise ValueError("Expected chronological training, development and later dates")
    cutoff, left, right, middle = ((d - start) // STEP for d in (fit_end, develop, dev_end, late_start))
    read_end = end if unlock_test else dev_end
    power, field, grid = read_research_data(cfg, start, read_end)
    snapshot = protocol["gfs_snapshot"]
    gfs12, sha12 = load_gfs(snapshot, grid, start, read_end, cycle=12, allow_missing=True)
    gfs18, sha18 = load_gfs(snapshot, grid, start, read_end, cycle=18, allow_missing=True)
    ifs, sha_ifs = load_ifs(start, read_end, allow_missing=True)
    archived = gfs_archived_counts(snapshot, grid, start, read_end, (12, 18))
    available = {
        "gfs12": dict(**coverage(gfs12, start), **archived[12]),
        "gfs18": dict(**coverage(gfs18, start), **archived[18]),
        "ifs": coverage(ifs, start),
        "field": {t: coverage(x, start) for t, x in zip(cfg["turbines"], field, strict=True)},
    }
    counts, development, later = {}, {}, {}
    periods = [("development", left, right, development)]
    if unlock_test:
        periods.append(("later", middle, power.shape[1], later))
    example = {}
    for name, actual, delivered in zip(cfg["turbines"], power, field, strict=True):
        prediction, counts[name] = fit_common(actual, gfs12, gfs18, ifs, delivered, cutoff, left, curve)
        for _, a, b, results in periods:
            results[name] = validate_turbine(actual[a:b], {
                model: values[a-left:b-left] for model, values in prediction.items()
            })
        if name == "F01":
            pos = (datetime(2025, 7, 2) - start) // STEP
            hour = pos // STEPS_PER_HOUR
            from_hours = {"gfs12_ms": gfs12, "gfs18_ms": gfs18, "ifs_ms": ifs, "field_ms": delivered}
            fields = {key: array[hour:hour+24, 0] for key, array in from_hours.items()}
            fields["actual_kw"] = actual[pos:pos+STEPS_PER_DAY].reshape(24, -1).mean(axis=1)
            for model, values in prediction.items():
                fields[model + "_kw"] = values[pos-left:pos-left+STEPS_PER_DAY].reshape(24, -1).mean(axis=1)
            example = {key: [float(x) if np.isfinite(x) else None for x in v] for key, v in fields.items()}
    means = {name: {model: {metric: float(np.mean([r["models"][model]["errors_kw"][metric]
                  for r in results.values()])) for metric in ("MAE", "RMSE", "Bias")}
                  for model in CANDIDATES} for name, _, _, results in periods}
    return dict(experiment=protocol["experiment"], git_commit=check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                gfs_snapshot=snapshot, archive_sha256=cfg["archive_sha256"], weather_coverage=available,
                weather_sha256=dict(gfs12=sha12, gfs18=sha18, ifs=sha_ifs), train_points=counts,
                **{name: results for name, _, _, results in periods}, means_kw=means, example_f01_hourly=example,
                ifs_field_historical_receipt_verified=False, protocol=protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unlock-test", action="store_true", help="Include the registered later period")
    args = parser.parse_args()
    print(json.dumps(run(unlock_test=args.unlock_test), ensure_ascii=False, indent=2, allow_nan=False))

"""Compare four weather inputs for independent per-turbine fits in the research DB."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from subprocess import check_output

import numpy as np

from scripts.import_fleet_field_weather import TABLE as FIELD_TABLE
from scripts.import_fleet_gfs_d1 import HOUR, SITE_TZ, day_times, local_database, snapshot_key
from scripts.import_fleet_ifs_d1 import load_ifs
from scripts.run_fleet_d1_gfs_turbines import validate_turbine
from scripts.run_fleet_day_ahead_curve import curve_inputs, fit_curves
from scripts.run_fleet_forecast_diagnostic import STEPS_PER_HOUR
from scripts.run_fleet_gfs_d1 import load_gfs
from windpower.data.scada_grid import STEP, STEPS_PER_DAY

PROTOCOL = Path("configs/fleet_d1_multisource.json")
CANDIDATES = ("gfs18", "gfs12_and_18", "gfs_and_ifs", "all_four")


def read_research_data(cfg, start, end):
    keys = {name: i for i, name in enumerate(cfg["turbines"])}
    digest = cfg["archive_sha256"]
    power = np.full((len(keys), (end - start) // STEP), np.nan)
    field = np.full((len(keys), (end - start) // HOUR, 4), np.nan)
    with local_database().connect() as conn, conn.connection.driver_connection.cursor() as cursor:
        cursor.execute("SET TRANSACTION READ ONLY")
        grid = cursor.execute(
            "SELECT grid_lat, grid_lon FROM research_scada.fleet_deliveries WHERE archive_sha256=%s", (digest,),
        ).fetchone()
        if grid is None:
            raise ValueError("The SCADA delivery must be imported")
        cursor.execute("""
            SELECT f.turbine, s.observed_at, min(s.grid_active_power_kw),
                   count(DISTINCT s.grid_active_power_kw)
            FROM research_scada.fleet_files f
            JOIN research_scada.fleet_scada_10m s USING (file_id)
            WHERE f.archive_sha256=%s AND s.observed_at >= %s AND s.observed_at < %s
            GROUP BY f.turbine, s.observed_at
        """, (digest, start, end))
        for name, when, value, versions in cursor:
            pos, remainder = divmod(when - start, STEP)
            if remainder or versions > 1:
                raise ValueError("Invalid grid or conflicting SCADA revision")
            power[keys[name], pos] = value
        cursor.execute(f"""
            SELECT turbine, valid_at, winds FROM {FIELD_TABLE}
            WHERE archive_sha256=%s AND valid_at >= %s AND valid_at < %s
        """, (digest, start, end))
        for name, when, winds in cursor:
            pos, remainder = divmod(when - start, HOUR)
            if remainder:
                raise ValueError("Delivered weather is not on the hourly grid")
            field[keys[name], pos] = winds
    return power, field, grid


def wind_features(hourly):
    """Use each height's speed and its two direction components."""
    components = []
    for speed, direction in zip(hourly[:, ::2].T, hourly[:, 1::2].T, strict=True):
        angle = np.deg2rad(direction)
        components.extend((speed, speed*np.sin(angle), speed*np.cos(angle)))
    return np.repeat(np.column_stack(components), STEPS_PER_HOUR, axis=0)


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


def coverage(hourly, start):
    present = np.flatnonzero(np.isfinite(hourly).all(axis=1))
    days = np.isfinite(hourly).all(axis=1).reshape(-1, 24).all(axis=1)
    return dict(usable_hours=int(len(present)), full_target_days=int(days.sum()),
                first=(start + int(present[0])*HOUR).isoformat() if len(present) else None,
                last=(start + int(present[-1])*HOUR).isoformat() if len(present) else None)


def gfs_archived_counts(snapshot, grid, start, end, cycles):
    _, begin, _ = day_times(start.date())
    _, stop, _ = day_times(end.date())
    with local_database().connect() as conn, conn.connection.driver_connection.cursor() as cursor:
        counts = {}
        for cycle in cycles:
            archived, late = cursor.execute("""
                SELECT count(*), count(*) FILTER (
                    WHERE public_at > (
                      ((valid_at AT TIME ZONE %s)::date - 1) + time '08:45'
                    ) AT TIME ZONE %s
                )
                FROM research_nwp.fleet_gfs_d1
                WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s AND valid_at >= %s AND valid_at < %s
            """, (SITE_TZ.key, SITE_TZ.key, snapshot_key(snapshot, cycle), *grid, begin, stop)).fetchone()
            counts[cycle] = dict(archived_hours=archived, archive_after_cutoff_hours=late)
    return counts


def run():
    protocol = json.loads(PROTOCOL.read_text())
    cfg = json.loads(Path(protocol["scada_protocol"]).read_text())
    curve = json.loads(Path(protocol["curve_protocol"]).read_text())
    start, fit_end, develop, dev_end, late_start, end = (datetime.fromisoformat(protocol[key]) for key in
        ("start", "fit_end_exclusive", "development_start", "development_end_exclusive", "late_start", "end_exclusive"))
    if not start < fit_end <= develop < dev_end <= late_start < end:
        raise ValueError("Expected chronological training, development and later dates")
    cutoff, left, right, middle = ((d - start) // STEP for d in (fit_end, develop, dev_end, late_start))
    power, field, grid = read_research_data(cfg, start, end)
    snapshot = protocol["gfs_snapshot"]
    gfs12, sha12 = load_gfs(snapshot, grid, start, end, cycle=12, allow_missing=True)
    gfs18, sha18 = load_gfs(snapshot, grid, start, end, cycle=18, allow_missing=True)
    ifs, sha_ifs = load_ifs(start, end, allow_missing=True)
    archived = gfs_archived_counts(snapshot, grid, start, end, (12, 18))
    available = {
        "gfs12": dict(**coverage(gfs12, start), **archived[12]),
        "gfs18": dict(**coverage(gfs18, start), **archived[18]),
        "ifs": coverage(ifs, start),
        "field": {t: coverage(x, start) for t, x in zip(cfg["turbines"], field, strict=True)},
    }
    counts, development, later = {}, {}, {}
    example = {}
    for name, actual, delivered in zip(cfg["turbines"], power, field, strict=True):
        prediction, counts[name] = fit_common(actual, gfs12, gfs18, ifs, delivered, cutoff, left, curve)
        for a, b, results in ((left, right, development), (middle, len(actual), later)):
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
                  for model in CANDIDATES} for name, results in (("development", development), ("later", later))}
    return dict(experiment=protocol["experiment"], git_commit=check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                gfs_snapshot=snapshot, archive_sha256=cfg["archive_sha256"], weather_coverage=available,
                weather_sha256=dict(gfs12=sha12, gfs18=sha18, ifs=sha_ifs), train_points=counts,
                development=development, later=later, means_kw=means, example_f01_hourly=example,
                ifs_field_historical_receipt_verified=False, protocol=protocol)


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False))

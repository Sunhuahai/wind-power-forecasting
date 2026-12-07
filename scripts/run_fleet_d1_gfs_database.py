"""Validate next-day ten-turbine power forecasts using PostgreSQL inputs."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from subprocess import check_output

import numpy as np

from scripts.import_fleet_gfs_d1 import local_database
from scripts.import_fleet_scada import SCADA_COLUMNS
from scripts.run_fleet_d1_accuracy80 import fill_context, fleet_state, prior_state
from scripts.run_fleet_d1_wind_response import fit_tree
from scripts.run_fleet_day_ahead_curve import compare_days, curve_inputs, fit_curves, power_bands
from scripts.run_fleet_forecast_diagnostic import score_fleet_policy_proxy
from scripts.run_fleet_gfs_d1 import load_gfs
from windpower.data.scada_grid import STEP

PROTOCOL = Path("configs/fleet_d1_gfs_database.json")


def read_scada_matrix(cfg, start, end, fields, *, observed_before=None, all_partitions=False):
    archive = cfg["archive_sha256"]
    partition = cfg["partition"]
    turbines = {turbine: i for i, turbine in enumerate(cfg["turbines"])}
    if not fields or not set(fields) <= set(SCADA_COLUMNS):
        raise ValueError("Expected registered SCADA fields")
    observations = np.full(((end - start) // STEP, len(turbines), len(fields)), np.nan)
    with local_database().connect() as conn, conn.connection.driver_connection.cursor() as cursor:
        cursor.execute("SET TRANSACTION READ ONLY")
        grid = cursor.execute(
            "SELECT grid_lat, grid_lon FROM research_scada.fleet_deliveries WHERE archive_sha256 = %s",
            (archive,),
        ).fetchone()
        if grid is None:
            raise ValueError("The registered SCADA delivery must be imported before prediction")
        seen = set()
        partition_clause = "" if all_partitions else "AND f.partition_name = %s"
        params = (archive,) if all_partitions else (archive, partition)
        cursor.execute(
            "SELECT DISTINCT f.turbine, s.observed_at, " + ", ".join(fields) + f"""
            FROM research_scada.fleet_files f
            JOIN research_scada.fleet_scada_10m s USING (file_id)
            WHERE f.archive_sha256 = %s {partition_clause}
              AND s.observed_at >= %s AND s.observed_at < %s
            ORDER BY f.turbine, s.observed_at
            """, (*params, start, min(end, observed_before or end)),
        )
        previous = None
        for turbine, timestamp, *row in cursor:
            index, offset = divmod(timestamp - start, STEP)
            if offset or turbine not in turbines:
                raise ValueError("SCADA row is outside the registered turbine or time grid")
            if previous == (turbine, timestamp):
                raise ValueError(f"Conflicting SCADA revisions for {turbine} at {timestamp}")
            previous = (turbine, timestamp)
            observations[index, turbines[turbine]] = row
            seen.add(turbine)
    if seen != turbines.keys():
        raise ValueError("SCADA query did not return all registered turbines")
    return observations, grid


def read_scada(cfg, start, end):
    observations, grid = read_scada_matrix(cfg, start, end, SCADA_COLUMNS)
    # Match the original per-turbine reduction order for exact source parity.
    power = np.sum(np.ascontiguousarray(observations[:, :, 0].T), axis=0)
    state = np.ascontiguousarray(observations[:, :, 1:])
    state[state < 0] = np.nan
    durations = state[:, :, 1:]
    np.greater(durations, 0, out=durations, where=np.isfinite(durations))
    return power, fleet_state(state), grid


def run():
    protocol = json.loads(PROTOCOL.read_text())
    paths = {key: Path(protocol[key + "_protocol"]) for key in ("scada", "curve", "state", "tree")}
    settings = {key: json.loads(path.read_text()) for key, path in paths.items()}
    cfg = settings["scada"]
    start, validation, end = (
        datetime.fromisoformat(cfg[key]) for key in ("train_start", "validation_start", "validation_end")
    )
    cutoff = (datetime.fromisoformat(protocol["fit_end_exclusive"]) - start) // STEP
    left = (validation - start) // STEP
    power, state, grid = read_scada(cfg, start, end)
    weather, weather_hash = load_gfs(protocol["gfs_snapshot"], grid, start, end,
                                     cycle=protocol["gfs_cycle_utc"])
    base = curve_inputs(power, weather)
    train = np.isfinite(base[:cutoff]).all(axis=1) & np.isfinite(power[:cutoff])
    with_state = fill_context(
        np.column_stack((base, prior_state(power, state, settings["state"]["state_windows"]))),
        base, train, cutoff,
    )
    predictions = {}
    for name, inputs in (("curve", base), ("state_curve", with_state)):
        fitted, n = fit_curves(inputs, power, cutoff, left, len(power), [2], settings["curve"])
        if n != int(train.sum()):
            raise ValueError("Curve fits must use identical training rows")
        predictions[name] = fitted[2]
    capacity = float(np.nanmax(power[:cutoff]))
    tree = fit_tree(with_state, power, train, left, len(power), capacity, settings["tree"]["tree"])
    predictions["state_curve_tree"] = (predictions["state_curve"] + tree) / 2
    if any(not np.array_equal(np.isfinite(values), np.isfinite(predictions["curve"]))
           for values in predictions.values()):
        raise ValueError("Validation prediction coverage differs")
    report = score_fleet_policy_proxy(power, predictions, left, validation, scale_end=cutoff)
    if not report["complete_days"]:
        raise ValueError("No complete common validation day")
    comparisons = {
        candidate: compare_days(report, "curve", settings["curve"]["uncertainty"], candidate=candidate)
        for candidate in ("state_curve", "state_curve_tree")
    }
    return dict(
        experiment=protocol["experiment"],
        git_commit=check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        config_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in (PROTOCOL, *paths.values())},
        archive_sha256=cfg["archive_sha256"], scada_partition=cfg["partition"],
        gfs_snapshot=protocol["gfs_snapshot"], gfs_cycle_utc=protocol["gfs_cycle_utc"],
        weather_sha256=weather_hash, gfs_hours=len(weather), train_points=int(train.sum()),
        fit_end_exclusive=protocol["fit_end_exclusive"], validation=report,
        power_bands=power_bands(power[left:], predictions, report["scale_kw"]),
        paired_days=comparisons, test_opened=False, GX_policy_accuracy=None,
    )


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False))

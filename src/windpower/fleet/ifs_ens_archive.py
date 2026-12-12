"""Import ECMWF IFS ENS point statistics and 3×3 means from a pinned snapshot."""
from __future__ import annotations

import argparse
from datetime import date
import json

import numpy as np

from windpower.fleet.data import local_database
from windpower.fleet.ensemble_archive import (
    FIRST_ISSUE, KEY, NATIVE_LEADS, STOP_ISSUE, complete_issues, context_grid, context_rows,
    create_point_table, import_batches, insert_point_rows, issue_times, load_point_context,
    open_wind_archive, point_context_grid, point_rows, registered_grid, wind_points,
)
from windpower.fleet.ensemble_archive import ensemble_statistics as _ensemble_statistics
from windpower.fleet.gfs_spatial import spatial_wind_features


STORE = ("https://dynamical-ecmwf-ifs-ens.s3.us-west-2.amazonaws.com/"
         "ecmwf-ifs-ens-forecast-15-day-0-25-degree/v0.1.0.icechunk")
TABLE = "research_nwp.fleet_ifs_ens_stats"
SPATIAL_TABLE = "research_nwp.fleet_ifs_ens_spatial_3x3"
ROLLING_FIRST_ISSUE = date(2023, 12, 9)
ROLLING_STOP_ISSUE = date(2026, 4, 21)
ROLLING_NATIVE_LEADS = np.arange(9, 31, 3)
MEMBERS = 51


def ensemble_statistics(u, v):
    return _ensemble_statistics(u, v, MEMBERS)


def ifs_context_grid(rows, first, stop, lead_day):
    return point_context_grid(rows, first, stop, lead_day, MEMBERS)


def load_ifs_context(snapshot, grid, first, stop, lead_day):
    return load_point_context(TABLE, MEMBERS, snapshot, grid, first, stop, lead_day)


def ifs_spatial_context_grid(rows, first, stop, lead_day):
    if not rows:
        return context_grid((), first, stop, lead_day)
    tiles = np.asarray([wind for _, _, wind in rows], dtype=float).reshape(-1, 3, 3, 2)
    native = spatial_wind_features(tiles)
    return context_grid(((issued, lead, values) for (issued, lead, _), values in zip(rows, native, strict=True)),
                        first, stop, lead_day)


def load_ifs_spatial_context(snapshot, grid, first, stop, lead_day):
    rows, digest = context_rows(SPATIAL_TABLE, "wind", snapshot, grid, first, stop, lead_day)
    features = ifs_spatial_context_grid(rows, first, stop, lead_day)
    if not np.isfinite(features).any():
        raise ValueError(f"No IFS ENS 3×3 wind for D+{lead_day} on the registered grid and snapshot")
    return features, digest


def load_ifs_graph_context(snapshot, grid, first, stop):
    """Interpolate both mean wind components at each of the nine native 00Z grid points."""
    rows, digest = context_rows(SPATIAL_TABLE, "wind", snapshot, grid, first, stop, 1)
    if not rows:
        raise ValueError("No 3×3 IFS wind graph for the requested dates")
    raw = context_grid(rows, first, stop, 1, channels=18)
    return raw.reshape(*raw.shape[:2], 9, 2), digest


def context_coverage(features):
    known = np.isfinite(features).all(axis=-1)
    return {"expected_days": len(known), "complete_days": int(known.all(axis=1).sum()),
            "days_without_stats": int((~known.any(axis=1)).sum()), "expected_hours": known.size,
            "covered_hours": int(known.sum()), "covered_target_hours": int(known[:, 6:30].sum())}


def import_archive(snapshot, gfs_snapshot, *, workers=12, rolling_and_spatial=False, rolling_spatial=False):
    if rolling_spatial:
        point_hours = ROLLING_NATIVE_LEADS[:0]
        point_issues = []
        spatial_hours = ROLLING_NATIVE_LEADS
        spatial_issues = issue_times(ROLLING_FIRST_ISSUE, ROLLING_STOP_ISSUE)
    elif rolling_and_spatial:
        point_hours = ROLLING_NATIVE_LEADS
        point_issues = issue_times(ROLLING_FIRST_ISSUE, ROLLING_STOP_ISSUE)
        spatial_hours = NATIVE_LEADS
        spatial_issues = issue_times(FIRST_ISSUE, STOP_ISSUE)
    else:
        point_hours = NATIVE_LEADS
        point_issues = issue_times(FIRST_ISSUE, STOP_ISSUE)
        spatial_hours = NATIVE_LEADS
        spatial_issues = []
    db = local_database()
    with db.begin() as handle, handle.connection.cursor() as cursor:
        grid = registered_grid(cursor, gfs_snapshot)
        create_point_table(cursor, TABLE, MEMBERS)
        point_pending = set(point_issues)
        if point_pending:
            point_pending -= complete_issues(cursor, TABLE, snapshot, grid, point_hours)
        spatial_pending = set()
        if spatial_issues:
            cursor.execute(f"""
                CREATE TABLE IF NOT EXISTS {SPATIAL_TABLE} (
                    snapshot text NOT NULL, grid_lat double precision NOT NULL, grid_lon double precision NOT NULL,
                    issued_at timestamptz NOT NULL, lead_hour smallint NOT NULL,
                    wind double precision[] NOT NULL CHECK (cardinality(wind) = 18), PRIMARY KEY ({KEY})
                )
            """)
            spatial_pending = set(spatial_issues) - complete_issues(cursor, SPATIAL_TABLE, snapshot, grid, spatial_hours)

    arrays, inits, leads, (lat, lon), (latitude, longitude) = open_wind_archive(STORE, snapshot, grid, MEMBERS)
    if spatial_issues and (not np.array_equal(latitude[lat - 1:lat + 2], grid[0] + np.array([.25, 0., -.25]))
                           or not np.array_equal(longitude[lon - 1:lon + 2], grid[1] + np.array([-.25, 0., .25]))):
        raise ValueError("Unexpected IFS ENS 3×3 coordinate order")
    point_indices = np.array([leads[int(hour)] for hour in point_hours], dtype=int)
    spatial_indices, tile_lat, tile_lon = (axis.ravel() for axis in np.meshgrid(
        [leads[int(hour)] for hour in spatial_hours], np.arange(lat - 1, lat + 2),
        np.arange(lon - 1, lon + 2), indexing="ij",
    ))
    requested = sorted(set(point_issues) | set(spatial_issues))
    available = {issued for issued in requested if int(issued.timestamp()) in inits}
    pending = sorted((point_pending | spatial_pending) & available)
    print(json.dumps({"snapshot": snapshot, "grid": grid, "grid_indices": [lat, lon],
                      "point_requested": len(point_issues), "point_pending": len(point_pending & available),
                      "spatial_requested": len(spatial_issues), "spatial_pending": len(spatial_pending & available),
                      "missing_source_issues": [issued.date().isoformat() for issued in requested if issued not in available]}),
          flush=True)

    def read(issued):
        point_count = len(point_hours) if issued in point_pending else 0
        hour_index = point_indices[:point_count]
        lat_index, lon_index = np.full(point_count, lat), np.full(point_count, lon)
        if issued in spatial_pending:
            hour_index = np.r_[hour_index, spatial_indices]
            lat_index, lon_index = np.r_[lat_index, tile_lat], np.r_[lon_index, tile_lon]
        u, v = wind_points(arrays, inits[int(issued.timestamp())], hour_index, lat_index, lon_index, MEMBERS)
        stats, counts = ensemble_statistics(u[:point_count], v[:point_count])
        point = point_rows(snapshot, grid, issued, point_hours[:point_count], stats, counts)
        spatial = []
        if issued in spatial_pending:
            wind = np.stack((u[point_count:].mean(axis=-1, dtype=np.float64),
                             v[point_count:].mean(axis=-1, dtype=np.float64)), axis=-1).reshape(-1, 18)
            spatial = [(snapshot, *grid, issued, int(lead), fields.tolist())
                       for lead, fields in zip(spatial_hours, wind, strict=True) if np.isfinite(fields).all()]
        return point, spatial

    def write(batch):
        point = [row for stats, _ in batch for row in stats]
        spatial = [row for _, tiles in batch for row in tiles]
        with db.begin() as handle, handle.connection.cursor() as cursor:
            insert_point_rows(cursor, TABLE, point)
            if spatial:
                cursor.executemany(f"""
                    INSERT INTO {SPATIAL_TABLE} ({KEY}, wind) VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT DO NOTHING
                """, spatial)
        return {"point_rows": len(point), "spatial_rows": len(spatial)}

    import_batches(pending, read, write, workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot")
    parser.add_argument("--gfs-snapshot", required=True)
    parser.add_argument("--workers", type=int, default=12)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rolling-and-spatial", action="store_true",
                      help="Import early single-point statistics and the 3×3 context in one archive pass")
    mode.add_argument("--rolling-spatial", action="store_true", help="Import the f009–f030 3×3 tiles")
    args = parser.parse_args()
    import_archive(args.snapshot, args.gfs_snapshot, workers=args.workers,
                   rolling_and_spatial=args.rolling_and_spatial, rolling_spatial=args.rolling_spatial)

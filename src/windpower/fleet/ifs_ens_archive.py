"""Import and align single-point ECMWF IFS ENS statistics from a pinned snapshot."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, time
import hashlib
import json

import numpy as np

from windpower.fleet.data import DAY, GFS_CONTEXT_HOURS, GFS_SEVEN_DAY_TABLE, HOUR, day_times, local_database


STORE = ("https://dynamical-ecmwf-ifs-ens.s3.us-west-2.amazonaws.com/"
         "ecmwf-ifs-ens-forecast-15-day-0-25-degree/v0.1.0.icechunk")
TABLE = "research_nwp.fleet_ifs_ens_stats"
FIRST_ISSUE = date(2023, 12, 6)
STOP_ISSUE = date(2026, 4, 20)
NATIVE_LEADS = np.arange(33, 145, 3)
MEMBERS = 51
STATISTICS = ("u_mean", "v_mean", "speed_mean", "speed_std", "speed_p10", "speed_p90")
# The published ECMWF dissemination schedule plus the Open Data delay is within nine hours.
PUBLICATION_LAG = 9 * HOUR


def ensemble_statistics(u, v):
    if u.shape != v.shape or u.shape[-1] != MEMBERS:
        raise ValueError("Expected both wind components for the 51 IFS ENS members")
    paired = np.isfinite(u) & np.isfinite(v)
    count = paired.sum(axis=-1)
    usable = count > 0
    statistics = np.full((*count.shape, len(STATISTICS)), np.nan)
    if not usable.any():
        return statistics, count
    u = np.where(paired[usable], u[usable], np.nan).astype(np.float64)
    v = np.where(paired[usable], v[usable], np.nan).astype(np.float64)
    speed = np.hypot(u, v)
    p10, p90 = np.nanquantile(speed, [.1, .9], axis=-1)
    statistics[usable] = np.column_stack((np.nanmean(u, axis=-1), np.nanmean(v, axis=-1),
                                          np.nanmean(speed, axis=-1), np.nanstd(speed, axis=-1), p10, p90))
    return statistics, count


def _lead_hours(lead_day):
    if lead_day not in (1, 4):
        raise ValueError("IFS ENS context is registered for D+1 and D+4")
    return 16 + 24 * lead_day + np.asarray(GFS_CONTEXT_HOURS)


def ifs_context_grid(rows, first, stop, lead_day):
    """Interpolate within one issue per target day, preserving gaps between native slots."""
    hours = _lead_hours(lead_day)
    native = np.full(((stop - first).days, len(NATIVE_LEADS), len(STATISTICS)), np.nan)
    for issued, lead, *fields, count in rows:
        utc = issued.astimezone(UTC)
        target = utc.date() + (lead_day + 1) * DAY
        _, valid, cutoff = day_times(target - (lead_day - 1) * DAY, 18)
        if (utc.time() != time.min or not first <= target < stop or lead not in NATIVE_LEADS
                or not 1 <= count <= MEMBERS or not np.isfinite(fields).all()
                or utc + PUBLICATION_LAG > cutoff or valid - utc != 40 * HOUR):
            raise ValueError("Invalid IFS ENS issue, lead, statistics or publication window")
        native[(target - first).days, (lead - NATIVE_LEADS[0]) // 3] = fields
    lower, offset = np.divmod(hours - NATIVE_LEADS[0], 3)
    weight = offset[None, :, None] / 3.
    left, right = native[:, lower], native[:, lower + (offset > 0)]
    return left + (right - left) * weight


def load_ifs_context(snapshot, grid, first, stop, lead_day):
    hours = _lead_hours(lead_day)
    shift = (lead_day + 1) * DAY
    left = datetime.combine(first - shift, time.min, UTC)
    right = datetime.combine(stop - shift, time.min, UTC)
    with local_database().connect() as handle, handle.connection.cursor() as cursor:
        rows = cursor.execute(f"""
            SELECT issued_at, lead_hour, {', '.join(STATISTICS)}, member_count FROM {TABLE}
            WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s AND issued_at >= %s AND issued_at < %s
              AND lead_hour BETWEEN %s AND %s
            ORDER BY issued_at, lead_hour
        """, (snapshot, *grid, left, right, int(hours[0] // 3 * 3), int((hours[-1] + 2) // 3 * 3))).fetchall()
    features = ifs_context_grid(rows, first, stop, lead_day)
    if not np.isfinite(features).any():
        raise ValueError(f"No IFS ENS stats for D+{lead_day} on the registered grid and snapshot")
    digest = hashlib.sha256(json.dumps([snapshot, grid, rows], default=str, separators=(",", ":")).encode()).hexdigest()
    return features, digest


def context_coverage(features):
    known = np.isfinite(features).all(axis=-1)
    return {"expected_days": len(known), "complete_days": int(known.all(axis=1).sum()),
            "days_without_stats": int((~known.any(axis=1)).sum()), "expected_hours": known.size,
            "covered_hours": int(known.sum()), "covered_target_hours": int(known[:, 6:30].sum())}


def import_archive(snapshot, gfs_snapshot, *, workers=12):
    import icechunk
    import zarr

    db = local_database()
    with db.begin() as handle, handle.connection.cursor() as cursor:
        grids = cursor.execute(f"SELECT DISTINCT grid_lat, grid_lon FROM {GFS_SEVEN_DAY_TABLE} WHERE snapshot=%s",
                               (gfs_snapshot,)).fetchall()
        if len(grids) != 1:
            raise ValueError("The registered GFS snapshot must identify one site grid point")
        grid, = grids
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS {TABLE} (
                snapshot text NOT NULL, grid_lat double precision NOT NULL, grid_lon double precision NOT NULL,
                issued_at timestamptz NOT NULL, lead_hour smallint NOT NULL,
                {', '.join(f'{name} double precision NOT NULL' for name in STATISTICS)},
                member_count smallint NOT NULL CHECK (member_count BETWEEN 1 AND {MEMBERS}),
                PRIMARY KEY (snapshot, grid_lat, grid_lon, issued_at, lead_hour)
            )
        """)
        complete = {issued for (issued,) in cursor.execute(f"""
            SELECT issued_at FROM {TABLE} WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s
              AND lead_hour BETWEEN 33 AND 144 AND mod(lead_hour, 3) = 0
            GROUP BY issued_at HAVING count(*) = %s
        """, (snapshot, *grid, len(NATIVE_LEADS)))}

    repository = icechunk.Repository.open(icechunk.http_storage(STORE))
    session = repository.readonly_session(snapshot_id=snapshot)
    group = zarr.open_group(session.store, mode="r", use_consolidated=False)
    if (group["init_time"].attrs["units"] != "seconds since 1970-01-01"
            or group["lead_time"].attrs["units"] != "seconds"
            or not np.array_equal(group["ensemble_member"][:], np.arange(MEMBERS))):
        raise ValueError("Unexpected IFS ENS archive coordinates")
    lat, = np.flatnonzero(group["latitude"][:] == grid[0])
    lon, = np.flatnonzero(group["longitude"][:] == grid[1])
    seconds = group["lead_time"][:]
    leads = np.flatnonzero((seconds >= NATIVE_LEADS[0] * 3600) & (seconds <= NATIVE_LEADS[-1] * 3600))
    if not (np.array_equal(seconds[leads], NATIVE_LEADS * 3600) and np.all(np.diff(leads) == 1)):
        raise ValueError("Expected contiguous native IFS ENS leads from 33 to 144 h")
    arrays = [group[name] for name in ("wind_u_100m", "wind_v_100m")]
    dimensions = ("init_time", "lead_time", "ensemble_member", "latitude", "longitude")
    if any(a.metadata.dimension_names != dimensions or a.attrs["units"] != "m s-1" for a in arrays):
        raise ValueError("Unexpected IFS ENS wind array dimensions or units")
    inits = {int(value): i for i, value in enumerate(group["init_time"][:])}
    requested = [datetime.combine(FIRST_ISSUE + day * DAY, time.min, UTC)
                 for day in range((STOP_ISSUE - FIRST_ISSUE).days)]
    pending = [issued for issued in requested if int(issued.timestamp()) in inits and issued not in complete]
    missing = [issued.date().isoformat() for issued in requested if int(issued.timestamp()) not in inits]
    print(json.dumps({"snapshot": snapshot, "grid": grid, "grid_indices": [int(lat), int(lon)],
                      "requested_issues": len(requested), "pending_issues": len(pending),
                      "missing_source_issues": missing}), flush=True)

    def read(issued):
        selection = int(inits[int(issued.timestamp())]), slice(int(leads[0]), int(leads[-1]) + 1), slice(None), int(lat), int(lon)
        stats, counts = ensemble_statistics(*(array[selection] for array in arrays))
        return [(snapshot, *grid, issued, int(lead), *values.tolist(), int(count))
                for lead, values, count in zip(NATIVE_LEADS, stats, counts, strict=True) if count]

    def insert_rows(rows):
        if rows:
            with db.begin() as handle, handle.connection.cursor() as cursor:
                cursor.executemany(f"""
                    INSERT INTO {TABLE} (snapshot, grid_lat, grid_lon, issued_at, lead_hour,
                                         {', '.join(STATISTICS)}, member_count)
                    VALUES ({', '.join(['%s'] * (6 + len(STATISTICS)))}) ON CONFLICT DO NOTHING
                """, rows)

    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        remaining = as_completed([pool.submit(read, issued) for issued in pending])
        rows = []
        for processed, result in enumerate(remaining, start=1):
            rows.extend(result.result())
            if processed % workers == 0 or processed == len(pending):
                insert_rows(rows)
                print(json.dumps({"issues_processed": processed, "batch_rows": len(rows)}), flush=True)
                rows.clear()
    finally:
        pool.shutdown(cancel_futures=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot")
    parser.add_argument("--gfs-snapshot", required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    import_archive(args.snapshot, args.gfs_snapshot, workers=args.workers)

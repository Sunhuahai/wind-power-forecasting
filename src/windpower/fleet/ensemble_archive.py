"""Common pinned Zarr wind reads and small Postgres ensemble archives."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, time
import hashlib
import json

import numpy as np

from windpower.fleet.data import DAY, GFS_CONTEXT_HOURS, GFS_SEVEN_DAY_TABLE, HOUR, day_times, local_database


STATISTICS = ("u_mean", "v_mean", "speed_mean", "speed_std", "speed_p10", "speed_p90")
FIRST_ISSUE = date(2023, 12, 6)
STOP_ISSUE = date(2026, 4, 20)
NATIVE_LEADS = np.arange(33, 145, 3)
PUBLICATION_LAG = 9 * HOUR
KEY = "snapshot, grid_lat, grid_lon, issued_at, lead_hour"


def ensemble_statistics(u, v, members):
    if u.shape != v.shape or u.shape[-1] != members:
        raise ValueError(f"Expected both wind components for the {members} ensemble members")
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


def registered_grid(cursor, snapshot):
    grids = cursor.execute(f"SELECT DISTINCT grid_lat, grid_lon FROM {GFS_SEVEN_DAY_TABLE} WHERE snapshot=%s",
                           (snapshot,)).fetchall()
    if len(grids) != 1:
        raise ValueError("The registered GFS snapshot must identify one site grid point")
    return grids[0]


def open_wind_archive(store, snapshot, grid, members):
    import icechunk
    import zarr

    repository = icechunk.Repository.open(icechunk.http_storage(store))
    session = repository.readonly_session(snapshot_id=snapshot)
    group = zarr.open_group(session.store, mode="r", use_consolidated=False)
    if (group["init_time"].attrs["units"] != "seconds since 1970-01-01"
            or group["lead_time"].attrs["units"] != "seconds"
            or not np.array_equal(group["ensemble_member"][:], np.arange(members))):
        raise ValueError("Unexpected ensemble archive coordinates")
    latitude, longitude = group["latitude"][:], group["longitude"][:]
    lat, = np.flatnonzero(latitude == grid[0])
    lon, = np.flatnonzero(longitude == grid[1])
    arrays = tuple(group[name] for name in ("wind_u_100m", "wind_v_100m"))
    dimensions = {"init_time", "lead_time", "ensemble_member", "latitude", "longitude"}
    if any(set(array.metadata.dimension_names) != dimensions or array.attrs["units"] != "m s-1" for array in arrays):
        raise ValueError("Unexpected ensemble wind array dimensions or units")
    inits = {int(value): i for i, value in enumerate(group["init_time"][:])}
    leads = {int(value) // 3600: i for i, value in enumerate(group["lead_time"][:]) if value % 3600 == 0}
    return arrays, inits, leads, (int(lat), int(lon)), (latitude, longitude)


def wind_points(arrays, init, leads, lat, lon, members):
    """Read only requested lead/grid pairs, vectorized over the full ensemble."""
    indices = {"init_time": init, "lead_time": np.asarray(leads)[:, None], "latitude": np.asarray(lat)[:, None],
               "longitude": np.asarray(lon)[:, None], "ensemble_member": np.arange(members)[None, :]}
    return tuple(array.vindex[tuple(indices[dim] for dim in array.metadata.dimension_names)] for array in arrays)


def issue_times(first, stop):
    return [datetime.combine(first + day * DAY, time.min, UTC) for day in range((stop - first).days)]


def complete_issues(cursor, table, snapshot, grid, hours):
    rows = cursor.execute(f"""
        SELECT issued_at FROM {table} WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s
          AND lead_hour = ANY(%s) GROUP BY issued_at HAVING count(*) = %s
    """, (snapshot, *grid, hours.tolist(), len(hours)))
    return {issued for (issued,) in rows}


def create_point_table(cursor, table, members):
    cursor.execute(f"""
        CREATE TABLE IF NOT EXISTS {table} (
            snapshot text NOT NULL, grid_lat double precision NOT NULL, grid_lon double precision NOT NULL,
            issued_at timestamptz NOT NULL, lead_hour smallint NOT NULL,
            {', '.join(f'{name} double precision NOT NULL' for name in STATISTICS)},
            member_count smallint NOT NULL CHECK (member_count BETWEEN 1 AND {members}), PRIMARY KEY ({KEY})
        )
    """)


def point_rows(snapshot, grid, issued, hours, stats, counts):
    return [(snapshot, *grid, issued, int(lead), *values.tolist(), int(count))
            for lead, values, count in zip(hours, stats, counts, strict=True) if count]


def insert_point_rows(cursor, table, rows):
    if rows:
        cursor.executemany(f"""
            INSERT INTO {table} ({KEY}, {', '.join(STATISTICS)}, member_count)
            VALUES ({', '.join(['%s'] * (6 + len(STATISTICS)))}) ON CONFLICT DO NOTHING
        """, rows)


def import_batches(pending, read, write, workers):
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        remaining = as_completed([pool.submit(read, issued) for issued in pending])
        batch = []
        for processed, result in enumerate(remaining, start=1):
            batch.append(result.result())
            if processed % workers == 0 or processed == len(pending):
                print(json.dumps({"issues_processed": processed, **write(batch)}), flush=True)
                batch.clear()
    finally:
        pool.shutdown(cancel_futures=True)


def context_hours(lead_day):
    if lead_day not in (1, 4):
        raise ValueError("Ensemble context is registered for D+1 and D+4")
    return 16 + 24 * lead_day + np.asarray(GFS_CONTEXT_HOURS)


def context_grid(rows, first, stop, lead_day, *, channels=len(STATISTICS)):
    """Interpolate native channels within each admissible 00Z run."""
    hours = context_hours(lead_day)
    native = np.full(((stop - first).days, len(NATIVE_LEADS), channels), np.nan)
    for issued, lead, fields in rows:
        utc = issued.astimezone(UTC)
        target = utc.date() + (lead_day + 1) * DAY
        _, valid, cutoff = day_times(target - (lead_day - 1) * DAY, 18)
        if (utc.time() != time.min or not first <= target < stop or lead not in NATIVE_LEADS
                or utc + PUBLICATION_LAG > cutoff or valid - utc != 40 * HOUR):
            raise ValueError("Invalid ensemble issue, lead or publication window")
        native[(target - first).days, (lead - NATIVE_LEADS[0]) // 3] = fields
    lower, offset = np.divmod(hours - NATIVE_LEADS[0], 3)
    lo, hi = native[:, lower], native[:, lower + (offset > 0)]
    return lo + (hi - lo) * (offset[None, :, None] / 3.)


def point_context_grid(rows, first, stop, lead_day, members):
    def native_fields():
        for issued, lead, *fields, count in rows:
            if not 1 <= count <= members or not np.isfinite(fields).all():
                raise ValueError("Invalid ensemble statistics or member count")
            yield issued, lead, fields
    return context_grid(native_fields(), first, stop, lead_day)


def context_rows(table, fields, snapshot, grid, first, stop, lead_day):
    hours = context_hours(lead_day)
    shift = (lead_day + 1) * DAY
    left = datetime.combine(first - shift, time.min, UTC)
    right = datetime.combine(stop - shift, time.min, UTC)
    with local_database().connect() as handle, handle.connection.cursor() as cursor:
        rows = cursor.execute(f"""
            SELECT issued_at, lead_hour, {fields} FROM {table}
            WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s AND issued_at >= %s AND issued_at < %s
              AND lead_hour BETWEEN %s AND %s
            ORDER BY issued_at, lead_hour
        """, (snapshot, *grid, left, right, int(hours[0] // 3 * 3), int((hours[-1] + 2) // 3 * 3))).fetchall()
    digest = hashlib.sha256(json.dumps([snapshot, grid, rows], default=str, separators=(",", ":")).encode()).hexdigest()
    return rows, digest


def load_point_context(table, members, snapshot, grid, first, stop, lead_day):
    rows, digest = context_rows(table, f"{', '.join(STATISTICS)}, member_count", snapshot, grid, first, stop, lead_day)
    features = point_context_grid(rows, first, stop, lead_day, members)
    if not np.isfinite(features).any():
        raise ValueError(f"No {table} stats for D+{lead_day} on the registered grid and snapshot")
    return features, digest

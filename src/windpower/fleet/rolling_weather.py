"""Publication-causal GFS winds on the rolling issue and lead grid."""
from __future__ import annotations

from datetime import UTC, datetime, time, timedelta
import hashlib
import json
import math

import numpy as np

from windpower.data.scada_grid import STEP_MINUTES
from windpower.fleet.data import DAY, GFS_SEVEN_DAY_TABLE, GFS_WIND_TILES_TABLE, HOUR, SITE_TZ, local_database
from windpower.fleet.ensemble_archive import PUBLICATION_LAG, STATISTICS, issue_times
from windpower.fleet.gfs_spatial import spatial_wind_features
from windpower.fleet.ifs_ens_archive import MEMBERS, SPATIAL_TABLE, TABLE

HOUR_STEPS = 60 // STEP_MINUTES
IFS_HOURS = np.arange(9, 40, 3)


def _rolling_public_features(rows, first, days, horizons, width):
    """Choose the latest cycle that was public at each issue for the floor-hour target."""
    first = first.replace(tzinfo=SITE_TZ)
    max_steps = int(max(horizons))
    hours = days * 24
    # Each hour is shared by six targets and their overlapping issue times.
    output = np.full((hours + 1, max_steps + HOUR_STEPS - min(horizons), width), np.nan)
    issue_step = timedelta(minutes=STEP_MINUTES)
    for valid, issued, public, features in sorted(rows, key=lambda row: (row[0], row[1])):
        hour, remainder = divmod(valid - first, HOUR)
        if remainder or issued > valid or public < issued or not 0 <= hour < hours:
            raise ValueError("Invalid GFS rolling forecast issue, publication or valid hour")
        if features is None:
            continue
        offset = max(0, max_steps + math.ceil((public - valid) / issue_step))
        output[hour, offset:] = features

    targets = np.arange(hours * HOUR_STEPS)[:, None] + horizons
    valid_hour = np.minimum(targets // HOUR_STEPS, hours)
    issue_slot = targets % HOUR_STEPS + max_steps - horizons
    return output[valid_hour, issue_slot]


def rolling_weather_features(rows, first, days, horizons):
    """Use the newest fully public 100 m wind for each floor-hour target and issue."""
    values = ((valid, issued, public, (u, v) if u is not None and v is not None and np.isfinite((u, v)).all() else None)
              for valid, issued, public, _, _, u, v in rows)
    uv = _rolling_public_features(values, first, days, horizons, 2)
    speed = np.hypot(uv[..., 0], uv[..., 1])
    direction = np.divide(-uv, speed[..., None], out=np.zeros_like(uv), where=speed[..., None] != 0)
    return np.concatenate((speed[..., None], direction), axis=-1)


def rolling_gfs_spatial_features(rows, first, days, horizons):
    """Compute native 3×3 features without filling any unavailable issue/target pair."""
    tiles = np.asarray([row[5] for row in rows], dtype=float).reshape(-1, 3, 3, 2)
    channels = spatial_wind_features(tiles)
    complete = np.isfinite(tiles).all(axis=(1, 2, 3))
    values = ((*row[:3], features if known else None)
              for row, features, known in zip(rows, channels, complete, strict=True))
    return _rolling_public_features(values, first, days, horizons, 6)


def load_rolling_gfs_spatial(snapshot, grid, first, stop, horizons):
    left, right = (day.replace(tzinfo=SITE_TZ) for day in (first, stop))
    with local_database().connect() as db, db.connection.cursor() as cursor:
        rows = cursor.execute(f"""
            SELECT issued_at + lead_hour * interval '1 hour' AS valid_at, issued_at, public_at,
                   grib_key, grib_etag, wind
            FROM {GFS_WIND_TILES_TABLE}
            WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s AND radius=1
                AND issued_at >= %s AND issued_at < %s
                AND (lead_hour BETWEEN 0 AND 15 OR (lead_hour BETWEEN 16 AND 51
                     AND EXTRACT(HOUR FROM issued_at AT TIME ZONE 'UTC') = 18))
                AND issued_at + lead_hour * interval '1 hour' >= %s
                AND issued_at + lead_hour * interval '1 hour' < %s
            ORDER BY valid_at, issued_at
        """, (snapshot, *grid, left - 51 * HOUR, right, left, right)).fetchall()
    features = rolling_gfs_spatial_features(rows, first, (stop - first).days, horizons)
    if not np.isfinite(features).any():
        raise ValueError("No GFS 3×3 weather is visible at the rolling issues in this window")
    digest = hashlib.sha256(json.dumps(rows, default=str, separators=(",", ":")).encode()).hexdigest()
    return features, digest


def rolling_assimilation(weather):
    """Split lead zero and append as-of speed and vector changes to the future leads."""
    speed = weather[..., 0]
    uv = -speed[..., None] * weather[..., 1:]
    return np.concatenate((weather[:, 1:], (speed[:, 1:] - speed[:, :1])[..., None],
                           uv[:, 1:] - uv[:, :1]), axis=-1), speed[:, 0]


def load_rolling_weather(snapshot, grid, first, stop, horizons, *, assimilation=False):
    """Combine the verified early four-cycle tiles and the older local forecast archive."""
    left, right = (day.replace(tzinfo=SITE_TZ) for day in (first, stop))
    with local_database().connect() as db, db.connection.cursor() as cursor:
        rows = cursor.execute(f"""
            SELECT issued_at + lead_hour * interval '1 hour', issued_at, public_at,
                   grib_key, grib_etag, wind[1], wind[2]
            FROM {GFS_WIND_TILES_TABLE}
            WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s AND radius=0
                AND issued_at >= %s AND issued_at < %s
                AND issued_at + lead_hour * interval '1 hour' >= %s
                AND issued_at + lead_hour * interval '1 hour' < %s
            UNION ALL
            SELECT valid_at, issued_at, public_at, grib_key, grib_etag, wind_u_100m, wind_v_100m
            FROM {GFS_SEVEN_DAY_TABLE}
            WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s AND target_day >= %s AND target_day < %s
                AND valid_at >= %s AND valid_at < %s
            ORDER BY 1, 2
        """, (snapshot, *grid, left - DAY, right, left, right, snapshot, *grid,
              first.date() - 6 * DAY, stop.date(), left, right)).fetchall()
    if assimilation:
        horizons = np.r_[0, horizons]
    weather = rolling_weather_features(rows, first, (stop - first).days, horizons)
    if not np.isfinite(weather).any():
        raise ValueError("No GFS weather is visible at the rolling issues in this window")
    digest = hashlib.sha256(json.dumps(rows, default=str, separators=(",", ":")).encode()).hexdigest()
    if assimilation:
        weather, current_speed = rolling_assimilation(weather)
        if not np.isfinite(current_speed).any():
            raise ValueError("No public floor-hour GFS reference for rolling assimilation")
        return weather, digest, current_speed
    return weather, digest


def _rolling_ifs_cycles(first, stop):
    left, right = (stamp.replace(tzinfo=SITE_TZ).astimezone(UTC) for stamp in (first, stop))
    tick = timedelta(minutes=STEP_MINUTES)
    return left, right, tick, (left - PUBLICATION_LAG).date(), (right - tick - PUBLICATION_LAG).date() + DAY


def _interpolate_rolling_ifs(rows, first, stop, horizons, width, *, hours=IFS_HOURS):
    left, right, tick, first_cycle, stop_cycle = _rolling_ifs_cycles(first, stop)
    inits = issue_times(first_cycle, stop_cycle)
    native = np.full((len(inits), len(hours), width), np.nan)
    for issued, hour, values in rows:
        utc = issued.astimezone(UTC)
        if utc.time() != time.min or not first_cycle <= utc.date() < stop_cycle or hour not in hours:
            raise ValueError("Invalid rolling IFS ENS issue or lead")
        native[(utc.date() - first_cycle).days, (hour - hours[0]) // 3] = values
    slot = (left - inits[0]) // tick + np.arange((right - left) // tick)
    cycle = (slot - PUBLICATION_LAG // tick) // (DAY // tick)
    lead = slot - cycle * (DAY // tick)
    lower, offset = np.divmod(lead[:, None] + horizons - hours[0] * HOUR_STEPS, 3 * HOUR_STEPS)
    lo, hi = native[cycle[:, None], lower], native[cycle[:, None], lower + (offset > 0)]
    return lo + (hi - lo) * (offset[..., None] / (3 * HOUR_STEPS))


def rolling_ifs_inputs(rows, first, stop, horizons, *, quantiles=False):
    """Select the as-of 00Z once per issue and interpolate all targets on that run."""
    def values():
        if quantiles:
            for issued, hour, u, v, speed, spread, p10, p90, count in rows:
                if not np.isfinite((u, v, speed, spread, p10, p90)).all() or not 1 <= count <= MEMBERS:
                    raise ValueError("Invalid rolling IFS ENS statistics")
                yield issued, hour, (u, v, speed, spread, p10, p90)
        else:
            for issued, hour, u, v, speed, spread, count in rows:
                if not np.isfinite((u, v, speed, spread)).all() or not 1 <= count <= MEMBERS:
                    raise ValueError("Invalid rolling IFS ENS statistics")
                yield issued, hour, (u, v, speed, spread)
    return _interpolate_rolling_ifs(values(), first, stop, np.r_[0, horizons], 6 if quantiles else 4)


def _rolling_ifs_rows(table, fields, snapshot, grid, first, stop, *, hours=IFS_HOURS):
    *_, first_cycle, stop_cycle = _rolling_ifs_cycles(first, stop)
    with local_database().connect() as db, db.connection.cursor() as cursor:
        rows = cursor.execute(f"""
            SELECT issued_at, lead_hour, {fields} FROM {table}
            WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s AND issued_at >= %s AND issued_at < %s
              AND lead_hour = ANY(%s)
            ORDER BY issued_at, lead_hour
        """, (snapshot, *grid, datetime.combine(first_cycle, time.min, UTC), datetime.combine(stop_cycle, time.min, UTC),
              hours.tolist())).fetchall()
    digest = hashlib.sha256(json.dumps([snapshot, grid, rows], default=str, separators=(",", ":")).encode()).hexdigest()
    return rows, digest


def load_rolling_ifs(snapshot, grid, first, stop, horizons, gfs, *, include_direction=False, quantiles=False):
    fields = f"{', '.join(STATISTICS if quantiles else STATISTICS[:4])}, member_count"
    rows, digest = _rolling_ifs_rows(TABLE, fields, snapshot, grid, first, stop)
    raw = rolling_ifs_inputs(rows, first, stop, horizons, quantiles=quantiles)
    if not np.isfinite(raw).any():
        raise ValueError("No IFS ENS weather is visible at the rolling issues in this window")
    uv, speed, spread = raw[:, 1:, :2], raw[:, 1:, 2], raw[:, 1:, 3]
    magnitude = np.hypot(uv[..., 0], uv[..., 1])[..., None]
    direction = np.divide(-uv, magnitude, out=np.zeros_like(uv), where=magnitude != 0.)
    reference = raw[:, 0, 2]
    channels = np.concatenate((speed[..., None], direction, spread[..., None],
                               (speed - gfs[..., 0])[..., None], (speed - reference[:, None])[..., None]), axis=-1)
    if quantiles:
        channels = np.concatenate((channels, raw[:, 1:, 4][..., None], raw[:, 1:, 5][..., None]), axis=-1)
    if include_direction:
        current_uv = raw[:, 0, :2]
        current_speed = np.hypot(current_uv[:, 0], current_uv[:, 1])[:, None]
        propagation = np.divide(current_uv, current_speed, out=np.zeros_like(current_uv), where=current_speed != 0.)
        return channels, reference, digest, propagation
    return channels, reference, digest


def rolling_ifs_spatial_inputs(rows, first, stop, horizons):
    tiles = np.asarray([wind for _, _, wind in rows], dtype=float).reshape(-1, 3, 3, 2)
    values = spatial_wind_features(tiles)
    native = ((issued, hour, channels) for (issued, hour, _), channels in zip(rows, values, strict=True))
    return _interpolate_rolling_ifs(native, first, stop, horizons, 6)


def load_rolling_ifs_spatial(snapshot, grid, first, stop, horizons):
    rows, digest = _rolling_ifs_rows(SPATIAL_TABLE, "wind", snapshot, grid, first, stop)
    if not rows:
        raise ValueError("No IFS ENS 3×3 tiles for the rolling issues")
    values = rolling_ifs_spatial_inputs(rows, first, stop, horizons)
    if not np.isfinite(values).any():
        raise ValueError("No IFS ENS 3×3 weather is visible at the rolling issues")
    return values, digest


GEFS_HOURS = np.arange(0, 40, 3)
GEFS_MEMBERS = 31


def rolling_gefs_inputs(rows, first, stop, horizons):
    """Select the as-of 00Z GEFS once per issue and interpolate f000-f030 onto the leads."""
    def values():
        for issued, hour, u, v, speed, spread, count in rows:
            if not np.isfinite((u, v, speed, spread)).all() or not 1 <= count <= GEFS_MEMBERS:
                raise ValueError("Invalid rolling GEFS statistics")
            yield issued, hour, (u, v, speed, spread)
    return _interpolate_rolling_ifs(values(), first, stop, np.r_[0, horizons], 4, hours=GEFS_HOURS)


def load_rolling_gefs(snapshot, grid, first, stop, horizons, gfs):
    from windpower.fleet.gefs_ens_archive import TABLE as GEFS_TABLE

    fields = f"{', '.join(STATISTICS[:4])}, member_count"
    rows, digest = _rolling_ifs_rows(GEFS_TABLE, fields, snapshot, grid, first, stop, hours=GEFS_HOURS)
    if not rows:
        raise ValueError("No GEFS rolling statistics for the registered window")
    raw = rolling_gefs_inputs(rows, first, stop, horizons)
    uv, speed, spread = raw[:, 1:, :2], raw[:, 1:, 2], raw[:, 1:, 3]
    magnitude = np.hypot(uv[..., 0], uv[..., 1])[..., None]
    direction = np.divide(-uv, magnitude, out=np.zeros_like(uv), where=magnitude != 0.)
    reference = raw[:, 0, 2]
    channels = np.concatenate((speed[..., None], direction, spread[..., None],
                               (speed - gfs[..., 0])[..., None], (speed - reference[:, None])[..., None]), axis=-1)
    return channels, reference, digest

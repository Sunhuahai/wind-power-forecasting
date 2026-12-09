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
from windpower.fleet.ifs_ens_archive import MEMBERS, TABLE

HOUR_STEPS = 60 // STEP_MINUTES
IFS_HOURS = np.arange(9, 40, 3)


def rolling_weather_features(rows, first, days, horizons):
    """Use the newest fully public 100 m wind for each floor-hour target and issue."""
    first = first.replace(tzinfo=SITE_TZ)
    max_steps = int(max(horizons))
    hours = days * 24
    # Each hour is shared by six targets and their overlapping issue times.
    output = np.full((hours + 1, max_steps + HOUR_STEPS - min(horizons), 2), np.nan)
    issue_step = timedelta(minutes=STEP_MINUTES)
    for valid, issued, public, _, _, u, v in sorted(rows, key=lambda row: (row[0], row[1])):
        hour, remainder = divmod(valid - first, HOUR)
        if remainder or issued > valid or public < issued or not 0 <= hour < hours:
            raise ValueError("Invalid GFS rolling forecast issue, publication or valid hour")
        if u is None or v is None or not np.isfinite((u, v)).all():
            continue
        offset = max(0, max_steps + math.ceil((public - valid) / issue_step))
        output[hour, offset:] = (u, v)

    targets = np.arange(hours * HOUR_STEPS)[:, None] + horizons
    valid_hour = np.minimum(targets // HOUR_STEPS, hours)
    issue_slot = targets % HOUR_STEPS + max_steps - horizons
    uv = output[valid_hour, issue_slot]
    speed = np.hypot(uv[..., 0], uv[..., 1])
    direction = np.divide(-uv, speed[..., None], out=np.zeros_like(uv), where=speed[..., None] != 0)
    return np.concatenate((speed[..., None], direction), axis=-1)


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


def rolling_ifs_inputs(rows, first, stop, horizons):
    """Select the as-of 00Z once per issue and interpolate all targets on that run."""
    left, right = (stamp.replace(tzinfo=SITE_TZ).astimezone(UTC) for stamp in (first, stop))
    tick = timedelta(minutes=STEP_MINUTES)
    first_cycle = (left - PUBLICATION_LAG).date()
    stop_cycle = (right - tick - PUBLICATION_LAG).date() + DAY
    inits = issue_times(first_cycle, stop_cycle)
    native = np.full((len(inits), len(IFS_HOURS), 4), np.nan)
    for issued, hour, u, v, speed, spread, count in rows:
        utc = issued.astimezone(UTC)
        if (utc.time() != time.min or not first_cycle <= utc.date() < stop_cycle or hour not in IFS_HOURS
                or not np.isfinite((u, v, speed, spread)).all() or not 1 <= count <= MEMBERS):
            raise ValueError("Invalid rolling IFS ENS issue, lead or statistics")
        native[(utc.date() - first_cycle).days, (hour - IFS_HOURS[0]) // 3] = u, v, speed, spread
    slot = (left - inits[0]) // tick + np.arange((right - left) // tick)
    cycle = (slot - PUBLICATION_LAG // tick) // (DAY // tick)
    lead = slot - cycle * (DAY // tick)
    lower, offset = np.divmod(lead[:, None] + np.r_[0, horizons] - IFS_HOURS[0] * HOUR_STEPS, 3 * HOUR_STEPS)
    lo, hi = native[cycle[:, None], lower], native[cycle[:, None], lower + (offset > 0)]
    return lo + (hi - lo) * (offset[..., None] / (3 * HOUR_STEPS))


def load_rolling_ifs(snapshot, grid, first, stop, horizons, gfs):
    left, right = (stamp.replace(tzinfo=SITE_TZ).astimezone(UTC) for stamp in (first, stop))
    first_cycle = (left - PUBLICATION_LAG).date()
    stop_cycle = (right - timedelta(minutes=STEP_MINUTES) - PUBLICATION_LAG).date() + DAY
    with local_database().connect() as db, db.connection.cursor() as cursor:
        rows = cursor.execute(f"""
            SELECT issued_at, lead_hour, {', '.join(STATISTICS[:4])}, member_count FROM {TABLE}
            WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s AND issued_at >= %s AND issued_at < %s
              AND lead_hour = ANY(%s)
            ORDER BY issued_at, lead_hour
        """, (snapshot, *grid, datetime.combine(first_cycle, time.min, UTC), datetime.combine(stop_cycle, time.min, UTC),
              IFS_HOURS.tolist())).fetchall()
    raw = rolling_ifs_inputs(rows, first, stop, horizons)
    if not np.isfinite(raw).any():
        raise ValueError("No IFS ENS weather is visible at the rolling issues in this window")
    uv, speed, spread = raw[:, 1:, :2], raw[:, 1:, 2], raw[:, 1:, 3]
    magnitude = np.hypot(uv[..., 0], uv[..., 1])[..., None]
    direction = np.divide(-uv, magnitude, out=np.zeros_like(uv), where=magnitude != 0.)
    reference = raw[:, 0, 2]
    channels = np.concatenate((speed[..., None], direction, spread[..., None],
                               (speed - gfs[..., 0])[..., None], (speed - reference[:, None])[..., None]), axis=-1)
    digest = hashlib.sha256(json.dumps([snapshot, grid, rows], default=str, separators=(",", ":")).encode()).hexdigest()
    return channels, reference, digest

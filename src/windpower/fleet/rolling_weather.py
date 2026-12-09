"""Publication-causal GFS winds on the rolling issue and lead grid."""
from __future__ import annotations

from datetime import timedelta
import hashlib
import json
import math

import numpy as np

from windpower.data.scada_grid import STEP_MINUTES
from windpower.fleet.data import DAY, GFS_SEVEN_DAY_TABLE, GFS_WIND_TILES_TABLE, HOUR, SITE_TZ, local_database

HOUR_STEPS = 60 // STEP_MINUTES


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

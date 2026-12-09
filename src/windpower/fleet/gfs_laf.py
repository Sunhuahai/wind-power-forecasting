"""Align four GFS cycles by valid hour, subject to the forecast issue time."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from windpower.fleet.data import (
    DAY, GFS_12Z_CONTEXT_TABLE, GFS_CONTEXT_HOURS, GFS_SEVEN_DAY_TABLE, GFS_WIND_TILES_TABLE,
    HOUR, SITE_TZ, day_times, local_database,
)

CYCLES = (0, 6, 12, 18)


def issued_context(rows, first, stop, lead_day, cycle, width):
    """Fill native forecast slots only when the NOAA object was public at issue."""
    values = np.full(((stop - first).days, len(GFS_CONTEXT_HOURS), width), np.nan)
    offset = lead_day - 1
    native_lead = 40 - cycle
    for issued, lead, public, key, etag, *fields in rows:
        origin = (issued + native_lead * HOUR).astimezone(SITE_TZ).date()
        target = origin + offset * DAY
        expected, _, cutoff = day_times(origin, cycle)
        hour = lead - native_lead - 24 * offset
        if not (issued == expected and public >= issued and first <= target < stop
                and hour in GFS_CONTEXT_HOURS and key and etag):
            raise ValueError("Invalid provenance or time axes for registered GFS context")
        if public <= cutoff:
            values[(target - first).days, hour - GFS_CONTEXT_HOURS.start] = fields
    return values


def laf_channels(wind):
    """Return available-cycle means, spread, evolution and per-cycle presence."""
    present = np.isfinite(wind).all(axis=-1)
    speed = np.hypot(wind[..., 0], wind[..., 1])
    channels = np.concatenate((wind, speed[..., None]), axis=-1)
    total = np.where(present[..., None], channels, 0.)
    count = present.sum(axis=-1, keepdims=True)
    mean = np.divide(total.sum(axis=-2), count, out=np.full_like(total[..., 0, :], np.nan), where=count > 0)
    square = np.where(present[..., None], (channels - mean[..., None, :]) ** 2, 0.)
    spread = np.sqrt(np.divide(square.sum(axis=-2), count, out=np.full_like(mean, np.nan), where=count > 1))
    older_count = present[..., :-1].sum(axis=-1, keepdims=True)
    older_mean = np.divide(total[..., :-1, :].sum(axis=-2), older_count,
                           out=np.full_like(mean, np.nan), where=older_count > 0)
    evolution = np.where(present[..., -1, None], channels[..., -1, :] - older_mean, np.nan)
    return np.concatenate((mean, spread, evolution, present), axis=-1)


def load_laf_context(snapshot, grid, first, stop, lead_day):
    offset = (lead_day - 1) * DAY
    first_origin, stop_origin = first - offset, stop - offset
    runs, provenance = [], []
    with local_database().connect() as db, db.connection.cursor() as cursor:
        for cycle in CYCLES:
            lead0 = 40 - cycle + 24 * (lead_day - 1)
            hours = (lead0 + GFS_CONTEXT_HOURS.start, lead0 + GFS_CONTEXT_HOURS.stop)
            first_issue, _, _ = day_times(first_origin, cycle)
            stop_issue, _, _ = day_times(stop_origin, cycle)
            if cycle == 12:
                rows = cursor.execute(f"""
                    SELECT issued_at,lead_hour,public_at,grib_key,grib_etag,wind_u_100m,wind_v_100m
                    FROM {GFS_SEVEN_DAY_TABLE}
                    WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s AND cycle=12
                        AND target_day >= %s AND target_day < %s AND lead_hour >= %s AND lead_hour < %s
                    UNION ALL
                    SELECT issued_at,lead_hour,public_at,grib_key,grib_etag,wind_u_100m,wind_v_100m
                    FROM {GFS_12Z_CONTEXT_TABLE}
                    WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s
                        AND target_day >= %s AND target_day < %s AND lead_hour >= %s AND lead_hour < %s
                    ORDER BY 1,2
                """, (snapshot, *grid, first_origin, stop_origin, *hours,
                      snapshot, *grid, first_origin, stop_origin, *hours)).fetchall()
            else:
                radius = int(cycle == 18)
                center = 1 if radius == 0 else 9
                rows = cursor.execute(f"""
                    SELECT issued_at,lead_hour,public_at,grib_key,grib_etag,wind[%s],wind[%s]
                    FROM {GFS_WIND_TILES_TABLE}
                    WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s AND radius=%s
                        AND issued_at >= %s AND issued_at < %s AND lead_hour >= %s AND lead_hour < %s
                        AND extract(hour FROM issued_at AT TIME ZONE 'UTC')=%s
                    ORDER BY issued_at,lead_hour
                """, (center, center + 1, snapshot, *grid, radius, first_issue, stop_issue, *hours, cycle)).fetchall()
            runs.append(issued_context(rows, first, stop, lead_day, cycle, 2))
            provenance.extend(rows)
    if not all(np.isfinite(run).any() for run in runs):
        raise ValueError(f"At least one GFS cycle has no issued wind context for D+{lead_day}")
    digest = hashlib.sha256(json.dumps(provenance, default=str, separators=(",", ":")).encode()).hexdigest()
    return laf_channels(np.stack(runs, axis=-2)), digest

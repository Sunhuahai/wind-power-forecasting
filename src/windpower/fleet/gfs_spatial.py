"""Same-cycle 3×3 GFS context with publication-causal spatial wind features."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from windpower.fleet.data import DAY, GFS_CONTEXT_HOURS, GFS_WIND_TILES_TABLE, HOUR, SITE_TZ, day_times, local_database


def spatial_context_grid(rows, first, stop, lead_day):
    """Place retrieved 18Z tiles in the lead-specific issue-safe 36-hour context."""
    output = np.full(((stop - first).days, len(GFS_CONTEXT_HOURS), 3, 3, 2), np.nan)
    offset = lead_day - 1
    for issued, lead, public, key, etag, wind in rows:
        origin = (issued + 22 * HOUR).astimezone(SITE_TZ).date()
        target = origin + offset * DAY
        expected, _, cutoff = day_times(origin, 18)
        hour = lead - 22 - 24 * offset
        if not (issued == expected and public >= issued and first <= target < stop
                and hour in GFS_CONTEXT_HOURS and key and etag):
            raise ValueError("Invalid provenance or time axes for the 18Z spatial weather tile")
        if public <= cutoff:
            output[(target - first).days, hour - GFS_CONTEXT_HOURS.start] = np.asarray(wind, dtype=float).reshape(3, 3, 2)
    return output


def spatial_wind_features(tiles):
    """East–west and north–south contrasts, upwind maximum and neighborhood spread."""
    usable = np.isfinite(tiles).all(axis=(-3, -2, -1))
    speed = np.hypot(tiles[..., 0], tiles[..., 1])
    east_west = (tiles[..., :, 2, :] - tiles[..., :, 0, :]).mean(axis=-2)
    north_south = (tiles[..., 0, :, :] - tiles[..., 2, :, :]).mean(axis=-2)
    u, v = np.moveaxis(tiles[..., 1, 1, :], -1, 0)
    upstream = (u[..., None, None] * np.array([-1, 0, 1])
                + v[..., None, None] * np.array([1, 0, -1])[:, None]) < 0
    peak = np.max(np.where(upstream, speed, -np.inf), axis=(-2, -1))
    peak = np.where(np.isfinite(peak), peak, np.nan)
    spread = np.std(speed, axis=(-2, -1))
    features = np.concatenate((east_west, north_south, peak[..., None], spread[..., None]), axis=-1)
    return np.where(usable[..., None], features, np.nan)


def load_spatial_context(snapshot, grid, first, stop, lead_day):
    offset = (lead_day - 1) * DAY
    first_issue, _, _ = day_times(first - offset, 18)
    stop_issue, _, _ = day_times(stop - offset, 18)
    lead0 = 22 + 24 * (lead_day - 1)
    with local_database().connect() as db, db.connection.cursor() as cursor:
        rows = cursor.execute(f"""
            SELECT issued_at,lead_hour,public_at,grib_key,grib_etag,wind
            FROM {GFS_WIND_TILES_TABLE}
            WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s AND radius=1
                AND issued_at >= %s AND issued_at < %s
                AND lead_hour >= %s AND lead_hour < %s
            ORDER BY issued_at,lead_hour
        """, (snapshot, *grid, first_issue, stop_issue,
              lead0 + GFS_CONTEXT_HOURS.start, lead0 + GFS_CONTEXT_HOURS.stop)).fetchall()
    tiles = spatial_context_grid(rows, first, stop, lead_day)
    features = spatial_wind_features(tiles)
    if not np.isfinite(features).any():
        raise ValueError(f"No issue-safe spatial weather for D+{lead_day}")
    digest = hashlib.sha256(json.dumps(rows, default=str, separators=(",", ":")).encode()).hexdigest()
    return features, digest

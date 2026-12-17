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


UPWIND_LAG_HOURS = (1, 2)
UPWIND_LAG_NAMES = ("upwind_lag1h_diff", "upwind_lag2h_diff")


def upwind_lag_features(tiles):
    """1 h / 2 h lagged upwind-neighbour speed differences on the issued forecast axis.

    ``tiles`` has shape ``(..., hours, 3, 3, 2)`` on the north-to-south,
    west-to-east 3×3 grid. The centre forecast wind selects the most aligned
    upwind neighbour among the eight surrounding cells; at each target hour
    that cell's speed from ``t - lag`` is compared with the centre speed at
    ``t``. Missing upwind cells fall back to the centre cell at the same lag.
    No observed data are read, so the feature is strictly causal within one
    issued forecast batch.
    """
    if tiles.ndim < 4 or tiles.shape[-4:-1] != (tiles.shape[-4], 3, 3) or tiles.shape[-1] != 2:
        raise ValueError("Upwind lag features require a (..., hours, 3, 3, 2) tile axis")
    hours = tiles.shape[-4]
    center = tiles[..., :, 1, 1, :]
    u, v = center[..., 0], center[..., 1]
    center_speed = np.hypot(u, v)
    direction_ok = np.isfinite(u) & np.isfinite(v) & (center_speed > 0.)
    dx = (np.arange(3) - 1)[None, :]
    dy = (1 - np.arange(3))[:, None]
    distance = np.maximum(np.hypot(dx, dy), 1.)
    # Displacement from the centre to each cell, aligned with inflow (-u, -v).
    score = -(u[..., None, None] * dx + v[..., None, None] * dy) / distance
    score = np.where(direction_ok[..., None, None], score, -np.inf)
    best = np.argmax(score.reshape(*score.shape[:-2], 9), axis=-1)
    best = np.where(direction_ok, best, 4)
    cells = tiles.reshape(*tiles.shape[:-3], 9, 2)
    gathered = np.take_along_axis(cells, best[..., None, None], axis=-2)[..., 0, :]
    center_lagged_source = cells[..., 4, :]
    features = []
    for lag in UPWIND_LAG_HOURS:
        if lag >= hours:
            features.append(np.full(center_speed.shape, np.nan))
            continue
        shifted_up = np.full_like(gathered, np.nan)
        shifted_up[..., lag:, :] = gathered[..., :-lag, :]
        shifted_center = np.full_like(center_lagged_source, np.nan)
        shifted_center[..., lag:, :] = center_lagged_source[..., :-lag, :]
        up_speed = np.hypot(shifted_up[..., 0], shifted_up[..., 1])
        center_lag_speed = np.hypot(shifted_center[..., 0], shifted_center[..., 1])
        reference = np.where(np.isfinite(up_speed), up_speed, center_lag_speed)
        features.append(np.where(np.isfinite(center_speed), reference - center_speed, np.nan))
    return np.stack(features, axis=-1)


def _load_spatial_tiles(snapshot, grid, first, stop, lead_day):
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
    digest = hashlib.sha256(json.dumps(rows, default=str, separators=(",", ":")).encode()).hexdigest()
    return tiles, digest


def load_spatial_context(snapshot, grid, first, stop, lead_day):
    tiles, digest = _load_spatial_tiles(snapshot, grid, first, stop, lead_day)
    features = spatial_wind_features(tiles)
    if not np.isfinite(features).any():
        raise ValueError(f"No issue-safe spatial weather for D+{lead_day}")
    return features, digest


def load_upwind_lag_context(snapshot, grid, first, stop, lead_day):
    tiles, digest = _load_spatial_tiles(snapshot, grid, first, stop, lead_day)
    features = upwind_lag_features(tiles)
    if not np.isfinite(features).any():
        raise ValueError(f"No issue-safe upwind lag weather for D+{lead_day}")
    return features, digest

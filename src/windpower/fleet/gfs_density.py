"""Dry-air density and stability proxies from issued 18Z forecasts."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from windpower.fleet.data import DAY, GFS_CONTEXT_HOURS, GFS_SEVEN_DAY_TABLE, local_database
from windpower.fleet.gfs_laf import issued_context

DRY_AIR_GAS_CONSTANT = 287.05


def density_channels(raw):
    temperature, pressure, solar, u, v = np.moveaxis(raw, -1, 0)
    kelvin = temperature + 273.15
    density = np.divide(pressure, DRY_AIR_GAS_CONSTANT * kelvin,
                        out=np.full_like(kelvin, np.nan), where=(kelvin > 0) & (pressure > 0))
    energy_flux = .5 * density * np.hypot(u, v) ** 3
    radiation = np.log1p(np.maximum(solar, 0.))
    temperature_change = np.full_like(temperature, np.nan)
    temperature_change[..., 3:] = temperature[..., 3:] - temperature[..., :-3]
    return np.stack((density, energy_flux, radiation, temperature_change), axis=-1)


def load_density_context(snapshot, grid, first, stop, lead_day):
    offset = lead_day - 1
    lead0 = 22 + 24 * offset
    with local_database().connect() as db, db.connection.cursor() as cursor:
        rows = cursor.execute(f"""
            SELECT issued_at,lead_hour,public_at,grib_key,grib_etag,temperature_2m,pressure_surface,
                   downward_short_wave_radiation_flux_surface,wind_u_100m,wind_v_100m
            FROM {GFS_SEVEN_DAY_TABLE}
            WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s AND cycle=18
                  AND target_day >= %s AND target_day < %s AND lead_hour >= %s AND lead_hour < %s
            ORDER BY issued_at,lead_hour
        """, (snapshot, *grid, first - offset * DAY, stop - offset * DAY,
              lead0 + GFS_CONTEXT_HOURS.start, lead0 + GFS_CONTEXT_HOURS.stop)).fetchall()
    features = density_channels(issued_context(rows, first, stop, lead_day, 18, 5))
    if not np.isfinite(features).any():
        raise ValueError(f"No issue-safe 18Z thermodynamic context for D+{lead_day}")
    digest = hashlib.sha256(json.dumps(rows, default=str, separators=(",", ":")).encode()).hexdigest()
    return features, digest

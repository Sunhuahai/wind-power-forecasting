"""Dual-timescale seasonal-kernel training sample weighting for fleet models."""
from __future__ import annotations

from datetime import date
import math

import numpy as np

TEMPORAL_WEIGHT_KEYS = (
    "tau_fast_days", "tau_slow_days", "season_sigma_days", "season_beta", "floor_mix",
)
OPTIONAL_TEMPORAL_WEIGHT_KEYS = ("fast_weight",)


def validate_temporal_weighting(settings: dict) -> dict:
    """Validate and return the registered dual-timescale weighting parameters."""
    if not isinstance(settings, dict):
        raise ValueError("temporal_sample_weighting must be an object")
    missing = [key for key in TEMPORAL_WEIGHT_KEYS if key not in settings]
    registered = TEMPORAL_WEIGHT_KEYS + OPTIONAL_TEMPORAL_WEIGHT_KEYS
    extra = [key for key in settings if key not in registered]
    if missing or extra:
        raise ValueError("temporal_sample_weighting requires tau_fast_days, tau_slow_days, "
                         "season_sigma_days, season_beta and floor_mix, with optional fast_weight")
    values = {}
    for key in registered:
        if key not in settings:
            values[key] = 1.0
            continue
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"temporal_sample_weighting.{key} must be a finite number")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"temporal_sample_weighting.{key} must be finite")
        values[key] = value
    if values["tau_fast_days"] <= 0 or values["tau_slow_days"] <= 0 or values["season_sigma_days"] <= 0:
        raise ValueError("Temporal weighting time scales must be positive")
    if values["season_beta"] < 0:
        raise ValueError("Temporal weighting season_beta must be nonnegative")
    if values["fast_weight"] < 0:
        raise ValueError("Temporal weighting fast_weight must be nonnegative")
    if not 0.0 <= values["floor_mix"] <= 1.0:
        raise ValueError("Temporal weighting floor_mix must be within [0.0, 1.0]")
    return values


def temporal_sample_weight(day_indices, cutoff_day: int, origin: date, settings: dict) -> np.ndarray:
    """Return mean-one temporal weights for target day offsets relative to a training cutoff.

    ``cutoff_day`` is the latest target-day offset included in the training window
    for that fold. Only target dates and the cutoff are used, so no future
    observation or label can enter the weights.
    """
    parameters = validate_temporal_weighting(settings)
    days = np.asarray(day_indices, dtype=np.int64)
    cutoff = int(cutoff_day)
    age = np.maximum(0, cutoff - days).astype(float)
    epoch = np.datetime64(origin, "D")
    dates = epoch + days.astype("timedelta64[D]")
    cutoff_date = epoch + np.timedelta64(cutoff, "D")

    def day_of_year(values):
        return (values - values.astype("datetime64[Y]")).astype(int) + 1

    doy = day_of_year(dates)
    cutoff_doy = int(day_of_year(cutoff_date))
    difference = np.abs(doy - cutoff_doy)
    cyclic_distance = np.minimum(difference, 365.25 - difference)
    kernel = np.exp(-(cyclic_distance ** 2) / (2.0 * parameters["season_sigma_days"] ** 2))
    raw = (parameters["fast_weight"] * np.exp(-age / parameters["tau_fast_days"])
           + parameters["season_beta"] * kernel * np.exp(-age / parameters["tau_slow_days"]))
    if not np.isfinite(raw).all() or raw.mean() <= 0:
        raise ValueError("Temporal sample weights require finite positive raw weights")
    mixed = (1.0 - parameters["floor_mix"]) * (raw / raw.mean()) + parameters["floor_mix"]
    return mixed.astype(float)

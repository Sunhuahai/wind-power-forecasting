"""Chronological, site-specific correction of ensemble wind with nacelle observations."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from lightgbm import LGBMRegressor

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.evaluation.guangxi import CAPACITY_FLOOR_FRACTION
from windpower.fleet.data import GFS_CONTEXT_HOURS, training_capacity_kw
from windpower.fleet.features import fleet_hourly_wind
from windpower.fleet.models import _run_sequence_worker


def low_power_targets(power, folds, days):
    """Fraction below the scoring floor. Each fold has its own past-only capacity."""
    if power is None or power.ndim != 2 or len(power) != days * STEPS_PER_DAY:
        raise ValueError("Expected aligned turbine power for the site risk head")
    hourly = power.sum(axis=1).reshape(days, 24, -1)
    targets = np.full((len(folds), days, 24), np.nan, dtype=np.float32)
    capacities = []
    for i, (left, stop, _, _) in enumerate(folds):
        past = hourly[left:stop]
        capacity = training_capacity_kw(past)
        capacities.append(capacity)
        fraction = (past < CAPACITY_FLOOR_FRACTION * capacity).mean(axis=-1)
        targets[i, left:stop] = np.where(np.isfinite(past).all(axis=-1), fraction, np.nan)
    return targets, capacities


def fit_site_wind(ifs, analogue, nacelle, windows, settings, *, wind_grid=None, power=None):
    """Fit the hourly observed-minus-ensemble residual on earlier target days only."""
    days = len(ifs)
    if (ifs.shape != (days, 36, 12) or analogue.shape != (days, 36, 1)
            or len(nacelle) != days * STEPS_PER_DAY or not windows):
        raise ValueError("Expected aligned IFS point, spatial, analogue and nacelle data with time folds")
    # The diurnal cycle and upstream gradients describe terrain-dependent local flow.
    phase = np.asarray(GFS_CONTEXT_HOURS) * (2 * np.pi / 24)
    clock = np.broadcast_to(np.stack((np.sin(phase), np.cos(phase)), axis=1), (days, 36, 2))
    features = np.concatenate((ifs, analogue, clock), axis=-1)
    speed = ifs[..., 2]
    target = fleet_hourly_wind(nacelle) - speed[:, 6:30]
    risk = settings["params"].get("low_power_risk", False)
    output = np.full((days, 36, 2 if risk else 1), np.nan)
    records, folds = [], []
    params = settings["params"]
    previous = 0
    for window in windows:
        bounds = (window.training.start, window.training.stop, window.prediction.start, window.prediction.stop)
        left, stop, first, right = (n // STEPS_PER_DAY for n in bounds)
        if (any(n % STEPS_PER_DAY for n in bounds) or not 0 <= left < stop < first < right <= days
                or first < previous):
            raise ValueError("Site wind folds require complete days, a full gap and ordered predictions")
        training = slice(left, stop)
        observed = np.isfinite(target[training])
        if not observed.any():
            raise ValueError("No complete fleet hours for site wind training")
        folds.append((left, stop, first, right))
        records.append({"training_stop_day_exclusive": stop, "training_hours": int(observed.sum()),
                        "first_day": first, "stop_day_exclusive": right})
        previous = right
    if settings["type"] == "graph":
        if wind_grid is None or wind_grid.shape != (days, 36, 9, 2):
            raise ValueError("Site graph requires a 3×3 U/V forecast for every issue")
        arrays = {"wind": wind_grid, "features": features, "target": target, "windows": np.asarray(folds)}
        if risk:
            arrays["low_power"], capacities = low_power_targets(power, folds, days)
            for record, capacity in zip(records, capacities, strict=True):
                record["risk_capacity_kw"] = capacity
        result = _run_sequence_worker(os.environ.get("WINDPOWER_TORCH_PYTHON", sys.executable),
                                      "site_graph_network.py", params, arrays)
        if risk:
            probabilities = result["risk"]
            for _, _, first, right in folds:
                if not np.isfinite(probabilities[first:right]).all():
                    raise ValueError("Non-finite low-power risk")
            output[..., 1] = np.where(np.isfinite(speed), probabilities, np.nan)
        residual = result["predictions"]
        records[0]["graph"] = json.loads(result["runtime"].item())
    else:
        residual = np.full_like(speed, np.nan)
        for left, stop, first, right in folds:
            observed = np.isfinite(target[left:stop])
            model = LGBMRegressor(**params)
            model.fit(features[left:stop, 6:30][observed], target[left:stop][observed])
            x = features[first:right]
            residual[first:right] = model.booster_.predict(x.reshape(-1, x.shape[-1]), num_threads=1).reshape(x.shape[:2])
    for _, _, first, right in folds:
        if not np.isfinite(residual[first:right]).all():
            raise ValueError("Non-finite site wind correction")
    output[..., 0] = np.maximum(0., speed + residual)
    return output, records

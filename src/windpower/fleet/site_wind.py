"""Chronological, site-specific correction of ensemble wind with nacelle observations."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.evaluation.guangxi import CAPACITY_FLOOR_FRACTION
from windpower.fleet.data import D1_CUTOFF, GFS_CONTEXT_HOURS, training_capacity_kw
from windpower.fleet.features import RULES, fleet_hourly_wind, physical_interval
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


def _deviation_features(features, ifs, params):
    """Optional physical descriptors for per-turbine wind deviations.

    Direction unit vector separates wind heading from speed. Two-hour wind
    tendency uses only issued context hours around each target hour.
    """
    extras = []
    direction = bool(params.get("deviation_direction", False))
    trend = bool(params.get("deviation_trend", False))
    if not direction and not trend:
        return features
    u, v, speed = ifs[..., 0], ifs[..., 1], ifs[..., 2]
    if direction:
        usable = np.isfinite(speed) & (speed > 0.)
        u_dir = np.divide(u, speed, out=np.full_like(u, np.nan), where=usable)
        v_dir = np.divide(v, speed, out=np.full_like(v, np.nan), where=usable)
        extras.extend((u_dir[..., None], v_dir[..., None]))
    if trend:
        delta = np.full((*ifs.shape[:2], 3), np.nan)
        # Target hours 06:00–29:00 always have valid neighbours inside the 36h context.
        delta[:, 1:-1, 0] = u[:, 2:] - u[:, :-2]
        delta[:, 1:-1, 1] = v[:, 2:] - v[:, :-2]
        delta[:, 1:-1, 2] = speed[:, 2:] - speed[:, :-2]
        extras.append(delta)
    return np.concatenate((features, *extras), axis=-1)


def _deviation_gate(deviation, base_wind, params):
    """Shrink noisy per-turbine deviations under low forecast wind (OOF prior)."""
    gate = params.get("deviation_low_wind")
    if not gate:
        return deviation
    threshold, scale = float(gate["threshold_ms"]), float(gate["scale"])
    if not (np.isfinite(threshold) and threshold >= 0. and 0. <= scale <= 1.):
        raise ValueError("Invalid low-wind deviation gate")
    low = np.isfinite(base_wind) & (base_wind < threshold)
    factor = np.where(low, scale, 1.0)
    return deviation * factor[..., None]


def _turbine_analogue(ifs, hourly, issue_days_before=1):
    """Historical per-turbine relative wind residual under similar forecast vectors.

    Mirrors the causal 28-day analogue rule of the fleet correction, but keeps
    each turbine's residual and demeans across turbines at every hour.
    """
    days = len(ifs)
    turbines = hourly.shape[2]
    history = ifs[:, 6:30, :3].reshape(-1, 3)
    residual = (hourly - ifs[:, 6:30, 2][..., None]).reshape(days * 24, turbines)
    out = np.full((days, len(GFS_CONTEXT_HOURS), turbines), np.nan)
    for day in range(issue_days_before, days):
        end = (day - issue_days_before) * 24 + D1_CUTOFF.hour
        past = slice(max(0, end - 28 * 24), end)
        if past.stop <= past.start:
            continue
        delta = ifs[day, :, None, :2] - history[None, past, :2]
        similar = np.square(delta).sum(axis=-1) <= 2.0 ** 2
        values = residual[past]
        valid = similar[:, :, None] & np.isfinite(values)[None, :, :]
        count = valid.sum(axis=1)
        total = np.where(valid, values[None, :, :], 0.).sum(axis=1)
        bias = np.divide(total, count, out=np.full(total.shape, np.nan), where=count >= 6)
        good = np.isfinite(bias)
        mean = np.divide(
            np.where(good, bias, 0.).sum(axis=1, keepdims=True),
            good.sum(axis=1, keepdims=True),
            out=np.full((len(bias), 1), np.nan),
            where=good.any(axis=1, keepdims=True),
        )
        out[day] = np.where(good, bias - mean, np.nan)
    return out


SECTOR_COUNT = 12
SECTOR_WIDTH_DEG = 30.0
SECTOR_SMOOTHING = (0.2, 0.6, 0.2)
SECTOR_SHRINK_SAMPLES = 50.0


def _wind_from_direction(ifs):
    """Meteorological direction (degrees) the issued wind comes from."""
    u, v = ifs[..., 0], ifs[..., 1]
    usable = np.isfinite(u) & np.isfinite(v) & ((u != 0.) | (v != 0.))
    with np.errstate(invalid="ignore"):
        direction = np.degrees(np.arctan2(-u, -v)) % 360.
    return np.where(usable, direction, np.nan)


def _sector_terrain_lookup(ifs, hourly):
    """Fit a per-turbine 12-sector terrain wind-speed ratio lookup on one training fold.

    ``hourly`` is only the fold's observed nacelle wind, demeaned as a ratio to
    the complete ten-turbine mean. Sectors are circularly smoothed with
    ``[0.2, 0.6, 0.2]`` and empirically Bayes shrunk to 1.0 by sector count.
    """
    if (ifs.ndim != 3 or hourly.ndim != 3 or ifs.shape[0] != hourly.shape[0]
            or ifs.shape[1] != 36 or hourly.shape[1] != 24 or ifs.shape[2] < 2):
        raise ValueError("Sector terrain lookup requires aligned issued direction and hourly nacelle data")
    turbines = hourly.shape[2]
    fleet_mean = hourly.mean(axis=2, keepdims=True)
    ratio = np.divide(hourly, fleet_mean, out=np.full_like(hourly, np.nan),
                      where=np.isfinite(hourly) & np.isfinite(fleet_mean) & (fleet_mean > 0.))
    direction = _wind_from_direction(ifs[:, 6:30])
    valid = np.isfinite(direction)
    sector = np.zeros(direction.shape, dtype=int)
    sector[valid] = np.floor((direction[valid] % 360.) / SECTOR_WIDTH_DEG).astype(int) % SECTOR_COUNT
    sums = np.zeros((turbines, SECTOR_COUNT), dtype=float)
    counts = np.zeros((turbines, SECTOR_COUNT), dtype=float)
    for turbine in range(turbines):
        usable = valid & np.isfinite(ratio[..., turbine])
        labels = sector[usable]
        np.add.at(sums[turbine], labels, ratio[..., turbine][usable])
        np.add.at(counts[turbine], labels, 1.)
    means = np.divide(sums, counts, out=np.ones_like(sums), where=counts > 0.)
    left, center, right = SECTOR_SMOOTHING
    smoothed = (left * np.roll(means, 1, axis=-1) + center * means
                + right * np.roll(means, -1, axis=-1))
    weight = counts / (counts + SECTOR_SHRINK_SAMPLES)
    lookup = 1. + weight * (smoothed - 1.)
    return lookup, counts


def _sector_terrain_features(ifs, base_wind, lookup):
    """Project a fitted fold lookup onto issued directions as speedup and wind prior."""
    days = len(ifs)
    turbines = lookup.shape[0]
    direction = _wind_from_direction(ifs)
    valid = np.isfinite(direction)
    sector = np.zeros(direction.shape, dtype=int)
    sector[valid] = np.floor((direction[valid] % 360.) / SECTOR_WIDTH_DEG).astype(int) % SECTOR_COUNT
    speedup = np.full((days, 36, turbines), np.nan)
    for turbine in range(turbines):
        speedup[..., turbine] = np.where(valid, lookup[turbine, sector], np.nan)
    base = base_wind[..., 0] if base_wind.ndim == 3 else base_wind
    if base.shape != (days, 36):
        raise ValueError("Sector terrain base wind must align to the daily 36-hour context")
    prior = speedup * base[..., None]
    return speedup, prior


def _deviation_predictions(features, deviation_target, folds, params, clean_params, *, turbine_features=None,
                           ifs=None, hourly=None, base_wind=None):
    """Per-turbine wind deviations per fold, demeaned across turbines (NaN outside prediction folds)."""
    days = features.shape[0]
    turbines = deviation_target.shape[2]
    predicted_all = np.full((days, 36, turbines), np.nan)
    ridge_deviation = params.get("deviation_model", "lightgbm") == "ridge"
    terrain = bool(params.get("sector_terrain_speedup", False))
    if terrain and (ifs is None or hourly is None or base_wind is None):
        raise ValueError("Sector terrain speedup requires issued direction, nacelle wind and base wind")
    for left, stop, first, right in folds:
        predicted = np.full((right - first, 36, turbines), np.nan)
        extra = turbine_features
        if extra is not None and extra.ndim == 3:
            extra = extra[..., None]
        if terrain:
            lookup, _ = _sector_terrain_lookup(ifs[left:stop], hourly[left:stop])
            speedup, prior = _sector_terrain_features(ifs, base_wind, lookup)
            fold_terrain = np.stack((speedup, prior), axis=-1)
            extra = fold_terrain if extra is None else np.concatenate((extra, fold_terrain), axis=-1)
        for turbine in range(turbines):
            labels = deviation_target[left:stop, :, turbine]
            observed = np.isfinite(labels)
            if not observed.any():
                raise ValueError("No complete per-turbine wind hours for site wind training")
            base = (features if extra is None
                    else np.concatenate((features, extra[..., turbine, :]), axis=-1))
            x = base[first:right]
            if ridge_deviation:
                model = make_pipeline(
                    SimpleImputer(strategy="median"), StandardScaler(),
                    Ridge(alpha=params.get("deviation_ridge_alpha", 1.0)))
                model.fit(base[left:stop, 6:30][observed], labels[observed])
                predicted[:, :, turbine] = model.predict(
                    x.reshape(-1, x.shape[-1])).reshape(x.shape[:2])
            else:
                estimates = []
                for seed in params.get("deviation_seeds", [clean_params["random_state"]]):
                    model = LGBMRegressor(**{**clean_params, "random_state": int(seed)})
                    model.fit(base[left:stop, 6:30][observed], labels[observed])
                    estimates.append(model.booster_.predict(
                        x.reshape(-1, x.shape[-1]), num_threads=1).reshape(x.shape[:2]))
                predicted[:, :, turbine] = np.mean(estimates, axis=0)
        predicted -= predicted.mean(axis=2, keepdims=True)
        predicted_all[first:right] = predicted
    return predicted_all


def fit_site_wind(ifs, analogue, nacelle, windows, settings, *, wind_grid=None, power=None,
                  issue_days_before=1):
    """Fit the hourly observed-minus-ensemble residual on earlier target days only."""
    days = len(ifs)
    if (ifs.ndim != 3 or ifs.shape[0] != days or ifs.shape[1] != 36 or ifs.shape[2] < 6
            or analogue.shape != (days, 36, 1)
            or len(nacelle) != days * STEPS_PER_DAY or not windows
            or type(issue_days_before) is not int or issue_days_before < 1):
        raise ValueError("Expected aligned IFS point, spatial, analogue and nacelle data with time folds")
    # The diurnal cycle and upstream gradients describe terrain-dependent local flow.
    phase = np.asarray(GFS_CONTEXT_HOURS) * (2 * np.pi / 24)
    clock = np.broadcast_to(np.stack((np.sin(phase), np.cos(phase)), axis=1), (days, 36, 2))
    features = np.concatenate((ifs, analogue, clock), axis=-1)
    speed = ifs[..., 2]
    target = fleet_hourly_wind(nacelle) - speed[:, 6:30]
    risk = settings["params"].get("low_power_risk", False)
    params = settings["params"]
    deviation_only = bool(params.get("deviation_only", False))
    deviation = bool(params.get("per_turbine_deviation", False)) or deviation_only
    flow_channels = bool(params.get("flow_channels", False))
    if deviation and settings["type"] not in ("lightgbm", "flow"):
        raise ValueError("Per-turbine wind deviations require the LightGBM or flow site wind model")
    if params.get("sector_terrain_speedup", False) and not deviation:
        raise ValueError("Sector terrain speedup requires per-turbine wind deviations")
    if flow_channels and settings["type"] != "lightgbm":
        raise ValueError("Flow quantile channels require the LightGBM site wind model")
    turbines = nacelle.shape[1]
    width = ((3 if settings["type"] == "flow" else (2 if risk else 1)) + (turbines if deviation else 0)
             + (3 if flow_channels else 0))
    output = np.full((days, 36, width), np.nan)
    records, folds = [], []
    deviation_target = None
    turbine_analogue = None
    if deviation:
        hourly = physical_interval(nacelle, RULES["wind_speed_physical_ms"]).reshape(
            days, 24, STEPS_PER_DAY // 24, turbines).mean(axis=2)
        deviation_target = hourly - hourly.mean(axis=2, keepdims=True)
        if params.get("deviation_analogue", False):
            turbine_analogue = _turbine_analogue(ifs, hourly, issue_days_before)
    deviation_features = _deviation_features(features, ifs, params) if deviation else features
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
    elif settings["type"] == "flow":
        arrays = {"features": features, "target": target, "windows": np.asarray(folds)}
        result = _run_sequence_worker(os.environ.get("WINDPOWER_TORCH_PYTHON", sys.executable),
                                      "site_flow_network.py", params, arrays)
        residual_quantiles = result["quantiles"]
        residual = residual_quantiles[..., 1]
        for _, _, first, right in folds:
            output[first:right, :, :3] = np.maximum(
                0., speed[first:right][..., None] + residual_quantiles[first:right])
        if deviation:
            deviation_params = {"n_estimators": 64, "num_leaves": 8, "learning_rate": 0.05,
                                "min_child_samples": 60, "random_state": params["random_state"],
                                "n_jobs": 1, "verbosity": -1} | params.get("deviation_lgbm", {})
            predicted = _deviation_predictions(deviation_features, deviation_target, folds, params, deviation_params,
                                               turbine_features=turbine_analogue, ifs=ifs, hourly=hourly,
                                               base_wind=analogue[..., 0] if deviation_only else speed)
            for _, _, first, right in folds:
                base = speed[first:right] + residual[first:right]
                corrected = np.maximum(0., base[..., None]
                                       + _deviation_gate(predicted[first:right], base, params))
                if (~np.isfinite(corrected) & np.isfinite(speed[first:right][..., None])).any():
                    raise ValueError("Non-finite per-turbine site wind correction")
                output[first:right, :, 3:3 + turbines] = corrected
        records[0]["flow"] = json.loads(result["runtime"].item())
    else:
        clean_params = {key: value for key, value in params.items()
                        if key not in ("per_turbine_deviation", "deviation_only", "low_power_risk",
                                       "deviation_model", "deviation_ridge_alpha", "deviation_seeds",
                                       "deviation_direction", "deviation_trend", "deviation_analogue",
                                       "deviation_low_wind", "sector_terrain_speedup",
                                       "flow_channels", "flow", "deviation_lgbm")}
        risk_targets = None
        if risk:
            if power is None:
                raise ValueError("Low-power risk requires aligned turbine power")
            risk_targets, capacities = low_power_targets(power, folds, days)
            for record, capacity in zip(records, capacities, strict=True):
                record["risk_capacity_kw"] = capacity
        residual = np.full_like(speed, np.nan)
        predicted_all = (_deviation_predictions(deviation_features, deviation_target, folds, params, clean_params,
                                                turbine_features=turbine_analogue, ifs=ifs, hourly=hourly,
                                                base_wind=analogue[..., 0] if deviation_only else speed)
                         if deviation else None)
        flow_quantiles = None
        if flow_channels:
            flow_params = {"hidden_size": 64, "epochs": 40, "batch_days": 16, "learning_rate": 0.001,
                           "device": "cuda", "bins": 6, **params.get("flow", {}),
                           "random_state": params["random_state"]}
            flow_arrays = {"features": features, "target": target, "windows": np.asarray(folds)}
            flow_result = _run_sequence_worker(os.environ.get("WINDPOWER_TORCH_PYTHON", sys.executable),
                                               "site_flow_network.py", flow_params, flow_arrays)
            flow_quantiles = flow_result["quantiles"]
            records[0]["flow_channels"] = json.loads(flow_result["runtime"].item())
        for fold_index, (left, stop, first, right) in enumerate(folds):
            if deviation_only:
                output[first:right, :, 0] = np.maximum(0., analogue[first:right, :, 0])
            else:
                observed = np.isfinite(target[left:stop])
                model = LGBMRegressor(**clean_params)
                model.fit(features[left:stop, 6:30][observed], target[left:stop][observed])
                x = features[first:right]
                residual[first:right] = model.booster_.predict(
                    x.reshape(-1, x.shape[-1]), num_threads=1).reshape(x.shape[:2])
            if deviation:
                base = analogue[first:right, :, 0] if deviation_only else speed[first:right] + residual[first:right]
                corrected = np.maximum(0., base[..., None]
                                       + _deviation_gate(predicted_all[first:right], base, params))
                if (~np.isfinite(corrected) & np.isfinite(base[..., None])).any():
                    raise ValueError("Non-finite per-turbine site wind correction")
                start = 2 if risk else 1
                output[first:right, :, start:start + turbines] = corrected
            if flow_quantiles is not None:
                output[first:right, :, width - 3:] = np.maximum(
                    0., speed[first:right][..., None] + flow_quantiles[first:right])
            if risk_targets is not None:
                labels = risk_targets[fold_index, left:stop]
                observed = np.isfinite(labels)
                if not observed.any():
                    raise ValueError("No complete low-power risk hours for site wind training")
                model = LGBMRegressor(**clean_params)
                model.fit(features[left:stop, 6:30][observed], labels[observed])
                x = features[first:right]
                predicted_risk = model.booster_.predict(
                    x.reshape(-1, x.shape[-1]), num_threads=1).reshape(x.shape[:2])
                output[first:right, :, 1] = np.where(
                    np.isfinite(speed[first:right]), np.clip(predicted_risk, 0., 1.), np.nan)
    for _, _, first, right in folds:
        if not deviation_only and not np.isfinite(residual[first:right]).all():
            raise ValueError("Non-finite site wind correction")
    if not deviation_only and settings["type"] != "flow":
        output[..., 0] = np.maximum(0., speed + residual)
    return output, records

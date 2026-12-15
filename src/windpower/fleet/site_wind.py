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
from windpower.fleet.data import GFS_CONTEXT_HOURS, training_capacity_kw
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


def _deviation_predictions(features, deviation_target, folds, params, clean_params):
    """Per-turbine wind deviations per fold, demeaned across turbines (NaN outside prediction folds)."""
    days = features.shape[0]
    turbines = deviation_target.shape[2]
    predicted_all = np.full((days, 36, turbines), np.nan)
    ridge_deviation = params.get("deviation_model", "lightgbm") == "ridge"
    for left, stop, first, right in folds:
        predicted = np.full((right - first, 36, turbines), np.nan)
        for turbine in range(turbines):
            labels = deviation_target[left:stop, :, turbine]
            observed = np.isfinite(labels)
            if not observed.any():
                raise ValueError("No complete per-turbine wind hours for site wind training")
            x = features[first:right]
            if ridge_deviation:
                model = make_pipeline(
                    SimpleImputer(strategy="median"), StandardScaler(),
                    Ridge(alpha=params.get("deviation_ridge_alpha", 1.0)))
                model.fit(features[left:stop, 6:30][observed], labels[observed])
                predicted[:, :, turbine] = model.predict(
                    x.reshape(-1, x.shape[-1])).reshape(x.shape[:2])
            else:
                estimates = []
                for seed in params.get("deviation_seeds", [clean_params["random_state"]]):
                    model = LGBMRegressor(**{**clean_params, "random_state": int(seed)})
                    model.fit(features[left:stop, 6:30][observed], labels[observed])
                    estimates.append(model.booster_.predict(
                        x.reshape(-1, x.shape[-1]), num_threads=1).reshape(x.shape[:2]))
                predicted[:, :, turbine] = np.mean(estimates, axis=0)
        predicted -= predicted.mean(axis=2, keepdims=True)
        predicted_all[first:right] = predicted
    return predicted_all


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
    params = settings["params"]
    deviation_only = bool(params.get("deviation_only", False))
    deviation = bool(params.get("per_turbine_deviation", False)) or deviation_only
    flow_channels = bool(params.get("flow_channels", False))
    if deviation and settings["type"] not in ("lightgbm", "flow"):
        raise ValueError("Per-turbine wind deviations require the LightGBM or flow site wind model")
    if flow_channels and settings["type"] != "lightgbm":
        raise ValueError("Flow quantile channels require the LightGBM site wind model")
    turbines = nacelle.shape[1]
    width = ((3 if settings["type"] == "flow" else (2 if risk else 1)) + (turbines if deviation else 0)
             + (3 if flow_channels else 0))
    output = np.full((days, 36, width), np.nan)
    records, folds = [], []
    deviation_target = None
    if deviation:
        hourly = physical_interval(nacelle, RULES["wind_speed_physical_ms"]).reshape(
            days, 24, STEPS_PER_DAY // 24, turbines).mean(axis=2)
        deviation_target = hourly - hourly.mean(axis=2, keepdims=True)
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
            predicted = _deviation_predictions(features, deviation_target, folds, params, deviation_params)
            for _, _, first, right in folds:
                corrected = np.maximum(0., speed[first:right][..., None] + residual[first:right][..., None]
                                       + predicted[first:right])
                if (~np.isfinite(corrected) & np.isfinite(speed[first:right][..., None])).any():
                    raise ValueError("Non-finite per-turbine site wind correction")
                output[first:right, :, 3:3 + turbines] = corrected
        records[0]["flow"] = json.loads(result["runtime"].item())
    else:
        clean_params = {key: value for key, value in params.items()
                        if key not in ("per_turbine_deviation", "deviation_only", "low_power_risk",
                                       "deviation_model", "deviation_ridge_alpha", "deviation_seeds",
                                       "flow_channels", "flow", "deviation_lgbm")}
        risk_targets = None
        if risk:
            if power is None:
                raise ValueError("Low-power risk requires aligned turbine power")
            risk_targets, capacities = low_power_targets(power, folds, days)
            for record, capacity in zip(records, capacities, strict=True):
                record["risk_capacity_kw"] = capacity
        residual = np.full_like(speed, np.nan)
        predicted_all = (_deviation_predictions(features, deviation_target, folds, params, clean_params)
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
                corrected = np.maximum(0., base[..., None] + predicted_all[first:right])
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

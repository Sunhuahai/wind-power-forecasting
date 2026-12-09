"""Fit ten-turbine ultra-short models and calibrate persistence weights in forward folds."""
from __future__ import annotations

import json
import os

import numpy as np

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet.data import training_capacity_kw
from windpower.fleet.experiment_training import DayAheadForecast, training_oof_schedule
from windpower.fleet.joint_rolling_network import train_joint_rolling
from windpower.fleet.models import _masked_standardizer, _run_sequence_worker, fit_fleet_blend


def joint_issue_inputs(power, issues, lags, capacity):
    """Build turbine histories from completed, strictly pre-issue SCADA samples."""
    lags = np.asarray(lags)
    if np.any(lags <= 0) or np.any(issues < lags.max()):
        raise ValueError("Joint SCADA inputs require observed slots strictly before issue")
    slots = issues[:, None] - lags
    raw = power[slots].transpose(0, 2, 1)
    observed = np.isfinite(raw)
    history = np.concatenate((np.where(observed, raw / capacity[:, None], 0.), observed), axis=-1)
    phase = 2 * np.pi * (issues % STEPS_PER_DAY) / STEPS_PER_DAY
    clock = np.column_stack((np.sin(phase), np.cos(phase)))
    latest = raw[..., 0]
    return history, clock, latest


def rolling_soft_blend(persistence, modeled, alpha):
    """Apply a training-fitted model weight to each lead on the common issue grid."""
    alpha = alpha[:, None, None]
    blend = persistence + alpha * (modeled - persistence)
    keep_persistence = (alpha == 0.) | ~np.isfinite(modeled)
    return np.where(keep_persistence, persistence, np.where(alpha == 1., modeled, blend))


def _joint_examples(power, period, horizons, lags, stride):
    issues = np.arange(max(max(lags), period.start), period.stop - horizons[-1], stride)
    target_rows = issues[:, None] + horizons
    labels = power[target_rows].transpose(0, 2, 1)
    usable = np.isfinite(labels).any(axis=(1, 2)) & np.isfinite(power[issues - 1]).any(axis=1)
    return issues[usable], labels[usable], target_rows[usable] // STEPS_PER_DAY


def _joint_window(config, power, weather, window, horizons):
    product = config.document["product"]
    lags = product["lags"]
    stride = product["training_issue_stride"]
    train, labels, target_days = _joint_examples(power, window.training, horizons, lags, stride)
    if not len(train):
        raise ValueError("No eligible labels in the registered joint rolling training window")
    infer = np.arange(max(max(lags), window.prediction.start - horizons[-1]), window.prediction.stop)
    scada_train = power[window.training]
    capacity = np.array([training_capacity_kw(series) for series in scada_train.T])
    arrays = {
        "capacity": capacity.astype(np.float32),
        "fleet_capacity": np.float32(training_capacity_kw(scada_train.sum(axis=1))),
        "labels": labels.astype(np.float32),
        "issue_days": train // STEPS_PER_DAY,
        "target_days": target_days,
    }
    standardize_wind = _masked_standardizer(weather[train], (0, 1))
    parts = [("train", train), ("future", infer)]
    model = config.document["model"]
    settings = model["params"]
    inner = window.inner_validation
    if inner is not None:
        if inner.start - window.training.stop < STEPS_PER_DAY or inner.stop > infer[0]:
            raise ValueError("Joint rolling early stopping requires a full training gap before the inner fold")
        issues, inner_labels, inner_days = _joint_examples(power, inner, horizons, lags, stride)
        if not len(issues):
            raise ValueError("No eligible labels in the joint rolling inner fold")
        arrays.update(inner_labels=inner_labels.astype(np.float32), inner_target_days=inner_days)
        parts.append(("inner", issues))
        settings = settings | {"early_stopping_rounds": model["early_stopping"]["rounds"]}
    for name, indices in parts:
        history, clock, latest = joint_issue_inputs(power, indices, lags, capacity)
        arrays[f"{name}_history"] = history.astype(np.float32)
        arrays[f"{name}_clock"] = clock.astype(np.float32)
        arrays[f"{name}_latest"] = np.where(np.isfinite(latest), latest, 0.).astype(np.float32)
        arrays[f"{name}_wind"] = standardize_wind(weather[indices])
    if python := os.environ.get("WINDPOWER_TORCH_PYTHON"):
        result = _run_sequence_worker(python, "joint_rolling_network.py", settings, arrays)
        predictions, runtime = result["predictions"], json.loads(result["runtime"].item())
    else:
        predictions, runtime = train_joint_rolling(arrays, settings)
    latest = power[infer - 1]
    predictions = np.where(np.isfinite(latest[..., None]), predictions, np.nan)
    record = {
        "last_training_target_index_exclusive": window.training.stop,
        "last_training_issue_index": int(train[-1]),
        "first_prediction_issue_index": int(infer[0]),
        "training_issues": len(train),
        "network_runtime": runtime,
    }
    if inner is not None:
        record.update(inner_validation_start_index=inner.start, inner_validation_stop_exclusive=inner.stop)
    return infer, latest, predictions, record


def _forecast_maps(config, power, weather, schedule, horizons):
    first, stop = schedule[0].prediction.start, schedule[-1].prediction.stop
    modeled = np.full((len(horizons), stop - first, power.shape[1]), np.nan)
    persistence = np.full_like(modeled, np.nan)
    records = []
    for window in schedule:
        issues, latest, curves, fit = _joint_window(config, power, weather, window, horizons)
        for index, horizon in enumerate(horizons):
            targets = issues + horizon
            inside = (targets >= window.prediction.start) & (targets < window.prediction.stop)
            persistence[index, targets[inside] - first] = latest[inside]
            modeled[index, targets[inside] - first] = curves[inside, :, index]
        records.append(fit)
    return persistence, modeled, records


def calibrate_joint_weights(config, power, weather, horizons):
    settings = config.document["product"]["lead_blend"]
    folds = training_oof_schedule(config, settings["block_days"], settings["folds"])
    first, stop = folds[0].prediction.start, folds[-1].prediction.stop
    persistence, modeled, records = _forecast_maps(config, power, weather, folds, horizons)
    actual = power.sum(axis=1)
    capacity = training_capacity_kw(actual[:stop])
    baseline, joint = persistence.sum(axis=-1), modeled.sum(axis=-1)
    weights, days = [], []
    for plain, forecast in zip(baseline, joint, strict=True):
        weight, coverage = fit_fleet_blend(actual[first:stop], np.column_stack((plain, forecast)), capacity)
        weights.append(float(weight[1]))
        days.append(coverage)
    return np.array(weights), {"model_weight_by_lead": weights, "common_complete_days_by_lead": days,
                               "forward_fits": records}


def fit_ultra_joint(config, power, schedule, weather, leads, horizons):
    settings = config.document["product"]["lead_blend"]
    if "frozen_alpha" in settings:
        alpha = np.asarray(settings["frozen_alpha"])
        calibration = {"model_weight_by_lead": alpha.tolist(), "weight_source": settings["weight_source"]}
    else:
        alpha, calibration = calibrate_joint_weights(config, power, weather, horizons)
    baseline, modeled, records = _forecast_maps(config, power, weather, schedule, horizons)
    forecasts = rolling_soft_blend(baseline, modeled, alpha)
    records[0]["lead_blend_calibration"] = calibration
    first, stop = schedule[0].prediction.start, schedule[-1].prediction.stop
    results = {}
    for lead, forecast in zip(leads, forecasts, strict=True):
        points = np.full_like(power, np.nan)
        points[first:stop] = forecast
        results[lead] = DayAheadForecast(points, None, records)
    return results

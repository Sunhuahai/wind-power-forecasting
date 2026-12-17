"""Fit ten-turbine ultra-short models and calibrate persistence weights in forward folds."""
from __future__ import annotations

import json
import os

import numpy as np

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet.curtailment import TURBINE_NOMINAL_KW, WIND_CENTERS, curtailment_weights, fit_healthy_power_curve
from windpower.fleet.data import training_capacity_kw
from windpower.fleet.experiment_training import DayAheadForecast, training_oof_schedule
from windpower.fleet.joint_rolling_network import train_joint_rolling
from windpower.fleet.models import _masked_standardizer, _run_sequence_worker, fit_fleet_blend
from windpower.fleet.temporal_weighting import temporal_sample_weight


PHYSICAL_LAGS = {"nacelle": np.array([1, 2, 3, 6]), "pitch_mean": np.array([1, 2, 3]),
                 "rotor_rpm": np.array([1, 2, 3])}
WEATHER_REFERENCES = ("gfs_reference", "ifs_reference", "gefs_reference")


def turbine_displacements_km(coordinates, turbines):
    """Query-minus-key offsets in the local east/north tangent plane."""
    lat, lon = np.deg2rad([coordinates[name] for name in turbines]).T
    east, north = lon * np.cos(lat.mean()), lat
    xy = 6371.0088 * np.column_stack((east, north))
    return (xy[:, None] - xy[None, :]).astype(np.float32)


def issue_physical_history(physical, issues):
    if np.any(issues < max(PHYSICAL_LAGS[name][-1] for name in physical if name not in WEATHER_REFERENCES)):
        raise ValueError("Joint physical SCADA inputs require pre-issue history")
    channels = [values[issues[:, None] - PHYSICAL_LAGS[name]].transpose(0, 2, 1)
                for name, values in physical.items() if name not in WEATHER_REFERENCES]
    for reference in WEATHER_REFERENCES:
        if reference in physical:
            delta = physical["nacelle"][issues - 1] - physical[reference][issues, None]
            channels.append(delta[..., None])
    return np.concatenate(channels, axis=-1)


def _trend_channels(raw, issues, lags, capacity, physical):
    """Causal per-step power/wind slopes over the last 20 and 50 minutes, plus fleet slope."""
    lag_index = {int(lag): index for index, lag in enumerate(np.asarray(lags))}
    if not {1, 3, 6} <= lag_index.keys():
        raise ValueError("Trend channels require lags 1, 3 and 6")
    normalized = raw / capacity[:, None]
    blocks = []
    for far in (3, 6):
        pair = np.stack((normalized[..., lag_index[1]], normalized[..., lag_index[far]]), axis=-1)
        known = np.isfinite(pair).all(axis=-1)
        slope = np.where(known, (pair[..., 0] - pair[..., 1]) / (far - 1), 0.)
        blocks.extend((slope[..., None], known[..., None].astype(np.float32)))
    if physical is not None and "nacelle" in physical:
        wind = physical["nacelle"]
        for far in (3, 6):
            pair = np.stack((wind[issues - 1], wind[issues - far]), axis=-1)
            known = np.isfinite(pair).all(axis=-1)
            slope = np.where(known, (pair[..., 0] - pair[..., 1]) / (far - 1) / 3., 0.)
            blocks.extend((slope[..., None], known[..., None].astype(np.float32)))
    else:
        blocks.extend((np.zeros((*raw.shape[:2], 1), np.float32), np.zeros((*raw.shape[:2], 1), np.float32),
                       np.zeros((*raw.shape[:2], 1), np.float32), np.zeros((*raw.shape[:2], 1), np.float32)))
    latest_pair = np.stack((normalized[..., lag_index[1]], normalized[..., lag_index[6]]), axis=-1)
    pair_finite = np.isfinite(latest_pair)
    counts = pair_finite.sum(axis=1)
    means = np.where(counts > 0,
                     np.where(pair_finite, latest_pair, 0.).sum(axis=1) / np.maximum(counts, 1), np.nan)
    fleet_known = np.isfinite(means).all(axis=-1)
    fleet_slope = np.where(fleet_known, (means[:, 0] - means[:, 1]) / 5., 0.)
    blocks.extend((np.broadcast_to(fleet_slope[:, None, None], (*raw.shape[:2], 1)),
                   np.broadcast_to(fleet_known[:, None, None].astype(np.float32), (*raw.shape[:2], 1))))
    return np.concatenate(blocks, axis=-1).astype(np.float32)


def joint_issue_inputs(power, issues, lags, capacity, *, physical=None, standardize_physical=None, power_curves=None,
                       trend_channels=False):
    """Build turbine histories from completed, strictly pre-issue SCADA samples."""
    lags = np.asarray(lags)
    if np.any(lags <= 0) or np.any(issues < lags.max()):
        raise ValueError("Joint SCADA inputs require observed slots strictly before issue")
    slots = issues[:, None] - lags
    raw = power[slots].transpose(0, 2, 1)
    observed = np.isfinite(raw)
    history = np.concatenate((np.where(observed, raw / capacity[:, None], 0.), observed), axis=-1)
    if physical is not None:
        history = np.concatenate((history, standardize_physical(issue_physical_history(physical, issues))), axis=-1)
    phase = 2 * np.pi * (issues % STEPS_PER_DAY) / STEPS_PER_DAY
    clock = np.column_stack((np.sin(phase), np.cos(phase)))
    latest = raw[..., 0]
    if power_curves is not None:
        completed_power = power[issues - 1]
        completed_wind = physical["nacelle"][issues - 1]
        healthy = np.column_stack([np.interp(wind, WIND_CENTERS, curve)
                                   for wind, curve in zip(completed_wind.T, power_curves, strict=True)])
        known = np.isfinite(completed_power) & np.isfinite(completed_wind)
        availability = np.clip(completed_power / np.maximum(healthy, .1 * capacity), 0., 1.2)
        history = np.concatenate((history, np.stack((np.where(known, availability, 0.), known), axis=-1)), axis=-1)
    if trend_channels:
        history = np.concatenate((history, _trend_channels(raw, issues, lags, capacity, physical)), axis=-1)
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


def _training_health(config, power, training_nacelle, training, targets, labels):
    """Intersect the optimizer window with the original training interval before fitting."""
    original_stop = (config.windows.train_end_exclusive - config.windows.train_start).days * STEPS_PER_DAY
    left, right = training.start, min(training.stop, original_stop)
    settings = config.document["model"]["params"]
    turbines = config.document["data"]["turbines"]
    rated = np.array([TURBINE_NOMINAL_KW[turbine] for turbine in turbines])
    train_wind, train_power = training_nacelle[left:right], power[left:right]
    slot_weights = np.ones(train_power.shape, dtype=np.float32)
    for index, capacity in enumerate(rated):
        wind, actual = train_wind[:, index], train_power[:, index]
        curve = fit_healthy_power_curve(wind, actual, capacity, quantile=settings.get("curtailment_quantile", .85))
        slot_weights[:, index] = curtailment_weights(
            wind, actual, capacity, curve, threshold=settings.get("curtailment_deficit_threshold", .20),
            alpha=settings.get("curtailment_decay_alpha", 6.), minimum=settings.get("curtailment_min_weight", .20),
        )
    target_weights = np.ones((*targets.shape, len(turbines)), dtype=np.float32)
    eligible = (targets >= left) & (targets < right)
    target_weights[eligible] = slot_weights[targets[eligible] - left]
    individual = target_weights.transpose(0, 2, 1)
    fleet = np.average(target_weights, axis=-1, weights=rated).astype(np.float32)
    observed = np.isfinite(labels)
    counts = observed.sum(axis=(0, 2))
    downweighted = (observed & (individual < 1.)).sum(axis=(0, 2))
    return individual, fleet, {
        "curve_fit_start_index": left,
        "curve_fit_stop_index_exclusive": right,
        "finite_training_labels": int(counts.sum()),
        "downweighted_training_labels": int(downweighted.sum()),
        "by_turbine": {
            turbine: {"finite_labels": int(count), "downweighted_labels": int(down)}
            for turbine, count, down in zip(turbines, counts, downweighted, strict=True)
        },
    }


def _joint_window(config, power, weather, window, horizons, *, training_nacelle=None, physical=None, advection=None):
    product = config.document["product"]
    model = config.document["model"]
    settings = model["params"]
    lags = product["lags"]
    required_lags = lags if physical is None else (*lags, *(PHYSICAL_LAGS[name][-1] for name in physical
                                                          if name not in WEATHER_REFERENCES))
    stride = product["training_issue_stride"]
    train, labels, target_days = _joint_examples(power, window.training, horizons, required_lags, stride)
    if not len(train):
        raise ValueError("No eligible labels in the registered joint rolling training window")
    infer = np.arange(max(max(required_lags), window.prediction.start - horizons[-1]), window.prediction.stop)
    scada_train = power[window.training]
    capacity = np.array([training_capacity_kw(series) for series in scada_train.T])
    arrays = {
        "capacity": capacity.astype(np.float32),
        "fleet_capacity": np.float32(training_capacity_kw(scada_train.sum(axis=1))),
        "labels": labels.astype(np.float32),
        "issue_days": train // STEPS_PER_DAY,
        "target_days": target_days,
    }
    if temporal := model.get("temporal_sample_weighting"):
        cutoff = (window.training.stop - 1) // STEPS_PER_DAY
        arrays["train_temporal_weight"] = temporal_sample_weight(
            target_days, cutoff, config.windows.train_start, temporal,
        ).astype(np.float32)
    health = None
    if training_nacelle is not None:
        targets = train[:, None] + horizons
        arrays["train_health"], arrays["train_fleet_health"], health = _training_health(
            config, power, training_nacelle, window.training, targets, labels,
        )
    standardize_wind = _masked_standardizer(weather[train], (0, 1))
    physical_options = {}
    if physical is not None:
        training_history = issue_physical_history(physical, train)
        physical_options = {"physical": physical, "standardize_physical": _masked_standardizer(training_history, (0, 1))}
    if settings.get("wind_aux_weight", 0.):
        nacelle = physical["nacelle"]
        turbines = config.document["data"]["turbines"]
        curves = [fit_healthy_power_curve(wind, actual, limit)
                  for wind, actual, limit in zip(nacelle[window.training].T, scada_train.T, capacity, strict=True)]
        for turbine, curve in zip(turbines, curves, strict=True):
            if not len(curve):
                raise ValueError(f"No populated training power-curve bins for {turbine}")
        physical_options["power_curves"] = curves
        wind_labels = nacelle[train[:, None] + horizons].transpose(0, 2, 1)
        if not np.isfinite(wind_labels).any(axis=(0, 2)).all():
            raise ValueError("Each turbine needs valid training wind labels")
        wind_mean = np.nanmean(wind_labels, axis=(0, 2))
        wind_scale = np.nanstd(wind_labels, axis=(0, 2))
        if np.any(wind_scale == 0.):
            raise ValueError("Training wind labels need nonzero variance for every turbine")
        arrays["wind_labels"] = ((wind_labels - wind_mean[:, None]) / wind_scale[:, None]).astype(np.float32)
        if settings.get("physics_power_synthesis", False):
            arrays.update(power_curves=np.asarray(curves, dtype=np.float32), wind_mean=wind_mean.astype(np.float32),
                          wind_scale=wind_scale.astype(np.float32), curve_start=np.float32(WIND_CENTERS[0]),
                          curve_inv_step=np.float32(1. / (WIND_CENTERS[1] - WIND_CENTERS[0])))
    parts = [("train", train), ("future", infer)]
    inner = window.inner_validation
    if inner is not None:
        if inner.start - window.training.stop < STEPS_PER_DAY or inner.stop > infer[0]:
            raise ValueError("Joint rolling early stopping requires a full training gap before the inner fold")
        issues, inner_labels, inner_days = _joint_examples(power, inner, horizons, required_lags, stride)
        if not len(issues):
            raise ValueError("No eligible labels in the joint rolling inner fold")
        arrays.update(inner_labels=inner_labels.astype(np.float32), inner_target_days=inner_days)
        parts.append(("inner", issues))
        settings = settings | {"early_stopping_rounds": model["early_stopping"]["rounds"]}
    for name, indices in parts:
        history, clock, latest = joint_issue_inputs(power, indices, lags, capacity, **physical_options,
                                                    trend_channels=bool(settings.get("trend_channels", False)))
        arrays[f"{name}_history"] = history.astype(np.float32)
        arrays[f"{name}_clock"] = clock.astype(np.float32)
        arrays[f"{name}_latest"] = np.where(np.isfinite(latest), latest, 0.).astype(np.float32)
        arrays[f"{name}_wind"] = standardize_wind(weather[indices])
        if advection is not None:
            arrays[f"{name}_direction"] = advection[0][indices].astype(np.float32)
    if advection is not None:
        arrays["relative_km"] = advection[1]
    if model["type"] == "rolling_tree":
        from windpower.fleet.rolling_tree import train_rolling_tree
        predictions, runtime = train_rolling_tree(arrays, settings)
    elif python := os.environ.get("WINDPOWER_TORCH_PYTHON"):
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
        ("tree_runtime" if model["type"] == "rolling_tree" else "network_runtime"): runtime,
    }
    if inner is not None:
        record.update(inner_validation_start_index=inner.start, inner_validation_stop_exclusive=inner.stop)
    if health is not None:
        record["curtailment_gating"] = health
    return infer, latest, predictions, record


def _forecast_maps(config, power, weather, schedule, horizons, *, training_nacelle=None, physical=None, advection=None):
    first, stop = schedule[0].prediction.start, schedule[-1].prediction.stop
    modeled = np.full((len(horizons), stop - first, power.shape[1]), np.nan)
    persistence = np.full_like(modeled, np.nan)
    records = []
    for window in schedule:
        issues, latest, curves, fit = _joint_window(config, power, weather, window, horizons,
                                                    training_nacelle=training_nacelle, physical=physical, advection=advection)
        for index, horizon in enumerate(horizons):
            targets = issues + horizon
            inside = (targets >= window.prediction.start) & (targets < window.prediction.stop)
            persistence[index, targets[inside] - first] = latest[inside]
            modeled[index, targets[inside] - first] = curves[inside, :, index]
        records.append(fit)
    return persistence, modeled, records


def calibrate_joint_weights(config, power, weather, horizons, *, physical=None):
    settings = config.document["product"]["lead_blend"]
    folds = training_oof_schedule(config, settings["block_days"], settings["folds"])
    first, stop = folds[0].prediction.start, folds[-1].prediction.stop
    options = {} if physical is None else {"physical": physical}
    persistence, modeled, records = _forecast_maps(config, power, weather, folds, horizons, **options)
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


def fit_ultra_joint(config, power, schedule, weather, leads, horizons, *, training_nacelle=None, physical=None, advection=None):
    settings = config.document["product"]["lead_blend"]
    if "frozen_alpha" in settings:
        alpha = np.asarray(settings["frozen_alpha"])
        calibration = {"model_weight_by_lead": alpha.tolist(), "weight_source": settings["weight_source"]}
    else:
        alpha, calibration = calibrate_joint_weights(config, power, weather, horizons, physical=physical)
    if config.document["model"]["params"].get("curtailment_gating_enabled", False):
        n_rows = (config.windows.train_end_exclusive - config.windows.train_start).days * STEPS_PER_DAY
        if training_nacelle is None or training_nacelle.shape != (n_rows, power.shape[1]):
            raise ValueError("Curtailment gating requires nacelle wind on the registered training grid")
    else:
        training_nacelle = None
    baseline, modeled, records = _forecast_maps(config, power, weather, schedule, horizons,
                                                training_nacelle=training_nacelle, physical=physical, advection=advection)
    forecasts = rolling_soft_blend(baseline, modeled, alpha)
    records[0]["lead_blend_calibration"] = calibration
    first, stop = schedule[0].prediction.start, schedule[-1].prediction.stop
    results = {}
    for lead, forecast in zip(leads, forecasts, strict=True):
        points = np.full_like(power, np.nan)
        points[first:stop] = forecast
        results[lead] = DayAheadForecast(points, None, records)
    return results

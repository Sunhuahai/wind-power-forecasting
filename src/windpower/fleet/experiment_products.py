"""Causal multi-horizon fitting for the other registered forecast products."""
from __future__ import annotations

import numpy as np

from windpower.data.scada_grid import STEP_MINUTES, STEPS_PER_DAY
from windpower.fleet.data import training_capacity_kw
from windpower.fleet.experiment_training import DayAheadForecast, _fit_model
from windpower.fleet.models import DaySequenceModel, blend_with_incumbent, fit_rolling_transformer

ULTRA_LEADS = tuple(range(STEP_MINUTES, 241, STEP_MINUTES))
MEDIUM_LEADS = tuple(range(1, 8))


def rolling_power_inputs(power, issues, lags):
    """Build SCADA inputs at issue time from the last completed ten-minute slot."""
    inputs = power[issues[:, None] - np.asarray(lags)]
    phase = 2 * np.pi * (issues % STEPS_PER_DAY) / STEPS_PER_DAY
    return np.column_stack((inputs, np.sin(phase), np.cos(phase)))


def route_rolling_forecast(curves, latest, persistence_through):
    """Use the registered short-lead persistence route on the same visible SCADA."""
    use_persistence = np.asarray(ULTRA_LEADS) <= persistence_through
    return np.where(use_persistence, latest[:, None], curves)


def fit_ultra_short(config, power, schedule):
    """Train on historical issues and materialize native targets for all 24 leads."""
    model = config.document["model"]
    product = config.document["product"]
    lags = product["lags"]
    persistence_through = product.get("persistence_through_minutes", 0)
    horizons = np.asarray(ULTRA_LEADS) // STEP_MINUTES
    estimates = np.full((len(horizons), *power.shape), np.nan)
    records = []
    for window in schedule:
        fits = {}
        first = max(max(lags), window.training.start)
        train_issues = np.arange(first, window.training.stop - horizons[-1], product["training_issue_stride"])
        predict_issues = np.arange(max(max(lags), window.prediction.start - horizons[-1]), window.prediction.stop)
        for index, (turbine, series) in enumerate(zip(config.document["data"]["turbines"], power.T, strict=True)):
            features = rolling_power_inputs(series, predict_issues, lags)
            available = np.isfinite(features[:, 0])
            issues, features = predict_issues[available], features[available]
            if model["type"] == "persistence":
                curves = np.broadcast_to(features[:, :1], (len(features), len(horizons)))
                fits[turbine] = {"training_points": 0}
            else:
                x = rolling_power_inputs(series, train_issues, lags)
                labels = series[train_issues[:, None] + horizons]
                valid = np.isfinite(x[:, 0]) & np.isfinite(labels).any(axis=1)
                cap = training_capacity_kw(series[window.training])
                curves, fits[turbine] = _rolling_blend(model, x[valid], labels[valid], features, horizons, cap)
                curves = route_rolling_forecast(curves, features[:, 0], persistence_through)
            targets = issues[:, None] + horizons
            inside = (targets >= window.prediction.start) & (targets < window.prediction.stop)
            for lead_index in range(len(horizons)):
                mask = inside[:, lead_index]
                estimates[lead_index, targets[mask, lead_index], index] = curves[mask, lead_index]
        records.append({"turbines": fits, "last_training_target_index_exclusive": window.training.stop,
                        "issue_scada_lag_minutes": STEP_MINUTES, "persistence_through_minutes": persistence_through})
    return {lead: DayAheadForecast(estimates[index], None, records) for index, lead in enumerate(ULTRA_LEADS)}


def _rolling_blend(model, x, labels, future, horizons, capacity):
    def point_design(values):
        return np.column_stack((np.repeat(values, len(horizons), axis=0), np.tile(horizons, len(values))))

    finite = np.isfinite(labels.ravel())
    if not finite.any():
        raise ValueError("No eligible ultra-short training labels in the registered window")
    tree = _fit_model(model, capacity, (point_design(x)[finite], labels.ravel()[finite]), None)
    forecast = tree.predict(point_design(future)).reshape(len(future), -1)
    description = {"training_points": int(finite.sum())}
    if blend := model.get("ensemble"):
        settings, = blend["members"]
        if settings["type"] == "rolling_transformer":
            curves, runtime = fit_rolling_transformer(settings["params"], x, labels, future, capacity)
        else:
            sequence = DaySequenceModel("day_torch", settings["params"], capacity_kw=capacity, weighted=False)
            sequence.fit(x[:, None, :], labels, np.ones_like(labels))
            curves = sequence.predict(future[:, None, :])
            runtime = sequence.runtime_
        forecast = blend_with_incumbent([forecast, curves], np.asarray(blend["frozen_weights"]))
        description["sequence_runtime"] = runtime
    return forecast, description

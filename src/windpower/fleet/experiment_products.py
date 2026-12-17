"""Causal multi-horizon fitting for the other registered forecast products."""
from __future__ import annotations

import numpy as np

from windpower.data.scada_grid import STEP_MINUTES, STEPS_PER_DAY
from windpower.fleet.data import training_capacity_kw
from windpower.fleet.experiment_training import DayAheadForecast, _fit_model, training_oof_schedule
from windpower.fleet.models import DaySequenceModel, blend_with_incumbent, fit_fleet_blend, fit_rolling_transformer

from windpower.fleet.ultra_joint import fit_ultra_joint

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


def fit_ultra_short(config, power, schedule, *, weather=None, training_nacelle=None, physical=None, advection=None,
                    ifs_spread=None):
    """Train on historical issues and materialize native targets for all 24 leads."""
    if config.document["model"]["type"] in {"rolling_joint_gx", "rolling_tree"}:
        return fit_ultra_joint(config, power, schedule, weather, ULTRA_LEADS, np.asarray(ULTRA_LEADS) // STEP_MINUTES,
                               training_nacelle=training_nacelle, physical=physical, advection=advection,
                               ifs_spread=ifs_spread)
    ensemble = config.document["model"].get("ensemble")
    weights, calibration = None, None
    if ensemble:
        if "frozen_weights" in ensemble:
            weights = np.asarray(ensemble["frozen_weights"])
        else:
            weights, calibration = _calibrate_ultra_weights(config, power, ensemble, weather=weather)
    curves, records = _rolling_forecasts(config, power, schedule, weights, weather=weather)
    if calibration is not None:
        records[0]["ensemble_calibration"] = calibration
    return {lead: DayAheadForecast(curves[0, index], None, records) for index, lead in enumerate(ULTRA_LEADS)}


def _calibrate_ultra_weights(config, power, ensemble, *, weather=None):
    folds = training_oof_schedule(config, ensemble["block_days"], ensemble["folds"])
    first, stop = folds[0].prediction.start, folds[-1].prediction.stop
    curves, _ = _rolling_forecasts(config, power, folds, None, weather=weather, collect_members=True)
    actual = power.sum(axis=1)
    capacity = training_capacity_kw(actual[:stop])
    estimates = curves.mean(axis=1).sum(axis=-1).T
    min_member_weight = float(ensemble.get("min_member_weight", 0.0))
    weights, days = fit_fleet_blend(actual[first:stop], estimates, capacity,
                                    min_member_weight=min_member_weight)
    return weights, {
        "weights": weights.tolist(), "common_oof_complete_days": days,
        "min_member_weight": min_member_weight,
        "fold_days": ensemble["block_days"],
        "folds": [{"training_target_stop_exclusive": fold.training.stop,
                   "prediction_start": fold.prediction.start, "prediction_stop": fold.prediction.stop} for fold in folds],
    }


def _rolling_forecasts(config, power, schedule, weights, *, weather=None, collect_members=False):
    model = config.document["model"]
    product = config.document["product"]
    lags = product["lags"]
    persistence_through = product.get("persistence_through_minutes", 0)
    horizons = np.asarray(ULTRA_LEADS) // STEP_MINUTES
    offset = schedule[0].prediction.start if collect_members else 0
    stop = schedule[-1].prediction.stop if collect_members else len(power)
    estimates = np.full((2 if collect_members else 1, len(horizons), stop - offset, power.shape[1]), np.nan)
    records = []
    for window in schedule:
        fits = {}
        first = max(max(lags), window.training.start)
        train_issues = np.arange(first, window.training.stop - horizons[-1], product["training_issue_stride"])
        predict_issues = np.arange(max(max(lags), window.prediction.start - horizons[-1]), window.prediction.stop)
        train_weather = weather[train_issues] if weather is not None else None
        predict_weather = weather[predict_issues] if weather is not None else None
        for index, (turbine, series) in enumerate(zip(config.document["data"]["turbines"], power.T, strict=True)):
            features = rolling_power_inputs(series, predict_issues, lags)
            available = np.isfinite(features[:, 0])
            issues, features = predict_issues[available], features[available]
            if model["type"] == "persistence":
                members = (np.broadcast_to(features[:, :1], (len(features), len(horizons))),)
                fits[turbine] = {"training_points": 0}
            else:
                x = rolling_power_inputs(series, train_issues, lags)
                labels = series[train_issues[:, None] + horizons]
                valid = np.isfinite(x[:, 0]) & np.isfinite(labels).any(axis=1)
                cap = training_capacity_kw(series[window.training])
                if weather is None:
                    members, fits[turbine] = _rolling_members(model, x[valid], labels[valid], features, horizons, cap)
                else:
                    members, fits[turbine] = _rolling_members(
                        model, x[valid], labels[valid], features, horizons, cap,
                        weather=(train_weather[valid], predict_weather[available]),
                    )
            if weights is not None:
                members = (blend_with_incumbent(members, weights),)
            for member_index, curves in enumerate(members):
                curves = route_rolling_forecast(curves, features[:, 0], persistence_through)
                targets = issues[:, None] + horizons
                inside = (targets >= window.prediction.start) & (targets < window.prediction.stop)
                for lead_index in range(len(horizons)):
                    mask = inside[:, lead_index]
                    estimates[member_index, lead_index, targets[mask, lead_index] - offset, index] = curves[mask, lead_index]
        records.append({"turbines": fits, "last_training_target_index_exclusive": window.training.stop,
                        "issue_scada_lag_minutes": STEP_MINUTES, "persistence_through_minutes": persistence_through})
    return estimates, records


def _rolling_members(model, x, labels, future, horizons, capacity, *, weather=None):
    def point_design(values, nwp):
        matrix = np.column_stack((np.repeat(values, len(horizons), axis=0), np.tile(horizons, len(values))))
        return matrix if nwp is None else np.column_stack((matrix, nwp.reshape(len(matrix), nwp.shape[-1])))

    train_weather, future_weather = weather if weather is not None else (None, None)

    finite = np.isfinite(labels.ravel())
    if not finite.any():
        raise ValueError("No eligible ultra-short training labels in the registered window")
    tree = _fit_model(model, capacity, (point_design(x, train_weather)[finite], labels.ravel()[finite]), None)
    forecast = tree.predict(point_design(future, future_weather)).reshape(len(future), -1)
    description = {"training_points": int(finite.sum())}
    members = (forecast,)
    if blend := model.get("ensemble"):
        settings, = blend["members"]
        if weather is not None:
            x = np.column_stack((x, train_weather.reshape(len(x), -1)))
            future = np.column_stack((future, future_weather.reshape(len(future), -1)))
        if settings["type"] == "rolling_transformer":
            curves, runtime = fit_rolling_transformer(settings["params"], x, labels, future, capacity)
        else:
            sequence = DaySequenceModel("day_torch", settings["params"], capacity_kw=capacity, weighted=False)
            sequence.fit(x[:, None, :], labels, np.ones_like(labels))
            curves = sequence.predict(future[:, None, :])
            runtime = sequence.runtime_
        members += (curves,)
        description["sequence_runtime"] = runtime
    return members, description

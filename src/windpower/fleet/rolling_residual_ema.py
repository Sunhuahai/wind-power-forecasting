"""Causal site residual states for frozen rolling turbine forecasts."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter

from windpower.data.scada_grid import STEP_MINUTES, STEPS_PER_DAY
from windpower.evaluation.guangxi import CAPACITY_FLOOR_FRACTION


def lagged_residual_state(actual, predicted, horizons, capacity, half_life_hours):
    """At target slot t and lead h, use observed residuals through t - h - 1."""
    decay = np.exp2(-STEP_MINUTES / (60. * half_life_hours))
    by_output = actual >= .2 * capacity
    forecast_bin = predicted >= .2 * capacity
    state = np.zeros_like(predicted)
    for index, horizon in enumerate(horizons):
        delay = horizon + 1
        if delay >= len(actual):
            continue
        finite = np.isfinite(actual) & np.isfinite(predicted[index])
        error = actual - predicted[index]
        for high in (False, True):
            eligible = finite & (by_output == high)
            signal = lfilter([1. - decay], [1., -decay], np.where(eligible, error, 0.))[:-delay]
            mass = lfilter([1. - decay], [1., -decay], eligible.astype(float))[:-delay]
            ema = np.divide(signal, mass, out=np.zeros_like(signal), where=mass > 0.)
            state[index, delay:] += np.where(forecast_bin[index, delay:] == high, ema, 0.)
    return state


def _fleet_adjustment(predicted, state, damping, capacity):
    delta = np.clip(damping * state, -.05 * capacity, .05 * capacity)
    return np.where(np.isfinite(predicted), np.maximum(delta, -np.maximum(predicted, 0.)), 0.)


def apply_residual_ema(power, forecasts, horizons, capacity, half_life_hours, damping):
    if damping == 0.:
        return forecasts
    actual, predicted = power.sum(axis=1), forecasts.sum(axis=2)
    state = lagged_residual_state(actual, predicted, horizons, capacity, half_life_hours)
    delta = _fleet_adjustment(predicted, state, damping, capacity)
    positive = np.maximum(forecasts, 0.)
    total = positive.sum(axis=2, keepdims=True)
    weights = np.divide(positive, total, out=np.full_like(forecasts, 1. / forecasts.shape[-1]), where=total > 0.)
    return forecasts + delta[..., None] * weights


def fit_residual_damping(power, forecasts, horizons, capacity, half_life_hours):
    """Fit one damping factor on common complete training forward-fold days."""
    actual, predicted = power.sum(axis=1), forecasts.sum(axis=2)
    state = lagged_residual_state(actual, predicted, horizons, capacity, half_life_hours)
    days = actual.reshape(-1, STEPS_PER_DAY)
    complete = np.isfinite(days).all(axis=1) & np.isfinite(predicted).all(axis=0).reshape(days.shape).all(axis=1)
    if not complete.any():
        raise ValueError("No common complete training OOF days for the residual observer")
    points = np.repeat(complete, STEPS_PER_DAY)
    target, estimate, ema = actual[points], predicted[:, points], state[:, points]
    denominator = np.maximum(target, CAPACITY_FLOOR_FRACTION * capacity)

    def loss(damping):
        combined = (estimate + _fleet_adjustment(estimate, ema, damping, capacity)).mean(axis=0)
        error = ((combined - target) / denominator).reshape(-1, STEPS_PER_DAY)
        return np.sqrt(np.mean(error**2, axis=1)).mean()

    result = minimize_scalar(loss, bounds=(0., .5), method="bounded", options={"xatol": 1e-8})
    if not result.success:
        raise ValueError(f"Could not fit residual damping: {result.message}")
    damping = min((0., .5, float(result.x)), key=loss)
    return damping, {"common_oof_complete_days": int(complete.sum()),
                     "oof_mean_rmse_raw": float(loss(0.)), "oof_mean_rmse_corrected": float(loss(damping))}

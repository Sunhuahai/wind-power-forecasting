"""Strictly causal online expert aggregation over daily Guangxi proxy losses."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.evaluation.guangxi import CAPACITY_FLOOR_FRACTION

ONLINE_MODES = ("online_boa", "online_hedge")
ONLINE_DEFAULTS = {
    "online_boa": {"eta": 0.25, "decay": 0.98, "eps": 0.0, "min_member_weight": 0.20},
    "online_hedge": {"eta": 0.50, "decay": 0.98, "eps": 0.10, "min_member_weight": 0.15},
}
HEDGE_LOSS_BOUND = 1.0
BOA_EXCESS_LOSS_BOUND = 0.5
LOSS_ZERO_TOLERANCE = 1e-12
ONLINE_PARAMETER_KEYS = ("eta", "decay", "eps", "min_member_weight")


@dataclass(frozen=True)
class OnlineAggregation:
    blended: np.ndarray
    weights_by_day: np.ndarray
    audit: dict


def resolve_online_parameters(settings: dict) -> dict:
    """Merge registered defaults with explicit parameters and validate ranges."""
    mode = settings.get("mode")
    if mode not in ONLINE_DEFAULTS:
        raise ValueError("Online ensemble mode must be 'online_boa' or 'online_hedge'")
    unknown = set(settings) - {"mode", *ONLINE_PARAMETER_KEYS}
    if unknown:
        raise ValueError(f"Unknown online ensemble parameters: {sorted(unknown)}")
    resolved = {"mode": mode, **ONLINE_DEFAULTS[mode]}
    for key in ONLINE_PARAMETER_KEYS:
        if key not in settings:
            continue
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"Online ensemble {key} must be a finite number")
        value = float(value)
        if not np.isfinite(value):
            raise ValueError(f"Online ensemble {key} must be finite")
        resolved[key] = value
    if resolved["eta"] <= 0.:
        raise ValueError("Online ensemble eta must be positive")
    if not 0. < resolved["decay"] <= 1.:
        raise ValueError("Online ensemble decay must be within (0, 1]")
    if not 0. <= resolved["eps"] <= 1.:
        raise ValueError("Online ensemble eps must be within [0, 1]")
    if not 0. <= resolved["min_member_weight"] <= 0.5:
        raise ValueError("Online ensemble min_member_weight must be within [0, 0.5]")
    return resolved


def gx_daily_loss(actual_day: np.ndarray, prediction_day: np.ndarray, capacity_kw: float) -> float:
    """Daily research GX loss ``sqrt(mean(((p-y)/max(y,0.2*C))**2))`` = 1 - accuracy."""
    actual = np.asarray(actual_day, dtype=float)
    prediction = np.asarray(prediction_day, dtype=float)
    if actual.shape != prediction.shape or actual.ndim != 1:
        raise ValueError("Daily loss expects aligned one-dimensional day curves")
    if not np.isfinite(capacity_kw) or capacity_kw <= 0:
        raise ValueError("Daily loss requires a positive training capacity proxy")
    if not np.isfinite(actual).all() or not np.isfinite(prediction).all():
        raise ValueError("Daily loss requires complete finite actual and predicted curves")
    denominator = np.maximum(actual, CAPACITY_FLOOR_FRACTION * capacity_kw)
    residual = (prediction - actual) / denominator
    return float(np.sqrt(np.mean(residual ** 2)))


def daily_loss_and_gradient(actual_day: np.ndarray, prediction_day: np.ndarray,
                            capacity_kw: float) -> tuple[float, np.ndarray]:
    """Return the daily GX loss and its gradient with respect to the prediction."""
    actual = np.asarray(actual_day, dtype=float)
    prediction = np.asarray(prediction_day, dtype=float)
    loss = gx_daily_loss(actual, prediction, capacity_kw)
    if loss < LOSS_ZERO_TOLERANCE:
        return loss, np.zeros_like(prediction)
    denominator = np.maximum(actual, CAPACITY_FLOOR_FRACTION * capacity_kw)
    gradient = (prediction - actual) / (len(actual) * loss * denominator ** 2)
    return loss, gradient


def _apply_floor(weights: np.ndarray, floor: float) -> np.ndarray:
    """Project nonnegative weights onto sum one with every weight at least ``floor``."""
    values = np.asarray(weights, dtype=float)
    if values.ndim != 1 or not len(values):
        raise ValueError("Expected a non-empty weight vector")
    if not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
        raise ValueError("Weights must be finite and nonnegative")
    if floor <= 0.:
        return values / values.sum()
    count = len(values)
    if floor > 1. / count:
        raise ValueError("min_member_weight cannot exceed 1 / member count")
    if floor >= 1. / count - 1e-15:
        return np.full(count, 1. / count)
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    projected = np.empty(count)
    for pinned in range(count):
        remaining = ordered[pinned:]
        remaining_total = 1. - pinned * floor
        scaled = remaining_total * remaining / remaining.sum()
        if scaled[0] >= floor:
            projected[order[:pinned]] = floor
            projected[order[pinned:]] = scaled
            break
    else:
        return np.full(count, 1. / count)
    return projected


def _normalized_exponential(scores: np.ndarray, eta: float) -> np.ndarray:
    shifted = -eta * (scores - scores.min())
    weights = np.exp(shifted)
    return weights / weights.sum()


def update_online_weights(
    mode: str, scores: np.ndarray, weights_at_issue: np.ndarray, actual_day: np.ndarray,
    predictions_day: np.ndarray, capacity_kw: float, parameters: dict, prior: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Apply one realized complete day to the cumulative online expert state."""
    resolved = parameters if "mode" in parameters else resolve_online_parameters(parameters | {"mode": mode})
    if mode != resolved["mode"]:
        raise ValueError("Online mode does not match its resolved parameters")
    predictions = np.asarray(predictions_day, dtype=float)
    weights = np.asarray(weights_at_issue, dtype=float)
    if predictions.ndim != 2 or predictions.shape[1] != len(weights):
        raise ValueError("Daily predictions must align with the issued member weights")
    member_count = len(weights)
    if resolved["min_member_weight"] > 1. / member_count:
        raise ValueError("min_member_weight cannot exceed 1 / member count")
    eta, decay = resolved["eta"], resolved["decay"]
    if mode == "online_boa":
        blended = predictions @ weights
        loss, gradient = daily_loss_and_gradient(actual_day, blended, capacity_kw)
        if loss < LOSS_ZERO_TOLERANCE:
            excess = np.zeros(member_count)
        else:
            excess = np.clip(
                (predictions - blended[:, None]).T @ gradient,
                -BOA_EXCESS_LOSS_BOUND, BOA_EXCESS_LOSS_BOUND,
            )
        new_scores = decay * scores + excess + eta * excess * excess
        weights_new = _apply_floor(
            _normalized_exponential(new_scores, eta), resolved["min_member_weight"],
        )
        detail = {"loss": loss, "excess_loss": excess.tolist()}
    else:
        losses = np.array([
            gx_daily_loss(actual_day, predictions[:, index], capacity_kw)
            for index in range(member_count)
        ])
        scaled_losses = np.clip(losses / HEDGE_LOSS_BOUND, 0., 1.)
        new_scores = decay * scores + scaled_losses
        tilted = np.asarray(prior, dtype=float) * np.exp(-eta * (new_scores - new_scores.min()))
        tilted = tilted / tilted.sum()
        mixed = (1. - resolved["eps"]) * tilted + resolved["eps"] * np.asarray(prior, dtype=float)
        weights_new = _apply_floor(mixed, resolved["min_member_weight"])
        detail = {"member_losses": losses.tolist(), "scaled_losses": scaled_losses.tolist()}
    return new_scores, weights_new, detail


def online_expert_blend(
    actual: np.ndarray, predictions: np.ndarray, capacity_kw: float, *,
    mode: str, parameters: dict | None = None, issue_days_before: int = 1,
) -> OnlineAggregation:
    """Blend daily member forecasts using only complete realized days available at issue.

    ``actual`` has shape ``(days, STEPS_PER_DAY)`` and ``predictions`` has shape
    ``(days, STEPS_PER_DAY, members)`` for consecutive local target days. Target
    day ``d`` is issued ``issue_days_before`` days before at 08:45, so the latest
    complete realized day that can update its weights is ``d - issue_days_before - 1``.
    Missing actual or member days are skipped without filling or zeroing.
    """
    actual = np.asarray(actual, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    if issue_days_before < 1:
        raise ValueError("Online aggregation requires a positive issue lead")
    if (actual.ndim != 2 or actual.shape[1] != STEPS_PER_DAY
            or predictions.ndim != 3 or predictions.shape[:2] != actual.shape
            or predictions.shape[-1] < 2):
        raise ValueError("Online aggregation expects daily actual curves and at least two members")
    resolved = resolve_online_parameters({"mode": mode, **(parameters or {})})
    days, _, members = predictions.shape
    if resolved["min_member_weight"] > 1. / members:
        raise ValueError("min_member_weight cannot exceed 1 / member count")
    complete_actual = np.isfinite(actual).all(axis=1)
    complete_predictions = np.isfinite(predictions).all(axis=(1, 2))
    prior = np.full(members, 1. / members)
    scores = np.zeros(members)
    current = prior.copy()
    weights_by_day = np.empty((days, members), dtype=float)
    blended = np.full_like(actual, np.nan)
    updates_applied = updates_skipped = 0
    for day in range(days):
        realized = day - issue_days_before - 1
        if realized >= 0:
            if complete_actual[realized] and complete_predictions[realized]:
                scores, current, _ = update_online_weights(
                    mode, scores, weights_by_day[realized], actual[realized],
                    predictions[realized], capacity_kw, resolved, prior,
                )
                updates_applied += 1
            else:
                updates_skipped += 1
        weights_by_day[day] = current
        available = np.isfinite(predictions[day])
        effective = np.where(available, current[None, :], 0.)
        total = effective.sum(axis=1)
        combined = np.where(available, predictions[day], 0.) @ current
        blended[day] = np.divide(
            combined, total, out=np.full(STEPS_PER_DAY, np.nan), where=total > 0,
        )
    audit = {
        "mode": mode,
        "parameters": resolved,
        "issue_days_before": issue_days_before,
        "member_count": members,
        "target_days": days,
        "updates_applied": updates_applied,
        "updates_skipped_missing": updates_skipped,
        "first_weights": weights_by_day[0].tolist(),
        "last_weights": weights_by_day[-1].tolist(),
        "mean_weights": weights_by_day.mean(axis=0).tolist(),
        "min_weights": weights_by_day.min(axis=0).tolist(),
        "max_weights": weights_by_day.max(axis=0).tolist(),
        "weights_by_day": weights_by_day.tolist(),
    }
    return OnlineAggregation(blended, weights_by_day, audit)

"""Paired 10-minute research metrics and a 15-minute proxy adapter."""
from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import polars as pl

from windpower.data.resample_15m import resample_10m_to_15m
from windpower.data.scada_grid import STEP, STEP_MINUTES, STEPS_PER_DAY
from windpower.evaluation import guangxi
from windpower.evaluation.paired import calendar_block_indices, paired_comparison
from windpower.evaluation.scada_scores import basic_metrics
from windpower.fleet.data import D1_CUTOFF, HOUR, training_capacity_kw
from windpower.fleet.features import STEPS_PER_HOUR

GX_RULE = guangxi.PUBLIC_RULE
DAY_AHEAD_FIRST_LEAD = 24 * 60 - (D1_CUTOFF.hour * 60 + D1_CUTOFF.minute)


def paired_rows(actual: np.ndarray, predictions: dict) -> np.ndarray:
    """Select rows with an observed target and a prediction from every model."""
    paired = np.isfinite(actual)
    for values in predictions.values():
        paired &= np.isfinite(values)
    return paired


def _pool(rows):
    n = sum(row["n"] for row in rows)
    return dict(n=n, MAE=sum(row["MAE"] * row["n"] for row in rows) / n,
                RMSE=float(np.sqrt(sum(row["RMSE"] ** 2 * row["n"] for row in rows) / n)),
                Bias=sum(row["Bias"] * row["n"] for row in rows) / n)


def score_fleet_policy_proxy(power, models, split, validation_start, *, scale_end=None):
    """Apply the published D+1 formula to the complete native fleet days."""
    return dict(
        **score_native_d1_proxy(power, models, split, validation_start, scale_end=scale_end),
        score_scope="10m_ten_turbine_sum_research_proxy",
        scale_source="training_period_max_simultaneous_ten_turbine_net_power",
    )


def score_native_d1_proxy(power, models, split, validation_start, *, scale_end=None, diagnostics=True):
    """Score complete common 10-minute days using a training-only capacity proxy."""
    if scale_end is None:
        scale_end = split
    if not 0 < scale_end <= split:
        raise ValueError("Capacity proxy must come from the training period")
    capacity_kw = training_capacity_kw(power[:scale_end])
    return score_d1_with_capacity(power[split:], models, validation_start.date(), capacity_kw, diagnostics=diagnostics)


def score_d1_with_capacity(actual, models, start_day: date, capacity_kw: float, *, diagnostics=True, threshold=None):
    """Score one shared native target grid with a precomputed training scale."""
    if not np.isfinite(capacity_kw) or capacity_kw <= 0:
        raise ValueError("A positive training capacity proxy is required")
    actual = actual.reshape(-1, STEPS_PER_DAY)
    reference_available = np.isfinite(actual)
    if threshold is None:
        threshold = guangxi.POLICIES[GX_RULE]["thresholds"]["day_ahead"]
    predicted = {name: values.reshape(actual.shape) for name, values in models.items()}
    paired = paired_rows(actual, predicted)
    complete = paired.all(axis=1)
    days = []
    for index, paired_day in enumerate(paired):
        days.append(dict(
            target_day=str(start_day + timedelta(days=index)),
            paired_points=int(paired_day.sum()),
            missing_reference_points=int((~reference_available[index]).sum()),
            missing_prediction_points={
                name: int((~np.isfinite(values[index])).sum()) for name, values in predicted.items()
            },
            proxy_accuracy={},
        ))

    metrics = {}
    for name, values in predicted.items():
        relative_error = (values[complete] - actual[complete]) / np.maximum(
            actual[complete], guangxi.CAPACITY_FLOOR_FRACTION * capacity_kw
        )
        scores = 1 - np.sqrt(np.mean(relative_error**2, axis=1))
        for index, value in zip(np.flatnonzero(complete), scores, strict=True):
            days[index]["proxy_accuracy"][name] = float(value)
        metrics[name] = dict(
            mean_daily_accuracy=float(scores.mean()) if len(scores) else None,
            passing_days=int((scores >= threshold).sum()),
            pass_share=float((scores >= threshold).mean()) if len(scores) else None,
        )
        if not diagnostics:
            continue
        metrics[name].update(
            raw_actual_metrics_mw=(basic_metrics(actual[paired] / 1000, values[paired] / 1000)
                                   if paired.any() else None),
            per_lead_mw=[
                dict(lead_minutes=DAY_AHEAD_FIRST_LEAD + STEP_MINUTES * lead,
                     **basic_metrics(a[mask] / 1000, b[mask] / 1000))
                for lead, (a, b, mask) in enumerate(zip(actual.T, values.T, paired.T, strict=True))
                if mask.any()
            ],
        )
    return dict(
        rule_version=GX_RULE, product="day_ahead", threshold=threshold,
        scale_kw=capacity_kw, interval_minutes=STEP_MINUTES,
        points_per_day=STEPS_PER_DAY, expected_days=len(actual), complete_days=int(complete.sum()),
        expected_points=int(actual.size), paired_points=int(paired.sum()),
        scored_points=int(complete.sum()) * STEPS_PER_DAY,
        official_reporting_rate=None, models=metrics, days=days,
    )


class NegativeResampledPower(ValueError):
    """The nonnegative reference or forecast required by score_day is unavailable."""


def score_resampled_d1_proxy(
    target_day: date, actual_kw: np.ndarray, predicted_kw: np.ndarray, *,
    issued_at: datetime, capacity_kw: float, assume_interval_start: bool, rule_version: str = GX_RULE,
) -> dict:
    """Apply score_day after overlap-weighted resampling of a native day.

    Inputs are kW on the 144-point Beijing grid. Missing source intervals
    stay missing. Present values must meet score_day's nonnegative MW contract.
    """
    if np.shape(actual_kw) != (STEPS_PER_DAY,) or np.shape(predicted_kw) != (STEPS_PER_DAY,):
        raise ValueError("Expected one complete 10-minute time grid for each series")
    targets = guangxi.business_day_targets(target_day)
    start = targets[0].astimezone(guangxi.BEIJING)

    def resample(values):
        records = [(start + i * STEP, float(value) if np.isfinite(value) else None, i)
                   for i, value in enumerate(values)]
        return resample_10m_to_15m(records, start, len(targets), assume_interval_start)

    observations = [guangxi.Observation(row["valid_at"], row["proxy_kw"] / 1000)
                    for row in resample(actual_kw)]
    forecasts = [guangxi.Forecast(issued_at, row["valid_at"], row["proxy_kw"] / 1000)
                 for row in resample(predicted_kw)]
    if any(row.actual_mw < 0 for row in observations) or any(row.predicted_mw < 0 for row in forecasts):
        raise NegativeResampledPower("15-minute proxy requires nonnegative resampled power")
    result = guangxi.score_day(
        target_day, "day_ahead", capacity_kw / 1000, observations, forecasts, rule_version=rule_version,
    )
    result["evaluation_scope"] = "15m_resampled_from_10m_research_proxy"
    return result


def compare_days(report, comparator, settings=None, *, candidate="curve_selected"):
    """Bootstrap paired daily scores in calendar blocks, including gaps."""
    if settings is None:
        settings = dict(calendar_block_days=7, replicates=2000, seed=42)
    scores = [day["proxy_accuracy"] for day in report["days"]]
    delta = np.array([row[candidate] - row[comparator] if row else np.nan for row in scores])
    indices = calendar_block_indices(len(scores), settings["calendar_block_days"],
                                    settings["replicates"], settings["seed"])
    sampled = delta[indices]
    counts = np.isfinite(sampled).sum(axis=1)
    draws = np.nansum(sampled[counts > 0], axis=1) / counts[counts > 0]
    passed = np.array([[row[name] >= report["threshold"] for name in (comparator, candidate)]
                       for row in scores if row], dtype=bool).reshape(-1, 2)
    return dict(
        mean_accuracy_difference=float(np.nanmean(delta)) if len(passed) else None,
        accuracy_difference_95pct=np.quantile(draws, [0.025, 0.975]).tolist() if len(draws) else None,
        bootstrap_draws_with_scores=len(draws), improved_days=int((delta > 0).sum()),
        newly_passing_days=int((~passed[:, 0] & passed[:, 1]).sum()),
        newly_failing_days=int((passed[:, 0] & ~passed[:, 1]).sum()),
    )


def _power_band_masks(actual, scale_kw):
    return {
        "below_20pct": actual < 0.2 * scale_kw,
        "20_to_below_80pct": (actual >= 0.2 * scale_kw) & (actual < 0.8 * scale_kw),
        "at_least_80pct": actual >= 0.8 * scale_kw,
    }


def score_contributions_pp(actual, baseline, candidate, scale_kw):
    """Split the change in mean daily accuracy by actual output on paired complete days."""
    common = paired_rows(actual, {"baseline": baseline, "candidate": candidate})
    complete = common.reshape(-1, STEPS_PER_DAY).all(axis=1)
    if not complete.any():
        return None
    observed, old, new = (x.reshape(-1, STEPS_PER_DAY)[complete] for x in (actual, baseline, candidate))
    scale = np.maximum(observed, guangxi.CAPACITY_FLOOR_FRACTION * scale_kw)
    before, after = ((x - observed)**2 / scale**2 for x in (old, new))
    # Difference of square roots. Two perfect predictions contribute zero.
    total = (np.sqrt(before.mean(axis=1)) + np.sqrt(after.mean(axis=1)))[:, None]
    points = np.divide(before - after, total, out=np.zeros_like(before), where=total > 0)
    return {name: float(100 * np.where(mask, points, 0.).mean())
            for name, mask in _power_band_masks(observed, scale_kw).items()}


def power_bands(actual, predictions, scale_kw):
    """Descriptive raw errors for the same paired targets as overall MAE/RMSE."""
    paired = paired_rows(actual, predictions)
    bands = _power_band_masks(actual, scale_kw)
    result = {}
    for name, band in bands.items():
        mask = paired & band
        result[name] = dict(n=int(mask.sum()), metrics_mw={
            model: basic_metrics(actual[mask] / 1000, values[mask] / 1000)
            for model, values in predictions.items() if mask.any()
        })
    return result


def compare_raw_errors(actual, predictions, validation, settings, comparisons=(
    ("ridge_gfs", "ridge_delivered"), ("curve_gfs", "curve_delivered"),
    ("ridge_gfs", "ridge_history"),
)):
    paired = paired_rows(actual, predictions)
    target_days = np.repeat(
        np.datetime64(validation.date()) + np.arange(len(actual) // STEPS_PER_DAY), STEPS_PER_DAY
    )
    frame = pl.DataFrame({
        "origin": target_days[paired].tolist(),
        "actual": actual[paired] / 1000,
        **{name: values[paired] / 1000 for name, values in predictions.items()},
    }, schema_overrides={"origin": pl.Date})
    return [paired_comparison(
        frame, candidate, baseline, replicates=settings["replicates"],
        block_days=settings["calendar_block_days"], seed=settings["seed"],
    ) for candidate, baseline in comparisons]


def validate_turbine(actual, predictions):
    paired = paired_rows(actual, predictions)
    if not paired.any():
        raise ValueError("No common validation points for turbine")
    return dict(
        expected_points=len(actual), actual_points=int(np.isfinite(actual).sum()),
        paired_points=int(paired.sum()), complete_paired_days=int(paired.reshape(-1, STEPS_PER_DAY).all(axis=1).sum()),
        models={name: dict(
            predicted_points=int(np.isfinite(values).sum()),
            errors_kw=basic_metrics(actual[paired], values[paired]),
        ) for name, values in predictions.items()},
    )


def score_period_d1(power, forecasts, cutoff, left, start):
    """Score each turbine and the sum of the already predicted turbine outputs."""
    models = tuple(next(iter(forecasts.values())))
    per_turbine = {
        turbine: score_native_d1_proxy(actual, predictions, left, start, scale_end=cutoff, diagnostics=False)
        for actual, (turbine, predictions) in zip(power.T, forecasts.items(), strict=True)
    }
    aggregate = {model: np.sum([predictions[model] for predictions in forecasts.values()], axis=0)
                 for model in models}
    fleet = score_native_d1_proxy(power.sum(axis=1), aggregate, left, start, scale_end=cutoff, diagnostics=False)
    available = [result for result in per_turbine.values() if result["complete_days"]]
    means = {name: {
        key: float(np.mean([r["models"][name][key] for r in available])) if available else None
        for key in ("mean_daily_accuracy", "pass_share")
    } for name in models}
    return dict(per_turbine=per_turbine, ten_turbine_sum=fleet, turbine_equal_mean=means,
                turbines_with_scored_days=len(available))


def wind_errors(state, early, late, cutoff, left):
    measured = state[:, 0].reshape(-1, STEPS_PER_HOUR)
    n = np.isfinite(measured).sum(axis=1)
    hourly = np.divide(np.nansum(measured, axis=1), n, out=np.full(len(n), np.nan), where=n > 0)
    cutoff_hour, left_hour = cutoff // STEPS_PER_HOUR, left // STEPS_PER_HOUR
    train = np.isfinite(hourly[:cutoff_hour])
    valid = np.isfinite(hourly[left_hour:])
    output = {"n": int(valid.sum())}
    for name, wind in (("12Z", early), ("18Z", late)):
        raw = wind[:, 0]
        slope, intercept = np.polyfit(raw[:cutoff_hour][train], hourly[:cutoff_hour][train], 1)
        predicted = slope * raw[left_hour:][valid] + intercept
        residual = predicted - hourly[left_hour:][valid]
        output[name] = {"rmse_ms": float(np.sqrt(np.mean(residual**2))),
                        "mae_ms": float(np.mean(np.abs(residual)))}
    return output


def coverage(hourly, start):
    present = np.flatnonzero(np.isfinite(hourly).all(axis=1))
    days = np.isfinite(hourly).all(axis=1).reshape(-1, 24).all(axis=1)
    return dict(usable_hours=int(len(present)), full_target_days=int(days.sum()),
                first=(start + int(present[0])*HOUR).isoformat() if len(present) else None,
                last=(start + int(present[-1])*HOUR).isoformat() if len(present) else None)

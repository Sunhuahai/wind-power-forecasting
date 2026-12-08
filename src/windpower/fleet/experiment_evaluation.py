"""Shared experiment metrics over dense native target grids."""
from __future__ import annotations

from datetime import date, datetime, time

import numpy as np
import polars as pl

from windpower.data.scada_grid import STEP_MINUTES
from windpower.evaluation.scada_scores import basic_metrics
from windpower.fleet.data import D1_CUTOFF, SITE_TZ, day_times
from windpower.fleet.evaluation import (
    GX_RULE, NegativeResampledPower, paired_rows, power_bands, score_d1_with_capacity, score_resampled_d1_proxy,
)

ARTIFACT_VERSION = 1
SCORE_SCOPE = "native_10m_research_proxy"
FLEET_KEY = "__fleet__"


def prediction_grid(turbines: list[str], start: date, end: date) -> pl.DataFrame:
    """Return the native grid in turbine-major order and Beijing time."""
    valid = pl.datetime_range(
        datetime.combine(start, time.min, SITE_TZ), datetime.combine(end, time.min, SITE_TZ),
        interval=f"{STEP_MINUTES}m", closed="left", eager=True,
    ).rename("valid_at")
    days = valid.dt.truncate("1d").dt.offset_by("-1d")
    offset = pl.duration(hours=D1_CUTOFF.hour, minutes=D1_CUTOFF.minute)
    ticks = pl.DataFrame([valid]).with_columns((days + offset).alias("issued_at"))
    return pl.DataFrame({"turbine": turbines}).join(ticks, how="cross", maintain_order="left_right")


def native_metrics(actual, predictions, start: date, capacity_kw: float) -> tuple[dict, dict]:
    """Score complete common days and compute raw errors on all common points."""
    report = score_d1_with_capacity(actual, predictions, start, capacity_kw, diagnostics=False)
    paired = paired_rows(actual, predictions)
    bands = power_bands(actual, predictions, capacity_kw)
    metrics = {
        name: {
            **report["models"][name],
            "raw_errors_kw": basic_metrics(actual[paired], prediction[paired]) if paired.any() else None,
            "power_bands_mw": {band: {"n": row["n"], "errors_mw": row["metrics_mw"].get(name)}
                               for band, row in bands.items()},
            **{field: report[field] for field in ("expected_points", "paired_points", "expected_days", "complete_days")},
            "point_coverage": report["paired_points"] / report["expected_points"],
            "complete_day_coverage": report["complete_days"] / report["expected_days"],
        }
        for name, prediction in predictions.items()
    }
    return report, metrics


def _resampled_day(day: date, actual, forecast, capacity_kw: float, cycle: int) -> dict:
    try:
        report = score_resampled_d1_proxy(day, actual, forecast, issued_at=day_times(day, cycle)[2],
                                          capacity_kw=capacity_kw, assume_interval_start=True)
    except NegativeResampledPower:
        return {"accuracy_15m": None, "passed_15m": None, "scored_points_15m": None,
                "status_15m": "negative_resampled_power"}
    return {"accuracy_15m": report["GX_policy_accuracy"], "passed_15m": report["GX_policy_pass"],
            "scored_points_15m": report["scored_target_count"], "status_15m": report["status"]}


def score_experiment_split(
    actual: np.ndarray, forecast: np.ndarray, turbines: list[str], start: date, split: str,
    capacity: dict, settings: dict, cycle: int,
    *, fleet_forecast=None,
) -> tuple[dict, list[dict]]:
    daily = []
    per_turbine = {}
    cohorts = [(name, a, p, capacity["per_turbine"][name])
               for name, a, p in zip(turbines, actual.T, forecast.T, strict=True)]
    site_estimate = forecast.sum(axis=1) if fleet_forecast is None else fleet_forecast
    cohorts.append((None, actual.sum(axis=1), site_estimate, capacity["fleet_sum_kw"]))
    for turbine, labels, predictions, scale in cohorts:
        report, scores = native_metrics(labels, {"experiment": predictions}, start, scale)
        metrics = scores["experiment"]
        primary = settings["primary_metric"]
        metrics["primary_metric_value"] = (metrics["mean_daily_accuracy"] if primary == "gx_day_ahead_proxy_accuracy"
                                           else (metrics["raw_errors_kw"] or {}).get(primary))
        scored_15m = []
        for index, row in enumerate(report["days"]):
            accuracy = row["proxy_accuracy"].get("experiment")
            record = {"split": split, "scope": "fleet_sum" if turbine is None else "turbine",
                      "turbine": turbine, "target_day": row["target_day"], "accuracy": accuracy,
                      "passed": None if accuracy is None else accuracy >= report["threshold"],
                      "valid_points": row["paired_points"], "complete": accuracy is not None}
            if settings["compare_15m"]:
                steps = report["points_per_day"]
                slots = slice(index * steps, (index + 1) * steps)
                report_15m = _resampled_day(date.fromisoformat(row["target_day"]), labels[slots],
                                           predictions[slots], scale, cycle)
                record.update(report_15m)
                if report_15m["accuracy_15m"] is not None:
                    scored_15m.append(report_15m)
            daily.append(record)
        if settings["compare_15m"]:
            metrics["proxy_15m"] = {
                "scope": "resampled_from_10m_research_proxy",
                "complete_days": len(scored_15m),
                "complete_day_coverage": len(scored_15m) / report["expected_days"],
                "passing_days": sum(row["passed_15m"] for row in scored_15m),
                "mean_daily_accuracy": (float(np.mean([row["accuracy_15m"] for row in scored_15m]))
                                        if scored_15m else None),
            }
        if turbine is None:
            fleet = metrics
        else:
            per_turbine[turbine] = metrics
    scored = [row["mean_daily_accuracy"] for row in per_turbine.values() if row["mean_daily_accuracy"] is not None]
    return {
        "primary_metric": settings["primary_metric"], "score_scope": SCORE_SCOPE,
        "rule_version": GX_RULE, "official_site_accuracy": None, "per_turbine": per_turbine, "fleet_sum": fleet,
        "turbine_equal_mean": {"mean_daily_accuracy": float(np.mean(scored)) if scored else None,
                               "turbines_with_scored_days": len(scored)},
    }, daily

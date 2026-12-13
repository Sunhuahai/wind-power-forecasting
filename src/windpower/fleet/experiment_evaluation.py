"""Shared experiment metrics over dense native target grids."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta

import numpy as np
import polars as pl

from windpower.data.scada_grid import STEP_MINUTES
from windpower.evaluation.guangxi import POLICIES
from windpower.evaluation.scada_scores import basic_metrics
from windpower.fleet.data import D1_CUTOFF, SITE_TZ, day_times
from windpower.fleet.evaluation import (
    GX_RULE, NegativeResampledPower, compare_days, paired_rows, power_bands, score_d1_with_capacity,
    score_resampled_d1_proxy,
)

ARTIFACT_VERSION = 1
SCORE_SCOPE = "native_10m_research_proxy"
FLEET_KEY = "__fleet__"


def prediction_grid(turbines: list[str], start: date, end: date, *, task="day_ahead", lead=0) -> pl.DataFrame:
    """Return the native grid in turbine-major order and Beijing time."""
    valid = pl.datetime_range(
        datetime.combine(start, time.min, SITE_TZ), datetime.combine(end, time.min, SITE_TZ),
        interval=f"{STEP_MINUTES}m", closed="left", eager=True,
    ).rename("valid_at")
    if task == "ultra_short":
        issues = pl.col("valid_at") - pl.duration(minutes=lead)
    else:
        days_before = lead if task == "medium_term" else 1
        days = pl.col("valid_at").dt.truncate("1d").dt.offset_by(f"-{days_before}d")
        issues = days + pl.duration(hours=D1_CUTOFF.hour, minutes=D1_CUTOFF.minute)
    ticks = pl.DataFrame([valid]).with_columns(issues.alias("issued_at"))
    return pl.DataFrame({"turbine": turbines}).join(ticks, how="cross", maintain_order="left_right")


def native_metrics(actual, predictions, start: date, capacity_kw: float, *,
                   task="day_ahead", lead=0) -> tuple[dict, dict]:
    """Score complete common days and compute raw errors on all common points."""
    thresholds = POLICIES[GX_RULE]["thresholds"]
    if task == "medium_term":
        if lead not in range(1, 8):
            raise ValueError("Medium-term scoring requires a lead day from 1 to 7")
        # 第 22 条（四）只考核第 4 日。其余提前日保留原有 60% 研发参照线。
        threshold = thresholds["medium"] if lead == 4 else 0.60
    else:
        threshold = thresholds[task]
    report = score_d1_with_capacity(actual, predictions, start, capacity_kw, diagnostics=False, threshold=threshold)
    report["product"] = task
    paired = paired_rows(actual, predictions)
    bands = power_bands(actual, predictions, capacity_kw)
    metrics = {
        name: {
            **report["models"][name],
            "threshold": threshold,
            "threshold_scope": "research_only" if task == "medium_term" and lead != 4 else "policy_proxy",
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


def compare_resampled_fleet(actual, baseline, candidate, first, capacity_kw, bootstrap, cycles):
    """Recompute both resolutions on the same policy-complete calendar days."""
    steps = 24 * 60 // STEP_MINUTES
    days = []
    accepted = np.zeros(len(actual) // steps, dtype=bool)
    for index in range(len(accepted)):
        day = first + timedelta(days=index)
        slots = slice(index * steps, (index + 1) * steps)
        scores = {}
        for name, forecast, cycle in zip(("baseline", "candidate"), (baseline, candidate), cycles, strict=True):
            score = _resampled_day(day, actual[slots], forecast[slots], capacity_kw, cycle)
            if score["status_15m"] == "complete" and score["scored_points_15m"] == 96:
                scores[name] = score["accuracy_15m"]
        accepted[index] = len(scores) == 2
        days.append({"proxy_accuracy": scores if accepted[index] else {}})
    paired = np.where(np.repeat(accepted, steps), actual, np.nan)
    native = score_d1_with_capacity(paired, {"baseline": baseline, "candidate": candidate},
                                    first, capacity_kw, diagnostics=False)
    report = {"threshold": native["threshold"], "days": days}
    return {
        "shared_complete_days": int(accepted.sum()),
        "expected_days": len(accepted),
        "days_10m": compare_days(native, "baseline", bootstrap, candidate="candidate"),
        "days_15m": compare_days(report, "baseline", bootstrap, candidate="candidate"),
        "per_resolution": {
            "10m": native["models"],
            "15m": {name: {"mean_daily_accuracy": float(np.mean([
                row["proxy_accuracy"][name] for row in days if row["proxy_accuracy"]
            ])) if accepted.any() else None,
                "passing_days": sum(row["proxy_accuracy"].get(name, -1.) >= report["threshold"] for row in days)}
                for name in ("baseline", "candidate")},
        },
    }


def score_experiment_split(
    actual: np.ndarray, forecast: np.ndarray, turbines: list[str], start: date, split: str,
    capacity: dict, settings: dict, cycle: int,
    *, fleet_forecast=None, task="day_ahead", lead=0,
) -> tuple[dict, list[dict]]:
    daily = []
    per_turbine = {}
    cohorts = [(name, a, p, capacity["per_turbine"][name])
               for name, a, p in zip(turbines, actual.T, forecast.T, strict=True)]
    site_estimate = forecast.sum(axis=1) if fleet_forecast is None else fleet_forecast
    cohorts.append((None, actual.sum(axis=1), site_estimate, capacity["fleet_sum_kw"]))
    for turbine, labels, predictions, scale in cohorts:
        report, scores = native_metrics(labels, {"experiment": predictions}, start, scale, task=task, lead=lead)
        metrics = scores["experiment"]
        primary = settings["primary_metric"]
        metrics["primary_metric_value"] = (metrics["mean_daily_accuracy"] if primary.endswith("_proxy_accuracy")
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

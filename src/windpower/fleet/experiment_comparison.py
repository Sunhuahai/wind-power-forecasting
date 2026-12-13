"""Align experiment predictions on the native panel before comparing metrics."""
from __future__ import annotations

import json
from datetime import date, datetime, time
from pathlib import Path

import numpy as np
import polars as pl

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet.data import SITE_TZ
from windpower.fleet.evaluation import GX_RULE, compare_days, paired_rows, score_contributions_pp
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.experiment_evaluation import (
    ARTIFACT_VERSION, FLEET_KEY, compare_resampled_fleet, native_metrics, prediction_grid,
)
from windpower.fleet.experiment_products import MEDIUM_LEADS, ULTRA_LEADS
from windpower.fleet.features import STEPS_PER_HOUR

KEYS = ["turbine", "valid_at", "issued_at"]
POWER = ["actual_kw", "prediction_kw"]


def _load_manifest(directory: Path):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("artifact_version") != ARTIFACT_VERSION
            or manifest.get("task") not in {"day_ahead", "ultra_short", "medium_term"}
            or manifest.get("timezone") != SITE_TZ.key or manifest.get("rule_version") != GX_RULE):
        raise ValueError(f"Incompatible experiment artifacts: {directory}")
    config = parse_experiment_config(manifest["config_text"].encode("utf-8"))
    if (config.sha256 != manifest["config_sha256"] or config.document != manifest["config"]
            or config.document["experiment_id"] != manifest["experiment_id"] or config.document["task"] != manifest["task"]):
        raise ValueError(f"Experiment configuration differs from its manifest: {directory}")
    return manifest, config


def _align(
    directory: Path, split: str, grid: pl.DataFrame, first: date, stop: date, n_turbines: int,
    *, filename="predictions.parquet", lead=None,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        scan = pl.scan_parquet(directory / filename)
        if lead is not None:
            scan = scan.filter(pl.col("lead") == lead)
        dates = [datetime.combine(day, time.min, SITE_TZ) for day in (first, stop)]
        panel = scan.filter((pl.col("split") == split)
                            & pl.col("valid_at").is_between(*dates, closed="left")).select(*KEYS, *POWER).collect()
        if panel.select(KEYS).is_duplicated().any():
            raise ValueError(f"Duplicate forecast keys in {directory} ({split})")
        if panel.join(grid, on=KEYS, how="anti").height:
            raise ValueError(f"Forecast turbine, target time or issue time does not match the native grid in {directory}")
        aligned = grid.join(panel, on=KEYS, how="left", maintain_order="left")
        return tuple(aligned[name].cast(pl.Float64).to_numpy().reshape(n_turbines, -1).T for name in POWER)
    except (pl.exceptions.PolarsError, OSError) as exc:
        raise ValueError(f"Could not read the {split} prediction panel in {directory}: {exc}") from exc


def _coverage(actual, predictions) -> dict:
    paired = paired_rows(actual, {"run": predictions})
    complete = paired.reshape(-1, STEPS_PER_DAY).all(axis=1)
    return {"paired_points": int(paired.sum()), "point_coverage": float(paired.mean()),
            "complete_days": int(complete.sum()), "complete_day_coverage": float(complete.mean())}


def _compare_cohort(base_actual, cand_actual, base, cand, start, capacity, bootstrap, *, task="day_ahead", lead=0) -> dict:
    actual = np.where(np.isfinite(base_actual) & np.isfinite(cand_actual), base_actual, np.nan)
    report, metrics = native_metrics(actual, {"baseline": base, "candidate": cand}, start, capacity, task=task, lead=lead)
    return {
        **metrics,
        "paired_daily_comparison": compare_days(report, "baseline", bootstrap, candidate="candidate"),
        "baseline_coverage": _coverage(base_actual, base), "candidate_coverage": _coverage(cand_actual, cand),
    }


def _fleet_forecast(directory, manifest, panel_actual, panel_forecast, split, first, stop, *, task="day_ahead", lead=0):
    if not manifest.get("fleet_prediction_source"):
        return panel_forecast.sum(axis=1)
    grid = prediction_grid([FLEET_KEY], first, stop, task=task, lead=lead)
    actual, forecast = _align(directory, split, grid, first, stop, 1, filename="fleet_predictions.parquet",
                              lead=None if task == "day_ahead" else lead)
    # Alignment may reorder turbines relative to the original floating-point sum.
    if not np.allclose(actual[:, 0], panel_actual.sum(axis=1), rtol=0, atol=1e-8, equal_nan=True):
        raise ValueError(f"Fleet SCADA differs from its turbine panel in {directory} ({split})")
    return forecast[:, 0]


def hourly_power_errors(root, configs, first, stop):
    """Read complete fleet hours only, with the exact validation runs used by the wind audit."""
    turbines = configs[0].document["data"]["turbines"]
    grid = prediction_grid(turbines, first, stop)
    errors = []
    for config in configs:
        left, right = config.windows.splits(False)["validation"]
        if (config.document["task"] != "day_ahead" or not left <= first < stop <= right
                or config.document["data"]["turbines"] != turbines):
            raise ValueError("Expected identical day-ahead turbines and validation dates")
        directory = root / config.document["experiment_id"]
        manifest, logged = _load_manifest(directory)
        if logged.sha256 != config.sha256 or manifest["scored_splits"] != ["validation"]:
            raise ValueError(f"Expected matching validation-only run in {directory}")
        actual, pred = _align(directory, "validation", grid, first, stop, len(turbines))
        if errors:
            if manifest["data_sha256"] != digest or not np.array_equal(actual, reference, equal_nan=True):
                raise ValueError("Wind audit power runs must share SCADA actuals")
        else:
            digest, reference = manifest["data_sha256"], actual
        fleet = _fleet_forecast(directory, manifest, actual, pred, "validation", first, stop)
        errors.append((fleet - actual.sum(axis=1)).reshape(-1, 24, STEPS_PER_HOUR).mean(axis=2))
    return errors


def _cohorts(turbines, base_actual, cand_actual, base_forecast, cand_forecast,
             site_base, site_cand, start, capacity, bootstrap, task, lead=0):
    common = np.isfinite(base_actual) & np.isfinite(cand_actual)
    if not np.array_equal(base_actual[common], cand_actual[common]):
        raise ValueError("SCADA actuals disagree on shared forecast keys")
    per_turbine = {
        turbine: _compare_cohort(base_actual[:, i], cand_actual[:, i], base_forecast[:, i], cand_forecast[:, i],
                                 start, capacity["per_turbine"][turbine], bootstrap, task=task, lead=lead)
        for i, turbine in enumerate(turbines)
    }
    fleet = _compare_cohort(base_actual.sum(axis=1), cand_actual.sum(axis=1), site_base, site_cand,
                            start, capacity["fleet_sum_kw"], bootstrap, task=task, lead=lead)
    if task == "day_ahead":
        shared = np.where(common, base_actual, np.nan).sum(axis=1)
        fleet["score_contributions_pp"] = score_contributions_pp(shared, site_base, site_cand, capacity["fleet_sum_kw"])
    return {"fleet_sum": fleet, "per_turbine": per_turbine}


def compare_experiments(baseline_dir: Path, candidate_dir: Path, *, unlock_test: bool = False) -> dict:
    baseline, base_config = _load_manifest(baseline_dir)
    candidate, cand_config = _load_manifest(candidate_dir)
    manifests = (baseline, candidate)
    task = baseline["task"]
    if task != candidate["task"]:
        raise ValueError("Experiments must compare the same forecast product")
    if unlock_test and any(m.get("test_unlocked") is not True or "test" not in m["scored_splits"] for m in manifests):
        raise ValueError("Both experiment manifests must confirm an unlocked test split")
    turbines = base_config.document["data"]["turbines"]
    if set(turbines) != set(cand_config.document["data"]["turbines"]):
        raise ValueError("Both experiments must register the same turbine set")

    capacity = baseline["training_capacity_kw"]
    bootstrap = base_config.document["evaluation"]["bootstrap"]
    periods = {}
    for split, (base_start, base_end) in base_config.windows.splits(unlock_test).items():
        if any(split not in m["scored_splits"] for m in manifests):
            raise ValueError(f"Both manifests must contain the {split} split")
        cand_start, cand_end = cand_config.windows.splits(unlock_test)[split]
        start, end = max(base_start, cand_start), min(base_end, cand_end)
        if start >= end:
            raise ValueError(f"Experiments have no overlapping {split} dates")
        lead_order = {"day_ahead": (0,), "medium_term": MEDIUM_LEADS, "ultra_short": ULTRA_LEADS}[task]
        by_lead, base_versions, cand_versions = {}, [], []
        for lead in lead_order:
            grid = prediction_grid(turbines, start, end, task=task, lead=lead)
            options = {} if task == "day_ahead" else {"lead": lead}
            base_actual, base_forecast = _align(baseline_dir, split, grid, start, end, len(turbines), **options)
            cand_actual, cand_forecast = _align(candidate_dir, split, grid, start, end, len(turbines), **options)
            site_base = _fleet_forecast(baseline_dir, baseline, base_actual, base_forecast, split, start, end,
                                       task=task, lead=lead)
            site_candidate = _fleet_forecast(candidate_dir, candidate, cand_actual, cand_forecast, split, start, end,
                                            task=task, lead=lead)
            by_lead[lead] = _cohorts(turbines, base_actual, cand_actual, base_forecast, cand_forecast, site_base,
                                     site_candidate, start, capacity, bootstrap, task, lead)
            if task == "ultra_short":
                base_versions.append(base_forecast)
                cand_versions.append(cand_forecast)
        if task == "ultra_short":
            b_mean, c_mean = np.mean(base_versions, axis=0), np.mean(cand_versions, axis=0)
            main_cohorts = _cohorts(turbines, base_actual, cand_actual, b_mean, c_mean, b_mean.sum(axis=1),
                                     c_mean.sum(axis=1), start, capacity, bootstrap, task)
        else:
            main_cohorts = by_lead[4 if task == "medium_term" else 0]
        if not any(row["baseline"]["paired_points"] for row in main_cohorts["per_turbine"].values()):
            raise ValueError(f"No common finite prediction and actual pairs in {split}")
        periods[split] = {"start": start.isoformat(), "end_exclusive": end.isoformat(), **main_cohorts}
        if task != "day_ahead":
            periods[split]["by_lead"] = by_lead
        if cand_config.document["evaluation"]["compare_15m"]:
            shared_reference = np.isfinite(base_actual) & np.isfinite(cand_actual)
            actual = np.where(shared_reference.all(axis=1), base_actual.sum(axis=1), np.nan)
            cycles = tuple(cfg.document["data"]["gfs"]["cycle_utc"] for cfg in (base_config, cand_config))
            periods[split]["policy_15m"] = compare_resampled_fleet(
                actual, site_base, site_candidate, start, capacity["fleet_sum_kw"], bootstrap, cycles,
            )
    return {
        "baseline": baseline["experiment_id"], "candidate": candidate["experiment_id"],
        "task": task,
        "fleet_prediction_sources": [m.get("fleet_prediction_source", "turbine_sum") for m in manifests],
        "rule_version": GX_RULE, "bootstrap": bootstrap, "periods": periods,
    }


def _display(value, *, scale=1, signed=False) -> str:
    if value is None:
        return "—"
    return format(value * scale, "+.3f" if signed else ".3f")


def _delta(baseline, candidate):
    return None if baseline is None or candidate is None else candidate - baseline


def _pair(baseline, candidate, *, scale=1) -> str:
    delta = _display(_delta(baseline, candidate), scale=scale, signed=True)
    return f"{_display(baseline, scale=scale)} → {_display(candidate, scale=scale)} ({delta})"


def comparison_markdown(comparison: dict) -> str:
    baseline, candidate = comparison["baseline"], comparison["candidate"]
    block = comparison["bootstrap"]["calendar_block_days"]
    lines = [f"# {baseline} 对比 {candidate}", "",
             f"差值为候选减基线。原生 10 分钟广西研究代理评分和出力分段共用基线训练容量，置信区间使用 {block} 天日历块。"
             "逐日评分取共同完整日，点误差取共同有效点。"]
    if comparison["fleet_prediction_sources"] != ["turbine_sum", "turbine_sum"]:
        before, after = comparison["fleet_prediction_sources"]
        lines.append(f"十机实测为网侧功率求和。场站预测来源为 `{before}` → `{after}`。")
    if comparison["task"] == "ultra_short":
        lines.append("主表以每个目标的 24 次预测均值计分，采用原生 10 分钟研究代理与 65% 达标线。")
    elif comparison["task"] == "medium_term":
        lines.append("主表对应中期 D+4（第 73–96 小时），按公开细则的 40% 门槛统计。其余提前日的 60% 仅为研究参照线。")
    for split, period in comparison["periods"].items():
        turbines = period["per_turbine"]
        fleet_label = "十机求和" if len(turbines) == 10 else f"{len(turbines)} 台求和"
        cohorts = [(fleet_label, period["fleet_sum"]), *turbines.items()]
        lines += ["", f"## {split} · {period['start']} 至 {period['end_exclusive']}（不含）", "",
                  "| 机组 | 基线准确率 % | 候选准确率 % | Δ pp | 95% CI pp | 基线/候选达标日 | 新增达标 | 新增失守 | 共同完整日 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, row in cohorts:
            b, c = row["baseline"], row["candidate"]
            paired = row["paired_daily_comparison"]
            ci = paired["accuracy_difference_95pct"]
            interval = "—" if ci is None else f"[{_display(ci[0], scale=100)}, {_display(ci[1], scale=100)}]"
            lines.append(f"| {name} | {_display(b['mean_daily_accuracy'], scale=100)} "
                         f"| {_display(c['mean_daily_accuracy'], scale=100)} "
                         f"| {_display(paired['mean_accuracy_difference'], scale=100, signed=True)} | {interval} "
                         f"| {b['passing_days']}/{c['passing_days']} | {paired['newly_passing_days']} "
                         f"| {paired['newly_failing_days']} | {b['complete_days']}/{b['expected_days']} |")

        lines += ["", "| 机组 | 共同点数 | Δ MAE kW | Δ RMSE kW | Δ Bias kW | 单侧点覆盖率 %（Δ pp） | "
                  "单侧完整日覆盖率 %（Δ pp） | 共同点/日覆盖率 % |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name, row in cohorts:
            b, c = row["baseline"], row["candidate"]
            raw_b, raw_c = b["raw_errors_kw"] or {}, c["raw_errors_kw"] or {}
            deltas = [_display(_delta(raw_b.get(metric), raw_c.get(metric)), signed=True)
                      for metric in ("MAE", "RMSE", "Bias")]
            b_cov, c_cov = row["baseline_coverage"], row["candidate_coverage"]
            points = _pair(b_cov["point_coverage"], c_cov["point_coverage"], scale=100)
            days = _pair(b_cov["complete_day_coverage"], c_cov["complete_day_coverage"], scale=100)
            joint = f"{_display(b['point_coverage'], scale=100)} / {_display(b['complete_day_coverage'], scale=100)}"
            lines.append(f"| {name} | {b['paired_points']}/{b['expected_points']} | {' | '.join(deltas)} "
                         f"| {points} | {days} | {joint} |")

        labels = {"below_20pct": "<20%", "20_to_below_80pct": "20%–<80%", "at_least_80pct": "≥80%"}
        if contributions := period["fleet_sum"].get("score_contributions_pp"):
            pieces = "，".join(f"{label} 为 {contributions[band]:+.4f}" for band, label in labels.items())
            lines += ["", f"{fleet_label}在共同完整日的准确率差按实测出力分解（百分点），{pieces}。"]
        lines += ["", "| 机组 | 出力段（占训练容量） | 共同点数 | Δ MAE MW | Δ RMSE MW | Δ Bias MW | 样本提示 |",
                  "|---|---|---:|---:|---:|---:|---|"]
        for name, row in cohorts:
            for band, label in labels.items():
                b = row["baseline"]["power_bands_mw"][band]
                c = row["candidate"]["power_bands_mw"][band]
                raw_b, raw_c = b["errors_mw"] or {}, c["errors_mw"] or {}
                deltas = [_display(_delta(raw_b.get(metric), raw_c.get(metric)), signed=True)
                          for metric in ("MAE", "RMSE", "Bias")]
                notice = "样本过少，仅作描述性参考" if b["n"] < 30 else ""
                lines.append(f"| {name} | {label} | {b['n']} | {' | '.join(deltas)} | {notice} |")
        if policy := period.get("policy_15m"):
            lines += [
                "", f"十机汇总使用共同可计 96 点政策代理的 {policy['shared_complete_days']}/{policy['expected_days']} 日。",
                "", "| 分辨率 | 基线准确率 % | 候选准确率 % | Δ pp | 95% CI pp | 基线/候选达标日 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for resolution in ("10m", "15m"):
                b, c = (policy["per_resolution"][resolution][key] for key in ("baseline", "candidate"))
                paired = policy[f"days_{resolution}"]
                ci = paired["accuracy_difference_95pct"]
                interval = "—" if ci is None else f"[{_display(ci[0], scale=100)}, {_display(ci[1], scale=100)}]"
                lines.append(f"| {resolution} | {_display(b['mean_daily_accuracy'], scale=100)} | "
                             f"{_display(c['mean_daily_accuracy'], scale=100)} | "
                             f"{_display(paired['mean_accuracy_difference'], scale=100, signed=True)} | {interval} | "
                             f"{b['passing_days']}/{c['passing_days']} |")
        if leads := period.get("by_lead"):
            lines += ["", "| 提前量 | 十机 Δ pp | 95% CI pp | 基线/候选达标日 | 共同完整日 | 十机 Δ MAE/RMSE/Bias kW |",
                      "|---|---:|---:|---:|---:|---:|"]
            for lead, lead_result in leads.items():
                row = lead_result["fleet_sum"]
                b, c = row["baseline"], row["candidate"]
                paired = row["paired_daily_comparison"]
                ci = paired["accuracy_difference_95pct"]
                interval = "—" if ci is None else f"[{_display(ci[0], scale=100)}, {_display(ci[1], scale=100)}]"
                errors = " / ".join(_display(_delta((b["raw_errors_kw"] or {}).get(key),
                                                     (c["raw_errors_kw"] or {}).get(key)), signed=True)
                                    for key in ("MAE", "RMSE", "Bias"))
                label = f"D+{lead}" if comparison["task"] == "medium_term" else f"{lead}m"
                lines.append(f"| {label} | {_display(paired['mean_accuracy_difference'], scale=100, signed=True)} "
                             f"| {interval} | {b['passing_days']}/{c['passing_days']} "
                             f"| {b['complete_days']}/{b['expected_days']} | {errors} |")
    return "\n".join(lines)

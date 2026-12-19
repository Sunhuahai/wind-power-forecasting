"""Verified champion model registry, new-data inference entry, and honest fallback.

This module never reads the held-out test split.  It only uses the frozen
validation artifacts and the local training/validation archives registered by
the champion experiment configs.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "runs"
PORTABLE_ROOT = RUNS / "champion_portable"
CONFIG_DIR = ROOT / "configs" / "experiments"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    task: str
    display_name: str
    config: str
    frozen_run: str
    role: str
    threshold: float
    primary_lead: int | tuple[int, ...]
    required_snapshots: tuple[str, ...] = ()


CHAMPIONS = {
    "ultra_short": ModelSpec(
        "v7_us_01_ifs_spatial_3x3_rolling", "ultra_short", "空间风场网络",
        "v7_us_01_ifs_spatial_3x3_rolling.json", "v7_us_01_ifs_spatial_3x3_rolling",
        "champion", 0.60, (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140,
                            150, 160, 170, 180, 190, 200, 210, 220, 230, 240),
        ("1FHQ2G46NVB9HG3TYFJ0", "B4R78CVRHN7JF80GASN0"),
    ),
    "day_ahead": ModelSpec(
        "v38_d1_01_season_upwind_timexer", "day_ahead", "多源时序融合",
        "v38_d1_01_season_upwind_timexer.json", "v38_d1_01_season_upwind_timexer",
        "champion", 0.60, 1,
        ("1FHQ2G46NVB9HG3TYFJ0", "B4R78CVRHN7JF80GASN0",
         "554288869446f4b525bf77485f2f640b5a093a5bc26ca0ba7b43409387d0c6b1",
         "17538a4e4165e81bb24437596a2ef6a675ce170ecda9619de6b1e7c4b4ddbd3b",
         "f1a405452a0f86a2573496bd3e75905f49c3ee33cc33c3200b9ad629e1dae171"),
    ),
    "medium_term": ModelSpec(
        "v33_med_01_d4_oof_weights", "medium_term", "分时效加权融合",
        "v33_med_01_d4_oof_weights.json", "v33_med_01_d4_oof_weights",
        "champion", 0.40, 4,
        ("1FHQ2G46NVB9HG3TYFJ0", "B4R78CVRHN7JF80GASN0", "G1ZWCYM0BXRPX9KCFYG0"),
    ),
}

BASELINES = {
    "ultra_short": [
        ("v6_us_01_ifs_ens_rolling", "集合风场融合", "baseline"),
        ("v2_us_01_dedicated_oof", "历史功率对照", "comparison"),
    ],
    "day_ahead": [
        ("v6_d1_01_ifs_ens_spatial_3x3", "集合风场融合", "baseline"),
    ],
    "medium_term": [
        ("v6_med_02_d4_gefs_ens", "GFS 固定融合", "baseline"),
        ("v40_med_01_d4_timexer_cross_attn", "时序注意力对照", "comparison"),
    ],
}

TASK_NAMES = {"ultra_short": "超短期", "day_ahead": "日前", "medium_term": "中期"}


def today_cst() -> date:
    return (datetime.now(UTC) + timedelta(hours=8)).date()


def config_document(task: str) -> dict:
    return json.loads((CONFIG_DIR / CHAMPIONS[task].config).read_text(encoding="utf-8"))


def validation_windows(task: str) -> tuple[date, date]:
    windows = config_document(task)["data"]["windows"]
    return date.fromisoformat(windows["validation_start"]), date.fromisoformat(windows["validation_end_exclusive"])


def portable_status(task: str) -> dict:
    """Verify trusted portable weight artifacts without loading torch or touching DB."""
    import hashlib

    folder = PORTABLE_ROOT / task
    manifest_path = folder / "manifest.json"
    metadata_path = folder / "metadata.json"
    if not manifest_path.is_file() or not metadata_path.is_file():
        return {"available": False, "artifact": str(folder), "reason": "尚未导出可携带权重/变换制品", "target_day": None}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if manifest.get("origin") != "WindDesk internal training export" or manifest.get("trusted") is not True:
            raise ValueError("非内部可信导出")
        if metadata.get("test_unlocked") is not False:
            raise ValueError("测试集标记异常")
        for name, expected in manifest.get("sha256", {}).items():
            path = folder / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"校验失败: {name}")
        input_name = metadata.get("input_slice", "input_validation_slice.npz")
        if not (folder / input_name).is_file():
            raise ValueError("缺少输入特征切片")
        live = None
        live_meta_path = folder / "input_live_issue.json"
        live_input_path = folder / "input_live_issue.npz"
        if task == "ultra_short" and live_meta_path.is_file() and live_input_path.is_file():
            live_meta = json.loads(live_meta_path.read_text(encoding="utf-8"))
            if live_meta.get("test_unlocked") is not False:
                raise ValueError("模拟实时切片测试锁状态异常")
            if live_meta.get("kind") != "simulated_live_issue_history_scada_nwp":
                raise ValueError("模拟实时切片类型异常")
            start, stop = validation_windows(task)
            live_day = date.fromisoformat(str(live_meta.get("target_day")))
            if not start <= live_day < stop:
                raise ValueError("模拟实时切片目标日不在验证窗")
            digests = manifest.get("sha256", {})
            for name in ("input_live_issue.npz", "input_live_issue.json"):
                if name not in digests or hashlib.sha256((folder / name).read_bytes()).hexdigest() != digests[name]:
                    raise ValueError(f"模拟实时切片校验失败: {name}")
            live = {
                "target_day": live_meta["target_day"], "issue_at": live_meta["issue_at"],
                "input_file": "input_live_issue.npz", "input_sha256": digests["input_live_issue.npz"],
                "mode": live_meta["kind"], "future_steps": live_meta.get("future_steps"),
                "leads_minutes": live_meta.get("leads_minutes"),
                "no_live_site_feed": bool(live_meta.get("no_live_site_feed", True)),
                "causal_policy": live_meta.get("causal_policy"),
                "validation_reference": live_meta.get("validation_reference"),
            }
        return {"available": True, "artifact": str(folder), "reason": "可携带权重与变换校验通过",
                "target_day": metadata.get("validation_target_day"), "experiment_id": metadata.get("experiment_id"),
                "format": manifest.get("format"), "input_slice": str(folder / input_name),
                "input_sha256": manifest.get("sha256", {}).get(input_name),
                "runtime": metadata.get("portable_runtime", "windpower.fleet.champion_portable"),
                "live_issue": live}
    except Exception as exc:
        return {"available": False, "artifact": str(folder), "reason": f"可携带制品校验失败: {exc}", "target_day": None}


def _days(task: str, model_id: str) -> list[dict]:
    return list(_days_cached(task, model_id, str(RUNS)))


@lru_cache(maxsize=64)
def _days_cached(task: str, model_id: str, runs_root: str) -> tuple[dict, ...]:
    path = Path(runs_root) / model_id / "per_day.csv"
    if not path.is_file():
        return ()
    spec = CHAMPIONS[task]
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("split") != "validation" or row.get("scope") != "fleet_sum":
                continue
            if row.get("complete", "").lower() not in ("true", "1"):
                continue
            if "lead" in row and row["lead"] != "":
                lead = int(row["lead"])
                if spec.primary_lead == 4 and lead != 4:
                    continue
                if spec.task == "ultra_short" and lead != 0:
                    continue
                if spec.task == "day_ahead" and lead != 1:
                    continue
            try:
                accuracy = float(row["accuracy"])
            except (TypeError, ValueError):
                continue
            if accuracy != accuracy:
                continue
            rows.append({"target_day": row["target_day"], "accuracy": accuracy,
                         "passed": bool(row.get("passed", "").lower() in ("true", "1"))})
    # Ultra's per_day.csv has per-lead mean rows and one lead=0 mean-of-24 summary.
    dedup = {}
    for row in rows:
        dedup[row["target_day"]] = row
    return tuple(dedup[key] for key in sorted(dedup))


def calibration(task: str, model_id: str, minimum_days: int = 30) -> dict:
    """Per-model historical pass frequency, never borrowing another model's score."""
    rows = _days(task, model_id)
    spec = CHAMPIONS[task] if model_id == CHAMPIONS[task].id else None
    threshold = spec.threshold if spec else (0.60 if task != "medium_term" else 0.40)
    hits = sum(1 for row in rows if row.get("passed", row["accuracy"] >= threshold))
    days = len(rows)
    probability = round(hits / days, 4) if days >= minimum_days else None
    return {
        "model_id": model_id,
        "basis": "该算法本机验证完整日历史达标频率",
        "threshold": threshold,
        "days": days,
        "hits": hits,
        "probability": probability,
        "note": None if probability is not None else f"样本不足（{days}/{minimum_days} 个完整验证日），不输出概率",
        "scope": "validation_only_research_proxy",
    }


def catalog(task: str | None = None) -> dict:
    tasks = [task] if task in CHAMPIONS else list(CHAMPIONS)
    result = {}
    for key in tasks:
        spec = CHAMPIONS[key]
        portable = portable_status(key)
        verified = (RUNS / spec.frozen_run / "per_day.csv").is_file()
        entries = [{
            "id": spec.id, "name": spec.display_name, "role": "champion",
            "threshold": spec.threshold, "available": portable["available"] and verified,
            "verified_validation": verified, "portable_target_day": portable.get("target_day"),
            "portable_reason": portable["reason"],
            "calibration": calibration(key, spec.id),
        }]
        for model_id, name, role in BASELINES[key]:
            entries.append({
                "id": model_id, "name": name, "role": role,
                "threshold": spec.threshold, "available": (RUNS / model_id / "per_day.csv").is_file(),
                "calibration": calibration(key, model_id),
            })
        entries.append({
            "id": "desktop-lightweight", "name": "轻量后备模型", "role": "fallback",
            "threshold": spec.threshold, "available": (ROOT / "src/windpower/fleet/desktop_models.py").is_file(),
            "calibration": {"days": 0, "hits": 0, "probability": None,
                            "note": "轻量后备未做完整日历史校准，不输出概率",
                            "basis": "fallback", "scope": "research_proxy"},
        })
        result[key] = {"task_name": TASK_NAMES[key], "models": entries}
    return result


def _connect():
    from windpower.fleet.data import local_database

    return local_database()


@lru_cache(maxsize=32)
def _snapshot_dates(table: str, snapshot: str, column: str) -> tuple[str | None, str | None, int]:
    try:
        with _connect().connect() as conn, conn.connection.cursor() as cursor:
            row = cursor.execute(
                f"SELECT min({column}), max({column}), count(*) FROM {table} WHERE snapshot=%s",
                (snapshot,),
            ).fetchone()
        if not row:
            return None, None, 0
        return (row[0].isoformat() if row[0] else None,
                row[1].isoformat() if row[1] else None, int(row[2] or 0))
    except Exception:
        return None, None, 0


def database_snapshot_status(task: str) -> list[dict]:
    spec = CHAMPIONS[task]
    checks = []
    definitions = {
        "1FHQ2G46NVB9HG3TYFJ0": [("research_nwp.fleet_gfs_d1", "valid_at")],
        "B4R78CVRHN7JF80GASN0": [("research_nwp.fleet_ifs_ens_stats", "issued_at")],
        "554288869446f4b525bf77485f2f640b5a093a5bc26ca0ba7b43409387d0c6b1":
            [("research_nwp.fleet_ecmwf_12z_members", "issued_at")],
        "17538a4e4165e81bb24437596a2ef6a675ce170ecda9619de6b1e7c4b4ddbd3b":
            [("research_nwp.fleet_ecmwf_12z_members", "issued_at")],
        "f1a405452a0f86a2573496bd3e75905f49c3ee33cc33c3200b9ad629e1dae171":
            [("research_nwp.fleet_ecmwf_12z_members", "issued_at")],
        "G1ZWCYM0BXRPX9KCFYG0": [("research_nwp.fleet_gefs_ens_stats", "issued_at")],
    }
    for snapshot in spec.required_snapshots:
        found = False
        for table, column in definitions.get(snapshot, ()):
            left, right, count = _snapshot_dates(table, snapshot, column)
            if count:
                found = True
                checks.append({"snapshot": snapshot, "table": table, "min": left, "max": right,
                               "rows": count, "ok": True})
        if not found:
            checks.append({"snapshot": snapshot, "table": None, "ok": False,
                           "reason": "本机数据库未找到该快照，需先回补或连接完整训练/验证归档"})
    return checks


def nwp_sync_status(target: date | None = None) -> dict:
    latest = RUNS / "nwp_sync" / "latest.json"
    if not latest.is_file():
        return {"ok": False, "reason": "尚未运行七源气象采集；请执行 windpower sync-nwp", "sources": []}
    try:
        summary = json.loads(latest.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ok": False, "reason": f"采集状态文件无效: {exc}", "sources": []}
    want = target or (today_cst() + timedelta(days=1))
    slots = [slot for slot in summary.get("slots", []) if slot.get("target_day") == want.isoformat()]
    by_source = {}
    for slot in slots:
        entry = by_source.setdefault(slot["source"], {"ok": 0, "expected": 0, "latest_received": None})
        entry["expected"] += 1
        if slot.get("status") == "ok":
            entry["ok"] += 1
        if slot.get("received_at"):
            value = slot["received_at"]
            if entry["latest_received"] is None or value > entry["latest_received"]:
                entry["latest_received"] = value
    sources = []
    for name in sorted(by_source):
        row = by_source[name]
        sources.append({"source": name, **row, "complete": row["ok"] == row["expected"] and row["expected"] > 0})
    return {
        "ok": bool(summary.get("primary_complete")) and summary.get("primary_target") == want.isoformat(),
        "target_day": want.isoformat(),
        "run_at": summary.get("run_at"),
        "primary_target": summary.get("primary_target"),
        "counts": summary.get("counts", {}),
        "sources": sources,
        "reason": None if sources else f"七源采集账本没有 {want.isoformat()} 的槽位；请运行 windpower sync-nwp 或离线演练",
    }


def input_status(task: str, target: date | None = None) -> dict:
    if task not in CHAMPIONS:
        raise ValueError("任务须为 ultra_short、day_ahead 或 medium_term")
    start, stop = validation_windows(task)
    target = target or stop - timedelta(days=1)
    missing, actions = [], []
    if not start <= target < stop:
        missing.append("目标日期超出已冻结验证输入窗口")
        actions.append(f"授权验证窗口为 {start.isoformat()} 至 {(stop - timedelta(days=1)).isoformat()}；"
                       "新日期须先接入实时逐机SCADA与多源历史气象缓存，不能套用验证冻结快照")
    checks = database_snapshot_status(task)
    for item in checks:
        if not item["ok"]:
            missing.append(f"缺少气象快照 {item['snapshot']}")
            actions.append(str(item.get("reason", "补齐采集缓存")))
    nwp = nwp_sync_status(today_cst() + timedelta(days=1))
    if target == today_cst() + timedelta(days=1) and not nwp["ok"]:
        missing.append("次日七源气象采集未齐备")
        actions.append(nwp["reason"] or "运行 windpower sync-nwp，并检查 --health")
    if target > date(2026, 10, 19):
        missing.append("本机逐机 SCADA 归档止于 2026-10-19，且测试期锁定不可用于训练/评估")
        actions.append("将最新逐机十分钟 SCADA 增量入库，并仅使用训练/验证窗或新采集实时数据；"
                       "当前七源缓存只含近期 NWP，缺少对齐的逐机 SCADA 与历史多源上下文")
    # A target inside the registered validation window is immediately runnable from local archives.
    ready = not missing and start <= target < stop and all(item["ok"] for item in checks)
    portable = portable_status(task)
    portable_ready = bool(portable["available"] and portable.get("target_day") == target.isoformat())
    live = portable.get("live_issue") or {}
    live_ready = bool(portable["available"] and live.get("target_day") == target.isoformat())
    inference_ready = portable_ready or live_ready
    if not inference_ready and ready:
        missing = [*missing, "该目标日缺少已导出的可携带权重/输入切片"]
        actions = [*actions, "在授权开发环境运行 scripts/export_champion_artifacts.py 导出该任务权重与变换；"
                            "V7 另可用 scripts/build_v7_live_input.py 构建经验证窗因果模拟起报切片"]
    return {
        "task": task, "task_name": TASK_NAMES[task], "target_day": target.isoformat(),
        "ready": ready, "inference_ready": inference_ready, "missing": missing, "actions": actions,
        "portable": portable,
        "snapshots": checks, "nwp_sync": nwp,
        "data_time": {"validation_start": start.isoformat(), "validation_end_exclusive": stop.isoformat(),
                      "scada_archive_max": "2026-10-19（测试期锁定，仅用验证截止 2026-04-19 前数据）"},
    }


def model_decision(task: str, target: date | None = None, requested: str | None = None) -> dict:
    """Select the champion with explicit fallback and degradation reasons."""
    spec = CHAMPIONS[task]
    status = input_status(task, target)
    catalog_rows = catalog(task)[task]["models"]
    requested = requested or spec.id
    match = next((row for row in catalog_rows if row["id"] == requested), None)
    if match is None:
        raise ValueError("请求的算法不在模型目录中")
    portable_ready = bool(status.get("inference_ready"))
    if match["role"] == "fallback":
        chosen = match
        degraded = True
        reason = "用户选择轻量后备模型；不输出历史概率"
    elif match["role"] == "champion" and match.get("available") and portable_ready:
        chosen = match
        degraded = False
        reason = "可携带权重、变换与该目标日输入切片校验通过，无需训练库即可推理"
    elif match["role"] == "baseline" and status.get("ready"):
        chosen = match
        degraded = True
        reason = "对照算法仅用于验证回放，不作为在线主力推理"
    else:
        fallback = next((row for row in catalog_rows if row["role"] == "fallback"), None)
        chosen = fallback or {"id": None, "name": "无可用模型", "role": "none", "calibration": {}}
        degraded = True
        why = []
        if match["role"] == "champion" and not match.get("available"):
            why.append("尚未导出自有可信权重与变换制品")
        why.extend(status["missing"] or ["输入未就绪"])
        reason = "；".join(why)
    return {
        "task": task, "task_name": TASK_NAMES[task], "requested": match["name"],
        "selected_id": chosen["id"], "selected_name": chosen["name"], "role": chosen["role"],
        "degraded": degraded, "reason": reason, "input_ready": status["ready"],
        "portable_ready": portable_ready,
        "missing_inputs": status["missing"], "actions": status["actions"],
        "data_time": status["data_time"], "confidence": chosen.get("calibration"),
        "prediction_kind": ("portable_inference" if chosen["role"] == "champion" and not degraded
                            else "fallback_inference" if chosen["role"] == "fallback" else "unavailable"),
    }


def recommendation_forward_report(task: str) -> dict:
    """Walk-forward compare an OOF-selected champion against fixed baselines on same days.

    At each validation day, the chooser uses only earlier complete validation
    days (minimum 30) and picks the candidate with the best prior mean accuracy.
    All compared days use the identical target-day set.
    """
    champion = CHAMPIONS[task].id
    candidates = [champion, *[row[0] for row in BASELINES[task]]]
    histories = {model_id: {row["target_day"]: row for row in _days(task, model_id)}
                 for model_id in candidates}
    common = sorted(set.intersection(*(set(histories[model_id]) for model_id in candidates)))
    threshold = CHAMPIONS[task].threshold
    evaluated = []
    for index, day in enumerate(common):
        prior_days = common[:index]
        if len(prior_days) < 30:
            continue
        scores = {}
        for model_id in candidates:
            prior = [histories[model_id][d]["accuracy"] for d in prior_days if d in histories[model_id]]
            scores[model_id] = sum(prior) / len(prior) if prior else float("-inf")
        picked = max(candidates, key=lambda model_id: scores[model_id])
        row = {
            "target_day": day,
            "selected": picked,
            "selected_accuracy": histories[picked][day]["accuracy"],
            "champion_accuracy": histories[champion][day]["accuracy"],
            "baseline_accuracy": histories[candidates[1]][day]["accuracy"] if len(candidates) > 1 else None,
        }
        row["selected_passed"] = histories[picked][day].get("passed", histories[picked][day]["accuracy"] >= threshold)
        row["champion_passed"] = histories[champion][day].get("passed", histories[champion][day]["accuracy"] >= threshold)
        evaluated.append(row)
    def mean(key):
        values = [row[key] for row in evaluated if row.get(key) is not None]
        return sum(values) / len(values) if values else None
    summary = {
        "task": task, "candidate_ids": candidates,
        "rule": "仅使用前序完整验证日（至少30日），选先验日均准确率最高者",
        "same_sample_days": len(evaluated),
        "selected_mean_accuracy": mean("selected_accuracy"),
        "champion_mean_accuracy": mean("champion_accuracy"),
        "baseline_mean_accuracy": mean("baseline_accuracy"),
        "selected_passing_days": sum(row["selected_passed"] for row in evaluated),
        "champion_passing_days": sum(row["champion_passed"] for row in evaluated),
        "champion_selection_share": (sum(row["selected"] == champion for row in evaluated) / len(evaluated)
                                     if evaluated else None),
        "warning": None if evaluated else "共同完整验证日不足 31 天，无法给出前向推荐比较",
    }
    summary["delta_vs_champion"] = (
        summary["selected_mean_accuracy"] - summary["champion_mean_accuracy"]
        if summary["selected_mean_accuracy"] is not None and summary["champion_mean_accuracy"] is not None else None
    )
    return summary


def compare_prediction_dirs(task: str, frozen_dir: Path, candidate_dir: Path) -> dict:
    """Pointwise compare validation predictions from frozen and fresh inference runs."""
    import polars as pl

    key = ["turbine", "valid_at", "lead"]
    required = ["turbine", "valid_at", "lead", "actual_kw", "prediction_kw"]

    def load(folder: Path):
        frame = pl.read_parquet(folder / "predictions.parquet")
        missing = [column for column in required if column not in frame.columns and column != "lead"]
        if missing:
            raise ValueError(f"{folder} 缺少预测列: {missing}")
        if "split" in frame.columns:
            frame = frame.filter(pl.col("split") == "validation")
        if "lead" not in frame.columns:
            frame = frame.with_columns(pl.lit(0).alias("lead"))
        return frame.select(["turbine", "valid_at", "lead", "actual_kw", "prediction_kw"])

    left, right = load(frozen_dir), load(candidate_dir)
    merged = left.rename({"prediction_kw": "frozen_kw", "actual_kw": "frozen_actual"}).join(
        right.rename({"prediction_kw": "fresh_kw", "actual_kw": "fresh_actual"}),
        on=key, how="inner", validate="1:1",
    )
    if not merged.height:
        raise ValueError("两次预测没有共同验证点；请确认起报日、turbine、valid_at 和 lead 对齐")
    if right.height > left.height or merged.height != right.height:
        raise ValueError(f"复跑样本应对齐冻结样本的子集：冻结 {left.height}，复跑 {right.height}，共同 {merged.height}")
    actual_diff = merged.select((pl.col("frozen_actual") - pl.col("fresh_actual")).abs().max()).item()
    finite = merged.filter(pl.col("frozen_kw").is_finite() & pl.col("fresh_kw").is_finite())
    mask_mismatch = merged.filter(pl.col("frozen_kw").is_finite() != pl.col("fresh_kw").is_finite()).height
    max_diff = (finite.select((pl.col("fresh_kw") - pl.col("frozen_kw")).abs().max()).item()
                if finite.height else None)
    days = merged.select(pl.col("valid_at").dt.date().n_unique()).item()
    return {
        "task": task,
        "frozen_dir": str(frozen_dir), "candidate_dir": str(candidate_dir),
        "samples": merged.height, "complete_days": int(days),
        "frozen_samples": left.height, "candidate_samples": right.height,
        "subset_comparison": left.height != right.height,
        "max_abs_diff_kw": float(max_diff) if max_diff is not None else None,
        "actual_max_abs_diff_kw": float(actual_diff or 0.0),
        "finite_mask_mismatches": int(mask_mismatch),
        "exact_match": max_diff is not None and max_diff <= 1e-9 and mask_mismatch == 0,
    }


def live_validation_config(task: str, target: date, out_dir: Path) -> Path:
    """Write a validation-only single-target config using only the original train window."""
    start, stop = validation_windows(task)
    if not start <= target < stop:
        raise ValueError(
            f"目标日 {target.isoformat()} 不在冻结验证窗口 {start.isoformat()} 至 {(stop - timedelta(days=1)).isoformat()}；"
            "实时新日期需要先补齐采集缓存与逐机SCADA，不能读取测试集或伪造输入"
        )
    doc = config_document(task)
    doc = json.loads(json.dumps(doc))
    doc["experiment_id"] = f"{CHAMPIONS[task].id}_live_{target.strftime('%Y%m%d')}"
    doc["data"]["windows"]["validation_start"] = target.isoformat()
    doc["data"]["windows"]["validation_end_exclusive"] = (target + timedelta(days=1)).isoformat()
    path = out_dir / "config.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _curve_step_metadata(task: str) -> dict:
    """Explicit displayed-point step: 10 min raw for ultra-short, 1 h hourly means otherwise."""
    minutes = 10 if task == "ultra_short" else 60
    return {"step_minutes": minutes, "step_hours": minutes / 60.0}


def run_portable_inference(task: str, target: date, out_dir: Path, *, timeout: int = 120) -> Path:
    """Run DB-free portable inference in the isolated torch-free worker and compare with frozen day."""
    status = input_status(task, target)
    if not status.get("inference_ready"):
        raise RuntimeError("可携带推理未就绪：" + "；".join(status["missing"] + status["actions"]))
    portable = status["portable"]
    live = portable.get("live_issue") or {}
    live_mode = bool(task == "ultra_short" and live.get("target_day") == target.isoformat())
    input_slice = str(Path(portable["artifact"]) / live["input_file"]) if live_mode else portable["input_slice"]
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "portable_predictions.parquet"
    portable_python = os.environ.get("WINDPOWER_PORTABLE_PYTHON", sys.executable)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["DATABASE_URL"] = "postgresql+psycopg://offline:offline@127.0.0.1:1/offline"
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    subprocess.run([
        portable_python, "-m", "windpower.fleet.champion_portable", "predict",
        "--artifact", portable["artifact"], "--input", input_slice, "--output", str(output_path),
    ], cwd=ROOT, env=env, check=True, timeout=timeout)
    import polars as pl
    frozen_dir = RUNS / CHAMPIONS[task].frozen_run
    frozen_raw = pl.read_parquet(frozen_dir / "predictions.parquet").filter(
        (pl.col("split") == "validation") & (pl.col("valid_at").dt.date() == target)
    )
    if live_mode:
        issue_at = str(live["issue_at"])
        issue_dt = datetime.fromisoformat(issue_at)
        frozen_raw = frozen_raw.filter(
            (pl.col("issued_at").dt.date() == issue_dt.date())
            & (pl.col("issued_at").dt.hour() == issue_dt.hour)
            & (pl.col("issued_at").dt.minute() == issue_dt.minute)
        )
    portable_raw = pl.read_parquet(output_path)
    if portable_raw.schema["valid_at"].time_zone is None:
        portable_raw = portable_raw.with_columns(
            pl.col("valid_at").cast(pl.Datetime).dt.replace_time_zone("Asia/Shanghai"))
    if "lead" in portable_raw.columns:
        portable_raw = portable_raw.with_columns(pl.col("lead").cast(pl.Int32))
    if "lead" in frozen_raw.columns and "lead" in portable_raw.columns:
        frozen = frozen_raw.select(["turbine", "valid_at", "lead", "prediction_kw"]).with_columns(
            pl.col("lead").cast(pl.Int32)).rename({"prediction_kw": "frozen_kw"})
        portable_view = portable_raw.select(["turbine", "valid_at", "lead", "prediction_kw"]).rename(
            {"prediction_kw": "portable_kw"})
        join_keys = ["turbine", "valid_at", "lead"]
        by_lead_series = True
    else:
        frozen = frozen_raw.select(["turbine", "valid_at", "prediction_kw"]).rename(
            {"prediction_kw": "frozen_kw"})
        portable_view = portable_raw.select(["turbine", "valid_at", "prediction_kw"]).rename(
            {"prediction_kw": "portable_kw"})
        join_keys = ["turbine", "valid_at"]
        by_lead_series = False
    joined = frozen.join(portable_view, on=join_keys, how="inner", validate="1:1")
    if joined.height != frozen.height or joined.height != portable_view.height:
        raise ValueError(
            f"可携带推理样本未对齐：冻结 {frozen.height}，可携带 {portable_view.height}，共同 {joined.height}")
    diff = joined.select((pl.col("portable_kw") - pl.col("frozen_kw")).abs().max()).item()
    by_lead = None
    if by_lead_series:
        by_lead = {}
        for lead_value in sorted(joined["lead"].unique().to_list()):
            part = joined.filter(pl.col("lead") == lead_value)
            lead_diff = part.select((pl.col("portable_kw") - pl.col("frozen_kw")).abs().max()).item()
            by_lead[str(int(lead_value))] = {"samples": int(part.height),
                                             "max_abs_diff_kw": float(lead_diff or 0.0)}
    leads_list = (sorted(int(value) for value in portable_raw["lead"].unique().to_list())
                  if "lead" in portable_raw.columns else [])
    series_by_lead = {}
    default_lead = None
    if task == "ultra_short" and live_mode:
        curve = (portable_raw.group_by("valid_at").agg(pl.col("prediction_kw").sum().alias("kw")).sort("valid_at"))
        labels = [stamp.strftime("%H:%M") for stamp in curve["valid_at"].to_list()]
        values = [round(float(value) / 1000.0, 4) for value in curve["kw"].to_list()]
        series_block = {"labels": labels, "values_mw": values, "unit": "MW",
                        "aggregation": "future_24_steps",
                        **_curve_step_metadata(task),
                        "note": "单次模拟实时起报：历史逐机 SCADA+NWP 因果输入，未来 24 步，无未来实测"}
    elif leads_list:
        for lead_value in leads_list:
            part = portable_raw.filter(pl.col("lead") == lead_value)
            if task == "ultra_short":
                curve = (part.group_by("valid_at").agg(pl.col("prediction_kw").sum().alias("kw")).sort("valid_at"))
                labels = [stamp.strftime("%H:%M") for stamp in curve["valid_at"].to_list()]
                values = [round(float(value) / 1000.0, 4) for value in curve["kw"].to_list()]
                series_by_lead[str(lead_value)] = {
                    "lead_minutes": lead_value, "lead_unit": "minute",
                    **_curve_step_metadata(task),
                    "labels": labels, "values_mw": values,
                    "unit": "MW", "note": "十机合计，可携带权重在验证输入切片上的实际新推理",
                }
            else:
                fleet = (part.group_by("valid_at").agg(pl.col("prediction_kw").sum().alias("fleet_kw")).sort("valid_at"))
                hourly = (fleet.group_by(pl.col("valid_at").dt.truncate("1h").alias("hour"))
                          .agg((pl.col("fleet_kw").mean() / 1000.0).alias("mw")).sort("hour"))
                labels = [stamp.strftime("%H:%M") for stamp in hourly["hour"].to_list()]
                values = [round(float(value), 4) for value in hourly["mw"].to_list()]
                series_by_lead[str(lead_value)] = {
                    "lead": lead_value, "lead_days": lead_value, "lead_unit": "day",
                    **_curve_step_metadata(task),
                    "labels": labels, "values_mw": values, "unit": "MW",
                    "aggregation": "hourly_mean",
                    "note": "十机合计小时均值，可携带权重在固定验证输入切片上的实际新推理",
                }
        if task == "ultra_short":
            default_lead = 60 if 60 in leads_list else leads_list[0]
        elif task == "medium_term":
            default_lead = 4 if 4 in leads_list else leads_list[0]
        else:
            default_lead = 0 if 0 in leads_list else leads_list[0]
        series_block = series_by_lead[str(default_lead)]
    else:
        series_block = {"labels": [], "values_mw": [], "unit": "MW", "note": "无可输出提前量"}
    report = {
        "task": task, "target_day": target.isoformat(),
        "mode": "portable_db_free_simulated_live_issue" if live_mode else "portable_db_free",
        "samples": joined.height, "max_abs_diff_kw": float(diff or 0.0),
        "artifact": portable["artifact"], "input_slice": input_slice,
        "output": str(output_path), "database_required": False, "training_required": False,
        "test_unlocked": False, "series": series_block,
        "series_by_lead": series_by_lead, "leads": leads_list,
        "default_lead": default_lead,
        "comparison_reference_label": "导出时验证最大差",
    }
    if live_mode:
        report["issue_at"] = live["issue_at"]
        report["no_live_site_feed"] = True
        report["future_steps"] = live.get("future_steps")
        report["live_steps"] = len(series_block.get("labels") or [])
    if by_lead is not None:
        report["by_lead"] = by_lead
        report["leads"] = sorted(int(key) for key in by_lead)
    (out_dir / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path

def run_live_validation(task: str, target: date, out_dir: Path) -> Path:
    """Run the registered champion on one validation target day (real model inference)."""
    status = input_status(task, target)
    if not status["ready"]:
        raise RuntimeError("输入未就绪：" + "；".join(status["missing"] + status["actions"]))
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    config_path = live_validation_config(task, target, out_dir)
    run_dir = out_dir / "run"
    if run_dir.exists():
        raise ValueError(f"输出目录已存在，请更换新目录: {run_dir}")
    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    torch_python = ROOT / ".venv-torch" / "bin" / "python"
    if torch_python.is_file():
        env.setdefault("WINDPOWER_TORCH_PYTHON", str(torch_python))
    subprocess.run([sys.executable, "-m", "windpower.cli", "run-exp", str(config_path),
                    "--out-dir", str(run_dir)], cwd=ROOT, env=env, check=True)
    report = compare_prediction_dirs(task, RUNS / CHAMPIONS[task].frozen_run, run_dir)
    (out_dir / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_dir


def status_payload() -> dict:
    return {
        "models": catalog(),
        "portable": {task: portable_status(task) for task in CHAMPIONS},
        "decisions": {task: model_decision(task) for task in CHAMPIONS},
        "inputs": {task: input_status(task) for task in CHAMPIONS},
        "recommendations": {task: recommendation_forward_report(task) for task in CHAMPIONS},
        "scope": "validation_only_research_proxy; offline live inference path requires aligned real-time inputs",
        "test_unlocked": False,
    }

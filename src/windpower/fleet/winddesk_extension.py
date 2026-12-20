"""WindDesk local research endpoint. Keep hourly fleet outputs out of native scores."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import subprocess
import threading
import uuid
from collections import OrderedDict
from contextlib import closing
from datetime import date, datetime
from pathlib import Path

from .forecast_advice import recommend
from .wind_inference import BJ, predict

_JOBS: dict[str, dict] = {}
_JOB_LOCK = threading.Lock()
_MAX_JOBS = 64
_REPLAY_LOCK = threading.RLock()
_REPLAY_CACHE: OrderedDict[str, tuple[tuple, dict]] = OrderedDict()
_MAX_REPLAY_FILES = 4
_CATALOG_LOCK = threading.RLock()
_CATALOG_CACHE: tuple[tuple, dict] | None = None


def _prune_jobs() -> None:
    """Bound finished job records so long-lived sidecars do not leak memory."""
    if len(_JOBS) <= _MAX_JOBS:
        return
    for job_id in list(_JOBS):
        if len(_JOBS) <= _MAX_JOBS:
            break
        if _JOBS[job_id].get("state") in ("done", "error"):
            _JOBS.pop(job_id, None)


def _replay_payload(directory: Path, task: str, lead: int):
    path = directory / f"{task}.json"
    stat = path.stat()
    signature = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
                 getattr(stat, "st_ino", 0), getattr(stat, "st_dev", 0))
    key = str(path.resolve())
    with _REPLAY_LOCK:
        entry = _REPLAY_CACHE.get(key)
        if entry is not None and entry[0] == signature:
            _REPLAY_CACHE.move_to_end(key)
            data = entry[1]
        else:
            data = json.loads(path.read_bytes())
            _REPLAY_CACHE[key] = (signature, data)
            _REPLAY_CACHE.move_to_end(key)
            while len(_REPLAY_CACHE) > _MAX_REPLAY_FILES:
                _REPLAY_CACHE.popitem(last=False)
    if str(lead) not in data:
        raise ValueError("提前量超出范围")
    return data[str(lead)]


def _json(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


GRID_TOKEN_PREFIX = "grid-sha256:"


def grid_token(grid) -> str:
    """Derive a deterministic, non-locating opaque ID for a 2-element [lat, lon] grid."""
    if not isinstance(grid, (list, tuple)) or len(grid) != 2:
        raise ValueError("Unsupported station, source or grid")
    lat, lon = grid[0], grid[1]
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in (lat, lon)):
        raise ValueError("Unsupported station, source or grid")
    canonical = f"winddesk-grid-v1:{float(lat):.6f},{float(lon):.6f}".encode("ascii")
    return GRID_TOKEN_PREFIX + hashlib.sha256(canonical).hexdigest()[:24]


def calculate(request, model, references):
    """Use the same checked 18Z path as the collector, with no invented plant split."""
    if not isinstance(request, dict) or not isinstance(request.get("hours"), list):
        raise ValueError("请选择采集程序生成的 request.json")
    checked_request = dict(request, algorithm="all", minutes=60)
    model_grid = model.get("grid") if isinstance(model, dict) else None
    req_grid = checked_request.get("grid")
    if (isinstance(model_grid, str) and model_grid.startswith(GRID_TOKEN_PREFIX)
            and isinstance(req_grid, (list, tuple))):
        checked_request["grid"] = grid_token(req_grid)
    result = predict(checked_request, model)
    result["target_day"] = date.fromisoformat(request["target_day"]).isoformat()
    result["issued_at"] = datetime.fromisoformat(request["issued_at"]).astimezone(BJ).isoformat()
    result["received_at"] = datetime.fromisoformat(request["received_at"]).astimezone(BJ).isoformat()
    speed = [math.hypot(row["u100"], row["v100"]) for row in request["hours"]]
    result["advice"] = recommend(references, date.fromisoformat(result["target_day"]), speed)
    return result


def desktop_executable(directory: Path) -> Path:
    """Locate an explicitly bundled Wind Atlas desktop binary, never a user path."""
    name = "wind-atlas.exe" if os.name == "nt" else "wind-atlas"
    for base in (directory / "desktop", directory.parent / "WindAtlas"):
        exe = base / name
        if exe.is_file() and (base / "models.json").is_file():
            if exe.resolve().is_relative_to(base.resolve()):
                return exe
    raise ValueError("未找到 Wind Atlas 桌面端；请将桌面包解压到 WindDesk 目录的 WindAtlas 文件夹")


def launch_desktop(directory: Path):
    """Start only the checked companion binary; never accept a path from the browser."""
    exe = desktop_executable(directory)
    options = dict(cwd=str(exe.parent), stdin=subprocess.DEVNULL,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
    if os.name == "nt":
        options["creationflags"] = (getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                                    | getattr(subprocess, "DETACHED_PROCESS", 0))
    else:
        options["start_new_session"] = True
    try:
        subprocess.Popen([str(exe)], **options)
    except OSError as exc:
        raise ValueError("无法启动 Wind Atlas 桌面端") from exc
    return {"launched": True}



def _champion_module():
    try:
        from windpower.fleet import champion_runtime
        return champion_runtime
    except Exception:
        return None


def champion_status():
    """Return verified champion status; degrade honestly outside the project environment."""
    runtime = _champion_module()
    if runtime is not None:
        return runtime.status_payload()
    catalog_path = Path(__file__).with_name("champion_catalog.json")
    if catalog_path.is_file():
        payload = json.loads(catalog_path.read_text(encoding="utf-8"))
        payload["degraded_runtime"] = "当前为内部试用包，未随包提供 TimescaleDB/训练快照；仅展示已冻结模型目录与历史校准，新数据推理回退原软件模型。"
        return payload
    return {
        "models": {}, "decisions": {}, "inputs": {}, "recommendations": {},
        "degraded_runtime": "未找到主力模型运行时及模型目录；当前使用原软件既有模型。",
        "test_unlocked": False,
    }


def _packaged_catalog() -> dict:
    global _CATALOG_CACHE
    path = Path(__file__).with_name("champion_catalog.json")
    if not path.is_file():
        return {}
    stat = path.stat()
    signature = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
                 getattr(stat, "st_ino", 0), getattr(stat, "st_dev", 0))
    with _CATALOG_LOCK:
        if _CATALOG_CACHE is not None and _CATALOG_CACHE[0] == signature:
            return _CATALOG_CACHE[1]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    with _CATALOG_LOCK:
        _CATALOG_CACHE = (signature, data)
    return data


def _portable_module():
    try:
        from . import champion_portable
        return champion_portable
    except Exception:
        pass
    try:
        from windpower.fleet import champion_portable
        return champion_portable
    except Exception:
        return None


def _registry_module():
    try:
        from . import algorithm_registry
        return algorithm_registry
    except Exception:
        pass
    try:
        from windpower.fleet import algorithm_registry
        return algorithm_registry
    except Exception:
        return None


def _curve_step_metadata(task: str) -> dict:
    """Explicit displayed-point step for front-end energy integration.

    Reads from the unified algorithm registry when available; falls back to
    10-minute ultra-short / 60-minute day-ahead & medium-term defaults.
    """
    reg = _registry_module()
    if reg is not None:
        return reg.task_step_metadata(task)
    minutes = 10 if task == "ultra_short" else 60
    return {"step_minutes": minutes, "step_hours": minutes / 60.0}


def _series_by_lead_from_csv(path: Path, task: str = "ultra_short",
                             *, live_issue: bool = False) -> dict:
    """Parse one portable inference CSV and build all output-lead series once.

    The returned bundle carries every lead exported by the artifact so the UI
    can switch leads without rerunning inference. Simulated single-issue runs
    keep the full 24-step curve (all leads ordered by valid time) ungrouped.
    """
    import csv
    by_lead: dict[int, dict[str, float]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            raise ValueError("空预测文件")
        try:
            col_valid = header.index("valid_at")
            col_lead = header.index("lead")
            col_pred = header.index("prediction_kw")
        except ValueError as exc:
            raise ValueError("预测文件表头不完整") from exc
        width = len(header)
        for row in reader:
            if len(row) != width:
                continue
            lead = int(row[col_lead])
            stamp = row[col_valid]
            target = by_lead.setdefault(lead, {})
            target[stamp] = target.get(stamp, 0.0) + float(row[col_pred])

    leads = sorted(by_lead)
    if task == "ultra_short" and live_issue:
        combined: dict[str, float] = {}
        for per_lead in by_lead.values():
            for stamp, value in per_lead.items():
                combined[stamp] = combined.get(stamp, 0.0) + value
        stamps = sorted(combined)
        series = {
            "aggregation": "future_24_steps",
            **_curve_step_metadata(task),
            "labels": [stamp[11:16] for stamp in stamps],
            "values_mw": [round(combined[stamp] / 1000.0, 4) for stamp in stamps],
            "unit": "MW",
            "note": "单次模拟实时起报：历史逐机 SCADA+NWP 因果输入，未来 24 步，无未来实测",
        }
        return {"series": series, "leads": leads, "series_by_lead": {},
                "default_lead": None, "live_steps": len(stamps)}

    if not leads:
        raise ValueError("预测文件没有提前量数据")
    series_by_lead: dict[str, dict] = {}
    for lead in leads:
        per_time = by_lead[lead]
        stamps = sorted(per_time)
        if task == "ultra_short":
            block = {
                "lead_minutes": lead,
                "lead_unit": "minute",
                **_curve_step_metadata(task),
                "labels": [stamp[11:16] for stamp in stamps],
                "values_mw": [round(per_time[stamp] / 1000.0, 4) for stamp in stamps],
                "unit": "MW",
                "note": "十机合计，可携带权重在验证输入切片上的实际新推理",
            }
        else:
            hourly: dict[str, list[float]] = {}
            for stamp in stamps:
                hourly.setdefault(stamp[:13], []).append(per_time[stamp])
            hours = sorted(hourly)
            block = {
                "lead": lead,
                "lead_days": lead,
                "lead_unit": "day",
                **_curve_step_metadata(task),
                "aggregation": "hourly_mean",
                "labels": [hour[11:13] + ":00" for hour in hours],
                "values_mw": [round(sum(hourly[hour]) / len(hourly[hour]) / 1000.0, 4)
                              for hour in hours],
                "unit": "MW",
                "note": ("十机合计小时均值，可携带权重在固定验证输入切片上的实际新推理"
                         if task == "medium_term" else
                         "十机合计小时均值，日前可携带权重在固定验证输入切片上的实际新推理"),
            }
        series_by_lead[str(lead)] = block
    reg = _registry_module()
    if reg is not None:
        default_lead = reg.default_lead_for(task, leads)
    elif task == "ultra_short":
        default_lead = 60 if 60 in by_lead else leads[0]
    elif task == "medium_term":
        default_lead = 4 if 4 in by_lead else leads[0]
    else:
        default_lead = 0 if 0 in by_lead else leads[0]
    return {
        "series": series_by_lead[str(default_lead)],
        "leads": leads,
        "series_by_lead": series_by_lead,
        "default_lead": default_lead,
        "live_steps": None,
    }


def _series_from_csv(path: Path, task: str = "ultra_short", lead_minutes: int = 60,
                     *, live_issue: bool = False) -> dict:
    """Return one lead's series (kept for existing callers/tests)."""
    bundle = _series_by_lead_from_csv(path, task=task, live_issue=live_issue)
    if live_issue:
        return bundle["series"]
    wanted = str(int(lead_minutes) if task in ("ultra_short", "medium_term") else 0)
    if wanted not in bundle["series_by_lead"]:
        raise ValueError("提前量超出范围")
    return bundle["series_by_lead"][wanted]

def _known_tasks() -> tuple[str, ...]:
    reg = _registry_module()
    if reg is not None:
        return tuple(reg.task_names())
    catalog = _packaged_catalog()
    models = catalog.get("models") if isinstance(catalog, dict) else None
    if isinstance(models, dict) and models:
        return tuple(models)
    return ("ultra_short", "day_ahead", "medium_term")


def _start_champion_infer(params: dict):
    runtime = _champion_module()
    task = params.get("task")
    allowed = _known_tasks()
    if task not in allowed:
        raise ValueError(f"任务须为 {'、'.join(allowed)}")
    try:
        target = date.fromisoformat(str(params.get("target_day")))
    except ValueError as exc:
        raise ValueError("目标日期须为 YYYY-MM-DD") from exc
    job_id = uuid.uuid4().hex[:12]
    root = Path(os.environ.get("WIND_ATLAS_PROJECT_ROOT", Path.cwd()))
    out_dir = root / "runs" / "champion_jobs" / job_id
    if runtime is not None:
        status = runtime.input_status(task, target)
        if not status.get("inference_ready"):
            raise ValueError("可携带主力推理未就绪：" + "；".join(status["missing"] + status["actions"]))
        with _JOB_LOCK:
            _JOBS[job_id] = {"state": "queued", "task": task, "target_day": target.isoformat(),
                             "out_dir": str(out_dir), "mode": "portable_db_free"}
            _prune_jobs()
        def run():
            with _JOB_LOCK:
                _JOBS[job_id]["state"] = "running"
            try:
                runtime.run_portable_inference(task, target, out_dir)
                comparison = json.loads((out_dir / "comparison.json").read_text(encoding="utf-8"))
                with _JOB_LOCK:
                    _JOBS[job_id].update(state="done", comparison=comparison, result=comparison)
            except Exception as exc:
                with _JOB_LOCK:
                    _JOBS[job_id].update(state="error", error=str(exc))
        threading.Thread(target=run, name=f"champion-{job_id}", daemon=True).start()
        return {"job_id": job_id, "state": "queued", "task": task, "target_day": target.isoformat(),
                "mode": "portable_db_free"}
    catalog = _packaged_catalog()
    portable = (catalog.get("portable") or {}).get(task) or {}
    live = portable.get("live_issue") or {}
    live_mode = bool(task == "ultra_short" and live.get("target_day") == target.isoformat())
    if not portable.get("available") or (portable.get("target_day") != target.isoformat() and not live_mode):
        reason = portable.get("reason") or "当前内部包未包含该任务/目标日的可携带权重与输入切片"
        raise ValueError("可携带主力推理未就绪：" + reason)
    module = _portable_module()
    if module is None:
        raise ValueError("当前内部包缺少 NumPy 可携带推理运行时")
    base = Path(__file__).resolve().parent.parent
    artifact = base / portable["artifact_rel"]
    input_name = live.get("input_file", "input_live_issue.npz") if live_mode else portable.get(
        "input_rel", "input_validation_slice.npz")
    input_slice = artifact / input_name
    if not input_slice.is_file():
        raise ValueError("当前内部包缺少该目标日的输入特征切片")
    with _JOB_LOCK:
        _JOBS[job_id] = {"state": "queued", "task": task, "target_day": target.isoformat(),
                         "out_dir": str(out_dir), "mode": "portable_db_free"}
        _prune_jobs()
    def run_packaged():
        with _JOB_LOCK:
            _JOBS[job_id]["state"] = "running"
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            output_csv = out_dir / "portable_predictions.csv"
            summary = module.predict_artifact(artifact, input_slice, output_csv)
            series_bundle = _series_by_lead_from_csv(output_csv, task=task, live_issue=live_mode)
            series = series_bundle["series"]
            expected = ((live.get("validation_reference") or {}) if live_mode
                        else (portable.get("validation_reference") or {}))
            mode = "portable_db_free_simulated_live_issue" if live_mode else "portable_db_free"
            comparison = {"task": task, "target_day": target.isoformat(), "mode": mode,
                          "samples": summary.get("rows"), "artifact": portable["artifact_rel"],
                          "database_required": False, "training_required": False,
                          "comparison_source": "export_validation_reference",
                          "comparison_reference_label": "导出时验证最大差",
                          "max_abs_diff_kw": expected.get("max_abs_diff_kw"),
                          "leads": series_bundle["leads"],
                          "by_lead": expected.get("by_lead"),
                          "validation_reference": expected}
            if live_mode:
                comparison.update(issue_at=live.get("issue_at"), no_live_site_feed=True,
                                  future_steps=live.get("future_steps"),
                                  live_steps=series_bundle.get("live_steps"))
            result = {"task": task, "target_day": target.isoformat(), "rows": summary.get("rows"),
                      "series": series, "mode": mode, "leads": series_bundle["leads"],
                      "series_by_lead": series_bundle["series_by_lead"],
                      "default_lead": series_bundle["default_lead"],
                      "live_steps": series_bundle.get("live_steps"),
                      "comparison": comparison, "validation_reference": expected}
            if live_mode:
                result.update(issue_at=live.get("issue_at"), no_live_site_feed=True,
                              future_steps=live.get("future_steps"))
            with _JOB_LOCK:
                _JOBS[job_id].update(state="done", comparison=comparison, result=result)
        except Exception as exc:
            with _JOB_LOCK:
                _JOBS[job_id].update(state="error", error=str(exc))
    threading.Thread(target=run_packaged, name=f"champion-{job_id}", daemon=True).start()
    return {"job_id": job_id, "state": "queued", "task": task, "target_day": target.isoformat(),
            "mode": "portable_db_free"}


def _champion_job(params: dict):
    job_id = str(params.get("job_id", ""))
    if len(job_id) != 12 or any(c not in "0123456789abcdef" for c in job_id):
        raise ValueError("任务编号无效")
    with _JOB_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise ValueError("未找到该推理任务")
        return dict(job_id=job_id, **job)


def dispatch(directory: Path, workspace: Path, params: dict):
    """Return only calculated series. Never serve model weights or raw weather inputs."""
    if not isinstance(params, dict):
        raise ValueError("请求格式错误")
    action = params.get("action")
    if action == "champions":
        return champion_status()
    if action == "champion_infer":
        return _start_champion_infer(params)
    if action == "champion_job":
        return _champion_job(params)
    if action == "replay":
        task = params["task"]
        lead = params["lead"]
        if task not in ("day", "medium", "ultra") or type(lead) is not int:
            raise ValueError("任务或提前量错误")
        return _replay_payload(directory, task, lead)
    if action == "launch":
        return launch_desktop(directory)
    with closing(sqlite3.connect(workspace / "wind-atlas.sqlite3")) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS predictions(
            id INTEGER PRIMARY KEY, fingerprint TEXT UNIQUE, target TEXT, created TEXT, body TEXT)""")
        if action == "list":
            return [dict(id=i, target=t, created=c) for i, t, c in db.execute(
                "SELECT id,target,created FROM predictions ORDER BY id DESC")]
        if action == "read":
            row = db.execute("SELECT body FROM predictions WHERE id=?", (params["id"],)).fetchone()
            if not row:
                raise ValueError("未找到该批次")
            return json.loads(row[0])
        if action not in ("demo", "run"):
            raise ValueError("未知操作")
        request = (json.loads((directory / "request.json").read_bytes())
                   if action == "demo" else params["request"])
        bundle = (directory / "model.json").read_bytes()
        refs = (directory / "reference.json").read_bytes()
        out = calculate(request, json.loads(bundle), json.loads(refs))
        out["example"] = action == "demo"
        out["model_id"] = hashlib.sha256(bundle).hexdigest()
        out["input_id"] = hashlib.sha256(_json(request).encode()).hexdigest()
        key = hashlib.sha256(_json(out).encode()).hexdigest()
        db.execute("""INSERT INTO predictions(fingerprint,target,created,body)
                      VALUES(?,?,?,?) ON CONFLICT(fingerprint) DO NOTHING""",
                   (key, out["target_day"], datetime.now(BJ).isoformat(timespec="seconds"), _json(out)))
        return dict(id=db.execute("SELECT id FROM predictions WHERE fingerprint=?", (key,)).fetchone()[0],
                    output=out)

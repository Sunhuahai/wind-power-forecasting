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
from contextlib import closing
from datetime import date, datetime
from pathlib import Path

from .forecast_advice import recommend
from .wind_inference import BJ, predict

_JOBS: dict[str, dict] = {}
_JOB_LOCK = threading.Lock()


def _json(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def calculate(request, model, references):
    """Use the same checked 18Z path as the collector, with no invented plant split."""
    if not isinstance(request, dict) or not isinstance(request.get("hours"), list):
        raise ValueError("请选择采集程序生成的 request.json")
    result = predict(dict(request, algorithm="all", minutes=60), model)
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


def _start_champion_infer(params: dict):
    runtime = _champion_module()
    if runtime is None:
        raise ValueError("当前环境没有主力模型推理运行时（需要项目 Python 环境、训练快照与本地数据库）")
    task = params.get("task")
    if task not in runtime.CHAMPIONS:
        raise ValueError("任务须为 ultra_short、day_ahead 或 medium_term")
    try:
        target = date.fromisoformat(str(params.get("target_day")))
    except ValueError as exc:
        raise ValueError("目标日期须为 YYYY-MM-DD") from exc
    status = runtime.input_status(task, target)
    if not status["ready"]:
        raise ValueError("输入未就绪：" + "；".join(status["missing"] + status["actions"]))
    job_id = uuid.uuid4().hex[:12]
    out_dir = Path(os.environ.get("WIND_ATLAS_PROJECT_ROOT", Path.cwd())) / "runs" / "champion_jobs" / job_id
    with _JOB_LOCK:
        _JOBS[job_id] = {"state": "queued", "task": task, "target_day": target.isoformat(), "out_dir": str(out_dir)}
    def run():
        with _JOB_LOCK:
            _JOBS[job_id]["state"] = "running"
        try:
            runtime.run_live_validation(task, target, out_dir)
            comparison = json.loads((out_dir / "comparison.json").read_text(encoding="utf-8"))
            with _JOB_LOCK:
                _JOBS[job_id].update(state="done", comparison=comparison)
        except Exception as exc:
            with _JOB_LOCK:
                _JOBS[job_id].update(state="error", error=str(exc))
    threading.Thread(target=run, name=f"champion-{job_id}", daemon=True).start()
    return {"job_id": job_id, "state": "queued", "task": task, "target_day": target.isoformat()}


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
        data = json.loads((directory / f"{task}.json").read_bytes())
        if str(lead) not in data:
            raise ValueError("提前量超出范围")
        return data[str(lead)]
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

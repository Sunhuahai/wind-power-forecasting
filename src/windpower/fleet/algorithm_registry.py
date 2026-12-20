"""Declarative algorithm registry loader shared by runtime, portable inference,
sidecar extension, UI catalog export, and packaging.

Adding a comparable forecasting algorithm only requires:
1. Implementing the portable/eval runner (if a new format is needed), and
2. Adding an entry in ``algorithm_registry.json`` (or passing a custom registry file).

Stdlib-only so it runs identically inside the offline WindDesk sidecar.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

REGISTRY_SCHEMA = "winddesk-algorithm-registry-v1"
DEFAULT_REGISTRY_PATH = Path(__file__).with_name("algorithm_registry.json")
ALLOWED_ROLES = ("champion", "baseline", "comparison", "fallback")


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
    portable_runner: str = ""
    curve_key: str = ""


def _normalize_primary_lead(value) -> int | tuple[int, ...]:
    if isinstance(value, list):
        return tuple(int(item) for item in value)
    return int(value)


def validate_registry(doc: dict) -> dict:
    if not isinstance(doc, dict) or doc.get("schema") != REGISTRY_SCHEMA:
        raise ValueError(f"Unsupported algorithm registry schema: {doc.get('schema')!r}")
    tasks = doc.get("tasks")
    models = doc.get("models")
    if not isinstance(tasks, dict) or not tasks:
        raise ValueError("Algorithm registry must declare at least one task")
    if not isinstance(models, list) or not models:
        raise ValueError("Algorithm registry must declare at least one model")
    seen_ids: set[tuple[str, str]] = set()
    champions_by_task: dict[str, int] = {task: 0 for task in tasks}
    for entry in models:
        if not isinstance(entry, dict):
            raise ValueError("Each model entry must be an object")
        model_id = str(entry.get("id") or "").strip()
        task = str(entry.get("task") or "").strip()
        role = str(entry.get("role") or "").strip()
        if not model_id or not task or role not in ALLOWED_ROLES:
            raise ValueError(f"Invalid model entry: {entry!r}")
        if task not in tasks:
            raise ValueError(f"Model {model_id} references unknown task {task!r}")
        key = (task, model_id)
        if key in seen_ids:
            raise ValueError(f"Duplicate model id {model_id!r} in task {task!r}")
        seen_ids.add(key)
        if role == "champion":
            champions_by_task[task] += 1
            for field in ("config", "frozen_run"):
                if not entry.get(field):
                    raise ValueError(f"Champion model {model_id} missing {field!r}")
    for task, count in champions_by_task.items():
        if count != 1:
            raise ValueError(f"Task {task!r} must declare exactly one champion, got {count}")
    return doc


@lru_cache(maxsize=8)
def _load_cached(path_str: str) -> dict:
    doc = json.loads(Path(path_str).read_text(encoding="utf-8"))
    return validate_registry(doc)


def load_registry(path: Path | str | None = None) -> dict:
    target = Path(path).resolve() if path is not None else DEFAULT_REGISTRY_PATH.resolve()
    return _load_cached(str(target))


def task_names(doc: dict | None = None) -> dict[str, str]:
    reg = doc if doc is not None else load_registry()
    return {task: str(info["task_name"]) for task, info in reg["tasks"].items()}


def task_info(task: str, doc: dict | None = None) -> dict:
    reg = doc if doc is not None else load_registry()
    if task not in reg["tasks"]:
        raise ValueError(f"Unknown task: {task!r}")
    return dict(reg["tasks"][task])


def champion_specs(doc: dict | None = None) -> dict[str, ModelSpec]:
    reg = doc if doc is not None else load_registry()
    result: dict[str, ModelSpec] = {}
    for entry in reg["models"]:
        if entry["role"] != "champion":
            continue
        task = entry["task"]
        task_cfg = reg["tasks"][task]
        result[task] = ModelSpec(
            id=entry["id"],
            task=task,
            display_name=entry["display_name"],
            config=entry["config"],
            frozen_run=entry["frozen_run"],
            role="champion",
            threshold=float(entry.get("threshold", task_cfg["threshold"])),
            primary_lead=_normalize_primary_lead(entry.get("primary_lead", task_cfg["primary_lead"])),
            required_snapshots=tuple(entry.get("required_snapshots") or ()),
            portable_runner=str(entry.get("portable_runner") or task_cfg.get("portable_runner") or ""),
            curve_key=str(entry.get("curve_key") or ""),
        )
    return result


def baseline_entries(doc: dict | None = None) -> dict[str, list[tuple[str, str, str]]]:
    reg = doc if doc is not None else load_registry()
    result: dict[str, list[tuple[str, str, str]]] = {task: [] for task in reg["tasks"]}
    for entry in reg["models"]:
        if entry["role"] in ("baseline", "comparison"):
            result[entry["task"]].append((entry["id"], entry["display_name"], entry["role"]))
    return result


def fallback_entry(doc: dict | None = None) -> dict:
    reg = doc if doc is not None else load_registry()
    return dict(reg.get("fallback") or {
        "id": "desktop-lightweight",
        "display_name": "轻量后备模型",
        "role": "fallback",
        "module_rel": "src/windpower/fleet/desktop_models.py",
        "note": "轻量后备未做完整日历史校准，不输出概率",
    })


def curve_names(doc: dict | None = None) -> dict[str, str]:
    reg = doc if doc is not None else load_registry()
    return {str(k): str(v) for k, v in (reg.get("curve_names") or {}).items()}


def snapshot_definitions(doc: dict | None = None) -> dict[str, list[tuple[str, str]]]:
    reg = doc if doc is not None else load_registry()
    return {
        str(snap): [(str(pair[0]), str(pair[1])) for pair in pairs]
        for snap, pairs in (reg.get("snapshots") or {}).items()
    }


def task_step_metadata(task: str, doc: dict | None = None) -> dict:
    reg = doc if doc is not None else load_registry()
    cfg = reg["tasks"].get(task)
    minutes = int(cfg["step_minutes"]) if cfg and cfg.get("step_minutes") else (10 if task == "ultra_short" else 60)
    return {"step_minutes": minutes, "step_hours": minutes / 60.0}


def default_lead_for(task: str, leads: list[int], doc: dict | None = None) -> int:
    if not leads:
        raise ValueError("leads must not be empty")
    reg = doc if doc is not None else load_registry()
    cfg = reg["tasks"].get(task)
    preferred = int(cfg["default_lead"]) if cfg and "default_lead" in cfg else (
        60 if task == "ultra_short" else 4 if task == "medium_term" else 0
    )
    return preferred if preferred in leads else leads[0]

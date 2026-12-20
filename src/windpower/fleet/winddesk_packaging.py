"""Reusable WindDesk unified Windows x64 packaging & external-input validation.

Keeps repo scripts thin and free of cross-script imports. Private model weights,
original WindDesk 1.5 binaries/web assets, and .NET/Rust toolsets stay outside
git and are resolved exclusively from explicit CLI flags or environment vars.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import winddesk_security as sec

ROOT = Path(__file__).resolve().parents[3]
STAMP = (2026, 12, 19, 0, 0, 0)
DEFAULT_OUTPUT_NAME = "WindDesk-Tauri-Unified-win-x64-Maintainable"
CANDIDATE_MODEL_NAMES = (
    "day-R3.wdmodel", "ET-Local-R2.wdmodel", "ultra-R3.wdmodel", "XGB-Residual-R2.wdmodel",
)
ATLAS_DATA_FILES = (
    "day.json", "medium.json", "ultra.json", "model.json", "reference.json", "request.json",
)
PORTABLE_ARTIFACT_FILES = (
    "metadata.json", "stats.npz", "weights.npz", "manifest.json",
    "input_validation_slice.npz", "input_live_issue.npz", "input_live_issue.json",
)
REQUIRED_ORIGINAL_FILES = (
    "server.py", "demo12.seed", "report.xlsx", "calibration.json", "bias.csv",
    "models/ultra.wdmodel", "models/day.wdmodel",
)
CANDIDATE_NOTE = """附带原版外置“候选模型/”四个原文件：day-R3.wdmodel、ET-Local-R2.wdmodel、ultra-R3.wdmodel、XGB-Residual-R2.wdmodel。不会自动登记、不改变原模型默认值；需要时在“模型管理”页的“独立预测引擎”登记可信模型包选择对应 .wdmodel，再按原流程导出或设为默认。内置 6 个模型保留原版本与默认值（超短期 XGB-B、日前 ET-1），6+4 共 10 个均通过结构兼容校验。
旧库隔离与手动迁移：旧版 WindDesk 使用 %LOCALAPPDATA%\\WindDesk\\workspace.sqlite3（历史示例 %LOCALAPPDATA%\\WindDesk-History-1.5\\workspace.sqlite3），本增强版使用 %LOCALAPPDATA%\\WindDesk-Atlas\\workspace.sqlite3（历史示例 %LOCALAPPDATA%\\WindDesk-Atlas-History\\workspace.sqlite3）；程序不会自动读写、覆盖或迁移旧库。若需手动迁移：先完全退出新旧两版程序和 sidecar，并备份旧库；再把旧库 workspace.sqlite3 复制到对应的 WindDesk-Atlas 或 WindDesk-Atlas-History 目录；启动本增强版确认模型/批次正常，切勿同时运行新旧两版写入同一工作区。可随时删除新目录恢复初始空库/示例库，旧库保持不动。
"""

# Overlay mappings relative to repository root (single source of truth).
SHARED_JS_OVERLAYS = (
    ("deploy/winddesk/ui-shared/winddesk-shared.js", "web/winddesk-shared.js"),
)
ORIGINAL_WEB_OVERLAYS = (
    ("deploy/winddesk/ui-original/app.js", "web/app.js"),
    ("deploy/winddesk/ui-original/engine.js", "web/engine.js"),
    ("deploy/winddesk/ui-original/ui.js", "web/ui.js"),
    ("deploy/winddesk/ui-original/records.js", "web/records.js"),
    ("deploy/winddesk/ui-original/live.js", "web/live.js"),
    ("deploy/winddesk/ui-original/import.js", "web/import.js"),
    ("deploy/winddesk/ui-original/demo.js", "web/demo.js"),
    ("deploy/winddesk/ui-original/safety.js", "web/safety.js"),
    ("deploy/winddesk/ui-original/champion-inline-curve.js", "web/champion-inline-curve.js"),
    ("deploy/winddesk/ui-original/champion-inline.js", "web/champion-inline.js"),
    ("deploy/winddesk/ui-original/champion-inline.css", "web/champion-inline.css"),
    ("deploy/winddesk/ui-original/manual.html", "web/manual.html"),
    ("deploy/winddesk/ui-original/examples.html", "web/examples.html"),
    ("deploy/winddesk/server.py", "server.py"),
)
ATLAS_UI_OVERLAYS = (
    ("deploy/winddesk/ui-atlas/atlas.html", "web/atlas.html"),
    ("deploy/winddesk/ui-atlas/atlas-app.js", "web/atlas-app.js"),
    ("deploy/winddesk/ui-atlas/winddesk-client.js", "web/winddesk-client.js"),
    ("deploy/winddesk/ui-atlas/unified.css", "web/unified.css"),
    ("deploy/winddesk/ui-atlas/atlas-cockpit.html", "web/atlas-cockpit.html"),
    ("deploy/winddesk/ui-atlas/atlas-cockpit-charts.js", "web/atlas-cockpit-charts.js"),
    ("deploy/winddesk/ui-atlas/atlas-cockpit-panels.js", "web/atlas-cockpit-panels.js"),
    ("deploy/winddesk/ui-atlas/atlas-cockpit-bridge.js", "web/atlas-cockpit-bridge.js"),
    ("deploy/winddesk/ui-atlas/atlas-cockpit-app.js", "web/atlas-cockpit-app.js"),
    ("deploy/winddesk/ui-atlas/atlas-full.css", "web/atlas-full.css"),
    ("deploy/winddesk/ui-atlas/atlas-instruments.js", "web/atlas-instruments.js"),
    ("deploy/winddesk/ui-atlas/screen.css", "web/atlas-screen.css"),
)
ATLAS_PYTHON_OVERLAYS = (
    ("src/windpower/fleet/algorithm_registry.py", "atlas/algorithm_registry.py"),
    ("src/windpower/fleet/algorithm_registry.json", "atlas/algorithm_registry.json"),
    ("src/windpower/fleet/winddesk_extension.py", "atlas/winddesk_extension.py"),
    ("src/windpower/fleet/champion_portable.py", "atlas/champion_portable.py"),
    ("src/windpower/fleet/confidence.py", "atlas/confidence.py"),
    ("src/windpower/fleet/forecast_advice.py", "atlas/forecast_advice.py"),
    ("src/windpower/fleet/wind_inference.py", "atlas/wind_inference.py"),
)


@dataclass(frozen=True)
class ExternalInputCheck:
    name: str
    path: str | None
    ok: bool
    required: bool
    hint: str


def _repo_root(repo_root: Path | None = None) -> Path:
    return Path(repo_root).resolve() if repo_root is not None else ROOT


def resolve_webview2_dll(explicit: Path | None = None, *, cross_dir: Path | None = None) -> Path | None:
    """Locate WebView2Loader.dll without hardcoding a single machine's registry hash."""
    candidates: list[Path] = []
    if explicit is not None:
        return Path(explicit)
    if env_val := os.environ.get("WINDDESK_WEBVIEW2_DLL"):
        return Path(env_val)
    search_roots: list[Path] = []
    if cargo_home := os.environ.get("CARGO_HOME"):
        search_roots.append(Path(cargo_home) / "registry" / "src")
    if cross_dir is not None:
        search_roots.append(Path(cross_dir) / "cargo" / "registry" / "src")
    if env_cross := os.environ.get("WINDDESK_CROSS_DIR"):
        search_roots.append(Path(env_cross) / "cargo" / "registry" / "src")
    search_roots.append(ROOT / "runs/winddesk15/cross/cargo/registry/src")
    for root in search_roots:
        if not root.is_dir():
            continue
        for match in sorted(root.glob("*/webview2-com-sys-*/x64/WebView2Loader.dll"), reverse=True):
            candidates.append(match)
    return candidates[0] if candidates else None


def resolve_tauri_exe(explicit: Path | None = None, *, cross_dir: Path | None = None) -> Path | None:
    if explicit is not None:
        return Path(explicit)
    if env_val := os.environ.get("WINDDESK_TAURI_EXE"):
        return Path(env_val)
    base = Path(cross_dir) if cross_dir is not None else (
        Path(os.environ["WINDDESK_CROSS_DIR"]) if os.environ.get("WINDDESK_CROSS_DIR")
        else ROOT / "runs/winddesk15/cross"
    )
    return base / "target-tauri/x86_64-pc-windows-gnu/release/winddesk-champion.exe"


def inspect_external_inputs(
    *,
    original_dir: Path | None = None,
    candidate_dir: Path | None = None,
    atlas_assets_dir: Path | None = None,
    candidate_models_dir: Path | None = None,
    base_payload: Path | None = None,
    tools_dir: Path | None = None,
    tauri_exe: Path | None = None,
    webview2_dll: Path | None = None,
    require_tauri: bool = True,
) -> list[ExternalInputCheck]:
    """Validate all non-git external inputs and return actionable diagnostics."""
    checks: list[ExternalInputCheck] = []

    source_root = Path(original_dir) if original_dir else (Path(candidate_dir) if candidate_dir else None)
    if source_root and source_root.is_dir():
        missing_orig = [rel for rel in REQUIRED_ORIGINAL_FILES if not (source_root / rel).is_file()]
        checks.append(ExternalInputCheck(
            "original_or_candidate_dir", str(source_root), not missing_orig, True,
            "缺少: " + ", ".join(missing_orig) if missing_orig else "OK",
        ))
    else:
        checks.append(ExternalInputCheck(
            "original_or_candidate_dir", str(source_root) if source_root else None, False, True,
            "提供 --original-dir（原版 WindDesk 1.5 解压目录）或兼容 --candidate 目录",
        ))

    atlas_src = Path(atlas_assets_dir) if atlas_assets_dir else (
        (Path(candidate_dir) / "atlas") if candidate_dir else None
    )
    if atlas_src and atlas_src.is_dir():
        missing_atlas = [name for name in ATLAS_DATA_FILES if not (atlas_src / name).is_file()]
        checks.append(ExternalInputCheck(
            "atlas_assets_dir", str(atlas_src), not missing_atlas, True,
            "缺少: " + ", ".join(missing_atlas) if missing_atlas else "OK",
        ))
    else:
        checks.append(ExternalInputCheck(
            "atlas_assets_dir", str(atlas_src) if atlas_src else None, False, True,
            "提供 --atlas-assets-dir，包含 day/medium/ultra/model/reference/request.json",
        ))

    if candidate_models_dir and Path(candidate_models_dir).is_dir():
        names = sorted(p.name for p in Path(candidate_models_dir).iterdir() if p.is_file())
        ok = names == sorted(CANDIDATE_MODEL_NAMES)
        checks.append(ExternalInputCheck(
            "candidate_models_dir", str(candidate_models_dir), ok, True,
            "OK" if ok else f"须且仅包含 {list(CANDIDATE_MODEL_NAMES)}，实际 {names}",
        ))
    else:
        checks.append(ExternalInputCheck(
            "candidate_models_dir", str(candidate_models_dir) if candidate_models_dir else None, False, True,
            "提供 --candidate-models-dir（原版 ZIP 中 候选模型/ 四个 .wdmodel）",
        ))

    bp_ok = bool(base_payload and Path(base_payload).is_file())
    checks.append(ExternalInputCheck(
        "base_payload", str(base_payload) if base_payload else None, bp_ok, True,
        "OK" if bp_ok else "提供 --base-payload（含 python314.dll 与 Lib/ 的原版 payload.zip）",
    ))

    compiler = (Path(tools_dir) / "microsoft.net.compilers.toolset/tasks/netcore/bincore/csc.dll") if tools_dir else None
    refs = (Path(tools_dir) / "microsoft.netframework.referenceassemblies.net48/build/.NETFramework/v4.8") if tools_dir else None
    dotnet_ok = bool(compiler and compiler.is_file() and refs and refs.is_dir() and shutil.which("dotnet"))
    checks.append(ExternalInputCheck(
        "dotnet_toolset", str(tools_dir) if tools_dir else None, dotnet_ok, True,
        "OK" if dotnet_ok else "需要 dotnet CLI 以及 --tools 目录下的 Roslyn csc.dll 与 net48 reference assemblies",
    ))

    zstd_ok = bool(shutil.which("zstd"))
    checks.append(ExternalInputCheck(
        "zstd_cli", shutil.which("zstd"), zstd_ok, True,
        "OK" if zstd_ok else "需要安装 zstd CLI 用于压缩/扫描 demo12.seed.zst",
    ))

    t_exe = resolve_tauri_exe(tauri_exe)
    t_ok = bool(t_exe and t_exe.is_file())
    checks.append(ExternalInputCheck(
        "tauri_exe", str(t_exe) if t_exe else None, t_ok, require_tauri,
        "OK" if t_ok else "运行 scripts/build_winddesk_tauri_windows.sh 或提供 --tauri-exe",
    ))

    wv = resolve_webview2_dll(webview2_dll)
    wv_ok = bool(wv and wv.is_file())
    checks.append(ExternalInputCheck(
        "webview2_dll", str(wv) if wv else None, wv_ok, require_tauri,
        "OK" if wv_ok else "提供 --webview2-dll 或设置 WINDDESK_WEBVIEW2_DLL / CARGO_HOME",
    ))
    return checks


def prepare_web_assets(candidate: Path) -> dict:
    """Split base64 float32 matrices out of web/ultra-data.js into lazy .f32 files (lossless)."""
    import base64

    prefix = "const samples="
    safe_key = re.compile(r"^[A-Za-z0-9_-]+$")
    candidate = Path(candidate)
    web = candidate / "web"
    data = web / "ultra-data.js"
    if not data.is_file():
        return {"prepared": False, "reason": "缺少 web/ultra-data.js"}
    text = data.read_text(encoding="utf-8")
    if not text.startswith(prefix):
        raise ValueError("web/ultra-data.js 格式无法识别")
    payload = text[len(prefix):].rstrip()
    if not payload.endswith(";"):
        raise ValueError("web/ultra-data.js 缺少结束分号")
    samples = json.loads(payload[:-1])
    if not isinstance(samples, dict) or not samples:
        raise ValueError("web/ultra-data.js 模型数据为空")
    binary_dir = web / "data" / "ultra-x"
    binary_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    converted = []
    for key, block in samples.items():
        if not safe_key.fullmatch(str(key)):
            raise ValueError(f"无法识别的机号目录名: {key!r}")
        encoded = block.pop("x", None) if isinstance(block, dict) else None
        if not isinstance(encoded, str) or not encoded:
            continue
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) % 4:
            raise ValueError(f"{key} 特征二进制长度不是 float32 的整数倍")
        target = binary_dir / f"{key}.f32"
        temp = target.with_suffix(".f32.part")
        temp.write_bytes(raw)
        temp.replace(target)
        total += len(raw)
        converted.append(key)
    if not converted:
        return {"prepared": False, "reason": "已是懒加载格式"}
    core = prefix + json.dumps(samples, ensure_ascii=False, separators=(",", ":")) + ";"
    temp = data.with_suffix(".js.part")
    temp.write_text(core, encoding="utf-8")
    temp.replace(data)
    return {
        "prepared": True,
        "files": len(converted),
        "binary_bytes": total,
        "core_bytes": len(core.encode("utf-8")),
        "keys": converted,
    }


_prepare_web_assets = prepare_web_assets


def zip_entry(archive: ZipFile, name: str, data: bytes, mode: int = 0o644) -> None:
    info = ZipInfo(name, date_time=STAMP)
    info.create_system = 3
    info.external_attr = (0o100000 | mode) << 16
    info.compress_type = ZIP_DEFLATED
    archive.writestr(info, data, compresslevel=9)


def write_zip(path: Path, prefix: str, files: dict[str, bytes], modes: dict[str, int] | None = None) -> dict:
    modes = modes or {}
    content = dict(files)
    content["SHA256SUMS"] = "".join(
        f"{sec.sha256(data)}  {name}\n" for name, data in sorted(content.items())
    ).encode()
    for name, data in content.items():
        if name.lower().endswith((".exe", ".dll", ".png", ".ico", ".woff", ".woff2")):
            sec.assert_no_station_leak(name, data)
        else:
            sec.safe_bytes(name, data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        for name, data in sorted(content.items()):
            zip_entry(archive, f"{prefix}/{name}", data, modes.get(name, 0o644))
    with ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Corrupt archive: {path}")
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sec.sha256(path.read_bytes())}


def load_candidate_models(directory: Path | None) -> dict[str, bytes]:
    """Load and verify only the four original external candidate .wdmodel files."""
    if directory is None:
        raise ValueError("必须通过 --candidate-models-dir 提供原版外置候选模型目录")
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(
            f"缺少原版外置候选模型目录：{directory}；请从原版 ZIP 的 WindDesk-1.5/候选模型/ "
            "仅提取四个 .wdmodel 到该本地忽略目录（不入 git）"
        )
    entries = sorted(directory.iterdir())
    names = sorted(item.name for item in entries if item.is_file())
    if names != sorted(CANDIDATE_MODEL_NAMES) or len(entries) != len(CANDIDATE_MODEL_NAMES):
        raise ValueError(f"候选模型目录须且仅包含四个原始 wdmodel {list(CANDIDATE_MODEL_NAMES)}，实际：{names}")
    loaded: dict[str, bytes] = {}
    for name in CANDIDATE_MODEL_NAMES:
        data = (directory / name).read_bytes()
        try:
            pack = json.loads(data)
        except Exception as exc:
            raise ValueError(f"候选模型 {name} 不是有效 JSON") from exc
        if (not isinstance(pack, dict) or set(pack) != {"manifest", "models", "sha256"}
                or not isinstance(pack["manifest"], dict)
                or pack["manifest"].get("format") != "winddesk-model-1"):
            raise ValueError(f"候选模型 {name} 结构不符合 winddesk-model-1")
        body = {"manifest": pack["manifest"], "models": pack["models"]}
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=False, allow_nan=False).encode()
        if hashlib.sha256(canonical).hexdigest() != pack["sha256"]:
            raise ValueError(f"候选模型 {name} sha256 校验失败")
        sec.safe_bytes(name, data)
        loaded[f"候选模型/{name}"] = data
    return loaded


def compact_builtin_models(destination: Path) -> None:
    """Replace derived R4/R5 model files by lossless deltas sharing base weights."""
    models = destination / "models"
    for task in ("ultra", "day"):
        base_path = models / f"{task}.wdmodel"
        if not base_path.is_file():
            raise ValueError(f"缺少内置基础模型 {base_path}")
        base = json.loads(base_path.read_bytes())
        base_models = base.get("models")
        if not isinstance(base_models, dict):
            raise ValueError(f"基础模型结构异常 {base_path}")
        for suffix in ("14", "15"):
            path = models / f"{task}{suffix}.wdmodel"
            if not path.is_file():
                raise ValueError(f"缺少内置派生模型 {path}")
            existing = json.loads(path.read_bytes())
            if isinstance(existing, dict) and existing.get("format") == "winddesk-model-delta-1":
                continue
            derived = existing
            derived_models = derived.get("models")
            if not isinstance(derived_models, dict) or set(derived_models) != set(base_models) | {"fusion"}:
                raise ValueError(f"派生模型包含非融合差异 {path}")
            if any(derived_models[k] != base_models[k] for k in base_models):
                raise ValueError(f"派生模型权重与基础模型不一致 {path}")
            body = {"manifest": derived["manifest"], "models": {**base_models, "fusion": derived_models["fusion"]}}
            canonical = json.dumps(body, sort_keys=True, separators=(",", ":"),
                                   ensure_ascii=False, allow_nan=False).encode()
            if hashlib.sha256(canonical).hexdigest() != derived["sha256"]:
                raise ValueError(f"派生模型摘要不匹配 {path}")
            delta = {
                "format": "winddesk-model-delta-1",
                "base": f"{task}.wdmodel",
                "manifest": derived["manifest"],
                "models": {"fusion": derived_models["fusion"]},
                "sha256": derived["sha256"],
            }
            path.write_bytes(json.dumps(delta, ensure_ascii=False, separators=(",", ":")).encode())


def _copy_overlay(repo_root: Path, destination: Path, mappings: tuple[tuple[str, str], ...]) -> None:
    for src_rel, dst_rel in mappings:
        src = repo_root / src_rel
        if not src.is_file():
            raise FileNotFoundError(f"缺少仓库覆盖文件: {src}")
        dst = destination / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


def _write_champion_catalog(destination: Path, *, portable_dir: Path | None = None) -> None:
    """Generate a safe frozen champion_catalog.json and stage portable artifacts."""
    from . import champion_runtime

    original_portable_root = champion_runtime.PORTABLE_ROOT
    if portable_dir is not None:
        champion_runtime.PORTABLE_ROOT = Path(portable_dir).resolve()
    try:
        payload = champion_runtime.status_payload()
    finally:
        champion_runtime.PORTABLE_ROOT = original_portable_root

    safe_portable: dict[str, dict] = {}
    for task, status in payload.get("portable", {}).items():
        entry = {
            "available": bool(status.get("available")),
            "reason": status.get("reason"),
            "target_day": status.get("target_day"),
            "format": status.get("format"),
        }
        if status.get("available"):
            source = Path(status["artifact"]).resolve()
            rel = f"portable/{task}"
            target_dir = destination / rel
            target_dir.mkdir(parents=True, exist_ok=True)
            for name in PORTABLE_ARTIFACT_FILES:
                if (source / name).is_file():
                    shutil.copyfile(source / name, target_dir / name)
            entry.update(
                artifact_rel=rel,
                input_rel="input_validation_slice.npz",
                input_sha256=status.get("input_sha256"),
            )
            if status.get("live_issue"):
                entry["live_issue"] = status["live_issue"]
            comparison_file = source / "validation_reference.json"
            if comparison_file.is_file():
                entry["validation_reference"] = json.loads(comparison_file.read_text(encoding="utf-8"))
        safe_portable[task] = entry
    safe_inputs = {
        task_name: {k: v for k, v in entry.items() if k != "portable"}
        for task_name, entry in payload["inputs"].items()
    }
    compact = {
        "models": payload["models"],
        "curve_names": payload.get("curve_names") or {},
        "inputs": safe_inputs,
        "recommendations": payload["recommendations"],
        "portable": safe_portable,
        "scope": payload["scope"],
        "test_unlocked": False,
    }
    data = json.dumps(compact, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    sec.safe_bytes("atlas/champion_catalog.json", data)
    (destination / "atlas" / "champion_catalog.json").write_bytes(data)


def refresh_candidate(
    source_candidate: Path,
    destination: Path,
    *,
    repo_root: Path | None = None,
    atlas_assets_dir: Path | None = None,
    portable_dir: Path | None = None,
) -> Path:
    """Assemble a clean unified WindDesk staging tree from explicit sources."""
    root = _repo_root(repo_root)
    source_candidate = Path(source_candidate).resolve()
    destination = Path(destination).resolve()
    if destination == source_candidate:
        raise ValueError("Use a separate destination for the refreshed candidate tree")
    shutil.rmtree(destination, ignore_errors=True)
    shutil.copytree(
        source_candidate, destination,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.log", "*.sqlite3*", "候选模型"),
    )
    for name in ("payload.zip", "manifest", "demo12.seed"):
        (destination / "build" / name).unlink(missing_ok=True)
    (destination / "build").mkdir(exist_ok=True)

    atlas = destination / "atlas"
    atlas.mkdir(exist_ok=True)
    (atlas / "__init__.py").touch(exist_ok=True)
    if atlas_assets_dir is not None:
        assets_src = Path(atlas_assets_dir).resolve()
        for name in ATLAS_DATA_FILES:
            src_file = assets_src / name
            if not src_file.is_file():
                raise FileNotFoundError(f"缺少外置 Atlas 数据文件: {src_file}")
            shutil.copyfile(src_file, atlas / name)
    for name in ATLAS_DATA_FILES:
        if not (atlas / name).is_file():
            raise FileNotFoundError(f"暂存目录缺少 atlas/{name}；请通过 --atlas-assets-dir 显式提供")

    _copy_overlay(root, destination, ATLAS_PYTHON_OVERLAYS)
    for source_path in sorted((root / "deploy/winddesk/backend").glob("*.py")):
        shutil.copyfile(source_path, destination / source_path.name)
    _copy_overlay(root, destination, SHARED_JS_OVERLAYS)
    _copy_overlay(root, destination, ORIGINAL_WEB_OVERLAYS)

    compact_builtin_models(destination)
    for generated_script in ("ultra-model.js", "day-model.js"):
        (destination / "web" / generated_script).unlink(missing_ok=True)
    _prepare_web_assets(destination)
    sec.patch_original_web_deidentify(destination)

    _copy_overlay(root, destination, ATLAS_UI_OVERLAYS)
    for obsolete in ("atlas.js", "atlas.css"):
        (destination / "web" / obsolete).unlink(missing_ok=True)
    (destination / "web" / "index.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>WindDesk</title>'
        '<script>location.replace("/atlas.html"+location.search+location.hash)</script>'
        '<noscript><meta http-equiv="refresh" content="0; url=/atlas.html"></noscript></html>\n',
        encoding="utf-8",
    )

    seed = destination / "demo12.seed"
    if seed.is_file():
        zstd = shutil.which("zstd")
        if not zstd:
            raise ValueError("zstd CLI is required to build the compact unified package")
        zst = destination / "demo12.seed.zst"
        subprocess.run([zstd, "-19", "--no-progress", "-q", "-f", str(seed), "-o", str(zst)], check=True)
        seed.unlink()

    _write_champion_catalog(destination, portable_dir=portable_dir)
    return destination


def _payload(exe: bytes) -> ZipFile:
    end = exe.rfind(b"PK\x05\x06")
    if end < 0:
        raise ValueError("Expected an embedded payload ZIP")
    stop = end + 22 + struct.unpack_from("<H", exe, end + 20)[0]
    return ZipFile(io.BytesIO(exe[:stop]))


def build_exe(candidate: Path, tools: Path, build_dir: Path, base_payload: Path, *, repo_root: Path | None = None) -> Path:
    root = _repo_root(repo_root)
    candidate, tools, build_dir, base_payload = (
        Path(candidate).resolve(), Path(tools).resolve(),
        Path(build_dir).resolve(), Path(base_payload).resolve(),
    )
    build_dir.mkdir(parents=True, exist_ok=True)
    if not base_payload.is_file():
        raise ValueError(f"缺少原版运行时基础 payload: {base_payload}")
    overrides: dict[str, bytes] = {}
    for path in sorted(candidate.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(candidate).as_posix()
        if any(part in {"__pycache__", "build", "tests"} for part in Path(rel).parts) or path.suffix in {".pyc", ".pyo", ".log"}:
            continue
        if rel.endswith("workspace.sqlite3") or ".sqlite3" in path.name:
            continue
        overrides[rel] = path.read_bytes()

    entries: dict[str, bytes] = {}
    order: list[str] = []
    skip_base = {"web/atlas.js", "web/atlas.css", "web/ultra-model.js", "web/day-model.js"}
    if "demo12.seed.zst" in overrides:
        skip_base.update({"demo12.seed", "build/demo12.seed"})
    with ZipFile(base_payload) as base:
        for name in base.namelist():
            if name.endswith("/") or name in skip_base or name.endswith(".pyi") or name.startswith("tests/"):
                continue
            order.append(name)
            entries[name] = overrides.get(name, base.read(name))
    for name in sorted(overrides):
        if name not in entries:
            order.append(name)
            entries[name] = overrides[name]

    for grid_asset in ("atlas/model.json", "atlas/request.json"):
        if grid_asset in entries:
            entries[grid_asset] = sec.deidentify_grid_json_bytes(entries[grid_asset])

    payload_path = build_dir / "payload.zip"
    manifest_path = build_dir / "manifest"
    included = list(order)
    with ZipFile(payload_path, "w", ZIP_DEFLATED, compresslevel=9) as archive, manifest_path.open("w") as manifest:
        for rel in order:
            data = entries[rel]
            sec.assert_no_station_leak(rel, data)
            if rel in {"atlas/model.json", "atlas/request.json", "atlas/champion_catalog.json", "atlas/reference.json"} or (
                not rel.startswith("Lib/") and rel.endswith((".py", ".js", ".mjs", ".cjs", ".css", ".html", ".json", ".txt", ".md", ".cmd", ".svg", ".xml"))
            ):
                sec.assert_no_coord_pair_leak(rel, data)
            if rel.endswith((".py", ".js", ".css", ".html", ".json", ".txt", ".md", ".cmd", ".svg", ".mjs", ".cjs")):
                if rel in overrides or not rel.startswith("Lib/"):
                    sec.safe_bytes(rel, data)
            archive.writestr(rel, data)
            manifest.write(f"{sec.sha256(data)}\n")

    refs = tools / "microsoft.netframework.referenceassemblies.net48/build/.NETFramework/v4.8"
    compiler = tools / "microsoft.net.compilers.toolset/tasks/netcore/bincore/csc.dll"
    launcher = root / "deploy/winddesk/Launcher.cs"
    if not launcher.is_file() or not compiler.is_file():
        raise ValueError("Missing Launcher.cs or local .NET compiler toolset")
    exe = build_dir / "WindDesk-Champion.exe"
    subprocess.run(
        ["dotnet", str(compiler), "/nologo", "/platform:x64", "/optimize+", "/nostdlib+", "/deterministic+",
         *["/r:" + str(refs / (lib + ".dll")) for lib in ("mscorlib", "System", "System.Core", "System.IO.Compression")],
         "/resource:" + str(payload_path) + ",payload", "/resource:" + str(manifest_path) + ",manifest",
         "/out:" + str(exe), str(launcher)],
        cwd=build_dir, env={**os.environ, "DOTNET_ROLL_FORWARD": "Major"}, check=True,
    )
    data = exe.read_bytes()
    embedded = _payload(data)
    if embedded.testzip() is not None or set(embedded.namelist()) != set(included):
        raise ValueError("Embedded payload verification failed")
    manifest_lines = manifest_path.read_text().splitlines()
    if len(manifest_lines) != len(included) or "python314.dll" not in entries or "Lib/os.py" not in entries:
        raise ValueError("Embedded payload manifest or Python runtime is incomplete")
    return exe


def source_files(commit: str, *, repo_root: Path | None = None) -> dict[str, bytes]:
    root = _repo_root(repo_root)
    names = [
        "src/windpower/fleet/algorithm_registry.py",
        "src/windpower/fleet/algorithm_registry.json",
        "src/windpower/fleet/champion_runtime.py",
        "src/windpower/fleet/champion_portable.py",
        "src/windpower/fleet/winddesk_extension.py",
        "src/windpower/fleet/winddesk_security.py",
        "src/windpower/fleet/winddesk_packaging.py",
        "src/windpower/fleet/joint_rolling_network.py",
        "src/windpower/fleet/desktop/src/main.rs",
        "src/windpower/fleet/desktop/index.html",
        "scripts/verify_champions.py",
        "scripts/champion_infer.py",
        "scripts/export_champion_artifacts.py",
        "scripts/build_winddesk_sidecar.py",
        "scripts/build_v7_live_input.py",
        "src/windpower/fleet/transformer_network.py",
        "scripts/build_winddesk_tauri_windows.sh",
        "scripts/build_winddesk_unified.py",
        "scripts/package_winddesk_champion.py",
        "scripts/build_winddesk_extension.py",
        "scripts/package_winddesk_desktop.py",
        "scripts/benchmark_winddesk.py",
        "scripts/prepare_winddesk_web_assets.py",
        "deploy/winddesk/ui-shared/winddesk-shared.js",
        "deploy/winddesk/ui-original/champion-inline-curve.js",
        "deploy/winddesk/ui-original/champion-inline.js",
        "deploy/winddesk/ui-original/champion-inline.css",
        "deploy/winddesk/ui-original/index.html",
        "deploy/winddesk/ui-original/app.js",
        "deploy/winddesk/ui-original/engine.js",
        "deploy/winddesk/ui-original/ui.js",
        "deploy/winddesk/ui-original/records.js",
        "deploy/winddesk/ui-original/live.js",
        "deploy/winddesk/ui-original/import.js",
        "deploy/winddesk/ui-original/demo.js",
        "deploy/winddesk/ui-original/safety.js",
        "deploy/winddesk/ui-original/manual.html",
        "deploy/winddesk/ui-original/examples.html",
        "deploy/winddesk/Launcher.cs",
        "deploy/winddesk/server.py",
        "deploy/winddesk/ui-atlas/atlas.html",
        "deploy/winddesk/ui-atlas/atlas-app.js",
        "deploy/winddesk/ui-atlas/winddesk-client.js",
        "deploy/winddesk/ui-atlas/unified.css",
        "deploy/winddesk/ui-atlas/atlas-cockpit.html",
        "deploy/winddesk/ui-atlas/atlas-cockpit-charts.js",
        "deploy/winddesk/ui-atlas/atlas-cockpit-panels.js",
        "deploy/winddesk/ui-atlas/atlas-cockpit-bridge.js",
        "deploy/winddesk/ui-atlas/atlas-cockpit-app.js",
        "deploy/winddesk/ui-atlas/atlas-full.css",
        "deploy/winddesk/ui-atlas/atlas-instruments.js",
        "deploy/winddesk/ui-atlas/screen.css",
        "scripts/verify_winddesk_webstyle.py",
        "tests/test_winddesk_original_audit.py",
        "tests/test_champion_runtime.py",
        "tests/test_winddesk_ui_variants.py",
        "tests/test_winddesk_models.py",
        "tests/test_winddesk_extension.py",
        "tests/test_champion_portable.py",
    ]
    files: dict[str, bytes] = {}
    for name in names:
        path = root / name
        if path.is_file():
            files[name] = path.read_bytes()
    for path in sorted((root / "deploy/winddesk/tauri").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            files[path.relative_to(root).as_posix()] = path.read_bytes()
    for path in sorted((root / "deploy/winddesk/backend").glob("*.py")):
        files[path.relative_to(root).as_posix()] = path.read_bytes()
    files["SOURCE_COMMIT"] = (commit + "\n").encode()
    return files


def build_package(args, *, repo_root: Path | None = None) -> dict:
    root = _repo_root(repo_root)
    source_root = args.original_dir if getattr(args, "original_dir", None) else args.candidate
    atlas_assets_dir = getattr(args, "atlas_assets_dir", None)
    portable_dir = getattr(args, "portable_dir", None)
    candidate_models = load_candidate_models(args.candidate_models_dir)
    refreshed = Path(args.build_root) / "champion_candidate"
    refresh_candidate(
        source_root, refreshed,
        repo_root=root, atlas_assets_dir=atlas_assets_dir, portable_dir=portable_dir,
    )
    exe = build_exe(refreshed, args.tools, Path(args.build_root) / "champion_build", args.base_payload, repo_root=root)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    only = getattr(args, "only", "all")
    output_name = getattr(args, "output_name", None) or DEFAULT_OUTPUT_NAME

    win = None
    source = None
    if only == "all":
        launcher = b'@echo off\r\ncd /d "%~dp0"\r\nWindDesk-Champion.exe --demo\r\n'
        readme = ("""风迹 · WindDesk 1.5 主力模型增强版（Windows x64 兼容版）
含原版内部示例库与本地模型，仅限内部评审；未在 Windows 真机启动验证，未签名。
解压到独立目录，双击“启动风迹增强版.cmd”使用独立历史工作区副本。
""" + CANDIDATE_NOTE).encode("utf-8-sig")
        win = write_zip(
            out / "WindDesk-Champion-compat-win-x64-Perf.zip",
            "WindDesk-Champion",
            {
                "WindDesk-Champion.exe": exe.read_bytes(),
                "启动风迹增强版.cmd": launcher,
                "使用说明.txt": readme,
                "SOURCE_COMMIT": (commit + "\n").encode(),
                **candidate_models,
            },
            {"WindDesk-Champion.exe": 0o755},
        )
        source = write_zip(out / "WindDesk-Champion-source-Perf.zip", "WindDesk-Champion-source",
                           source_files(commit, repo_root=root))

    tauri_result = None
    tauri_exe = resolve_tauri_exe(getattr(args, "tauri_exe", None))
    webview = resolve_webview2_dll(getattr(args, "webview2_dll", None))
    if tauri_exe and tauri_exe.is_file() and webview and webview.is_file():
        tauri_bytes = tauri_exe.read_bytes()
        if b"WindDesk-Champion.exe" not in tauri_bytes:
            raise ValueError("Tauri executable is missing bundled sidecar discovery path")
        common = {
            "WindDesk-Champion-Tauri.exe": tauri_bytes,
            "WindDesk-Champion.exe": exe.read_bytes(),
            "WebView2Loader.dll": webview.read_bytes(),
        }
        prefix = "WindDesk-Tauri-Unified"
        extra = {
            "启动 WindDesk.cmd": b'@echo off\r\ncd /d "%~dp0"\r\nset WINDDESK_PROFILE=history\r\nstart "" "%~dp0WindDesk-Champion-Tauri.exe"\r\n',
            "启动 WindDesk（本机工作区）.cmd": b'@echo off\r\ncd /d "%~dp0"\r\nset WINDDESK_PROFILE=workspace\r\nstart "" "%~dp0WindDesk-Champion-Tauri.exe"\r\n',
            "使用说明.txt": (f"""风迹 WindDesk 1.5 统一增强客户端（Windows x64 Tauri 2，{output_name}）
同一 Tauri 主程序、同一 sidecar、同一工作区与同一数据库；无需重启即可在顶栏“风迹航电 / WindDesk 经典”之间切换，并保留当前页面、任务、输入、日期、批次、进行中推理和已运行结果。
本版完成工程可维护性重构：共享前端逻辑（ui-shared/winddesk-shared.js）、拆分三栏图表/面板/桥接与主力曲线模块、统一算法目录与运行器注册（algorithm_registry.json）、去本机硬编码路径与独立可配置构建入口。
预测数学、模型权重、考核口径、数据划分与脱敏扫描保持不变；仅 validation，test_unlocked=false。
“启动 WindDesk.cmd”默认独立历史示例库（演示脱敏）；“启动 WindDesk（本机工作区）.cmd”使用本机工作区模式（不注入演示种子）。
需要 Windows 10/11 x64 + WebView2 Runtime；Linux 交叉构建 PE GUI 已校验，未 Windows 真机验收、未签名。
""" + CANDIDATE_NOTE).encode("utf-8-sig"),
        }
        files = dict(common)
        files.update(extra)
        files["SOURCE_COMMIT"] = (commit + "\n").encode()
        files.update(candidate_models)
        tauri_result = {
            prefix: write_zip(
                out / f"{output_name}.zip",
                prefix,
                files,
                {"WindDesk-Champion-Tauri.exe": 0o755, "WindDesk-Champion.exe": 0o755, "WebView2Loader.dll": 0o755},
            )
        }
    return {
        "commit": commit,
        "output_name": output_name,
        "windows_compat": win,
        "source": source,
        "tauri": tauri_result,
        "exe": str(exe.resolve()),
        "candidate": str(refreshed.resolve()),
    }

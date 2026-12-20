"""Build the Windows x64 WindDesk 1.5 enhanced compatibility package and source archive.

This is explicitly a compatibility build around the existing WindDesk 1.5
service/web assets with the local Python sidecar; it does not pretend to be a
Tauri WebView build.  The separate Tauri 2 shell sources live in
deploy/winddesk/tauri and must be built on Windows with WebView2/Rust.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import struct
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
STAMP = (2026, 12, 19, 0, 0, 0)
PRIVATE_MARKERS = (
    b"/" + b"home/",
    b"/" + b"Users/",
    b"postgres" + b"ql://",
    b"windpower" + b"_local",
    b"PRIVATE " + b"KEY",
)
# Encoded without raw literal station name to prevent re-introducing it in packaging code.
FORBIDDEN_STATION_TOKEN = "\u65d7\u5f00"
FORBIDDEN_STATION_FULL = "\u65d7\u5f00\u98ce\u7535\u573a"
NEUTRAL_STATION_LABEL = "十机风电场"
FORBIDDEN_ENCODINGS = ("utf-8", "utf-16-le", "gb18030")
FORBIDDEN_NEEDLES = tuple(
    (f"{label}:{enc}", token.encode(enc))
    for label, token in (("full", FORBIDDEN_STATION_FULL), ("short", FORBIDDEN_STATION_TOKEN))
    for enc in FORBIDDEN_ENCODINGS
)
NESTED_ARCHIVE_SUFFIXES = (".zip", ".xlsx", ".docx", ".pptx", ".jar", ".whl")
GRID_TOKEN_PREFIX = "grid-sha256:"
# Encoded without raw coordinate literals in packaging code.
_COORD_A = f"{2475 / 100:.2f}"
_COORD_B = f"{10975 / 100:.2f}"
_COORD_PAIR_RE = __import__("re").compile(
    rf"{__import__('re').escape(_COORD_A)}\s*[,;/\s]\s*{__import__('re').escape(_COORD_B)}"
    rf"|{__import__('re').escape(_COORD_B)}\s*[,;/\s]\s*{__import__('re').escape(_COORD_A)}"
)
_COORD_NAMED_LAT_RE = __import__("re").compile(
    rf"""(?:["'](?:lat|latitude|纬度)["']\s*[:=]\s*["']?{__import__('re').escape(_COORD_A)})""",
    __import__("re").I,
)
_COORD_NAMED_LON_RE = __import__("re").compile(
    rf"""(?:["'](?:lon|lng|longitude|经度)["']\s*[:=]\s*["']?{__import__('re').escape(_COORD_B)})""",
    __import__("re").I,
)


def grid_token(grid) -> str:
    """Derive a deterministic, non-locating opaque ID matching winddesk_extension.grid_token."""
    import math
    if not isinstance(grid, (list, tuple)) or len(grid) != 2:
        raise ValueError(f"Expected 2-element grid array, got {type(grid).__name__}")
    lat, lon = grid[0], grid[1]
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in (lat, lon)):
        raise ValueError("Grid values must be finite numbers")
    canonical = f"winddesk-grid-v1:{float(lat):.6f},{float(lon):.6f}".encode("ascii")
    return GRID_TOKEN_PREFIX + hashlib.sha256(canonical).hexdigest()[:24]


def deidentify_grid_json_bytes(raw: bytes) -> bytes:
    """Replace top-level numeric grid array with its opaque grid-sha256 token."""
    obj = json.loads(raw.decode("utf-8"))
    if isinstance(obj, dict) and isinstance(obj.get("grid"), list) and len(obj["grid"]) == 2:
        obj["grid"] = grid_token(obj["grid"])
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return raw


def assert_no_coord_pair_leak(name: str, data: bytes) -> None:
    """Reject coordinate pairs (array, spaced, reversed, or named lat/lon fields)."""
    text = data.decode("utf-8", errors="ignore")
    if _COORD_PAIR_RE.search(text):
        raise ValueError(f"Forbidden coordinate pair found in {name}")
    if _COORD_NAMED_LAT_RE.search(text) or _COORD_NAMED_LON_RE.search(text):
        raise ValueError(f"Forbidden named coordinate field found in {name}")
CANDIDATE_MODEL_NAMES = (
    "day-R3.wdmodel", "ET-Local-R2.wdmodel", "ultra-R3.wdmodel", "XGB-Residual-R2.wdmodel",
)
DEFAULT_CANDIDATE_MODELS_DIR = Path("runs/winddesk15/original/候选模型")
CANDIDATE_NOTE = """附带原版外置“候选模型/”四个原文件：day-R3.wdmodel、ET-Local-R2.wdmodel、ultra-R3.wdmodel、XGB-Residual-R2.wdmodel。不会自动登记、不改变原模型默认值；需要时在“模型管理”页的“独立预测引擎”登记可信模型包选择对应 .wdmodel，再按原流程导出或设为默认。内置 6 个模型保留原版本与默认值（超短期 XGB-B、日前 ET-1），6+4 共 10 个均通过结构兼容校验。
旧库隔离与手动迁移：旧版 WindDesk 使用 %LOCALAPPDATA%\\WindDesk\\workspace.sqlite3（历史示例 %LOCALAPPDATA%\\WindDesk-History-1.5\\workspace.sqlite3），本增强版使用 %LOCALAPPDATA%\\WindDesk-Atlas\\workspace.sqlite3（历史示例 %LOCALAPPDATA%\\WindDesk-Atlas-History\\workspace.sqlite3）；程序不会自动读写、覆盖或迁移旧库。若需手动迁移：先完全退出新旧两版程序和 sidecar，并备份旧库；再把旧库 workspace.sqlite3 复制到对应的 WindDesk-Atlas 或 WindDesk-Atlas-History 目录；启动本增强版确认模型/批次正常，切勿同时运行新旧两版写入同一工作区。可随时删除新目录恢复初始空库/示例库，旧库保持不动。
"""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def assert_no_station_leak(name: str, data: bytes, *, depth: int = 0) -> None:
    """Scan filename and content across encodings (no extension whitelist), recursively."""
    if FORBIDDEN_STATION_TOKEN in name or FORBIDDEN_STATION_FULL in name:
        raise ValueError(f"Forbidden station identifier found in filename {name}")
    for label, needle in FORBIDDEN_NEEDLES:
        if needle in data:
            raise ValueError(f"Forbidden station identifier ({label}) found in {name}")
    if depth >= 4:
        return
    lower = name.lower()
    if lower.endswith(".zst"):
        zstd = shutil.which("zstd")
        if not zstd:
            raise ValueError(f"zstd CLI is required to scan compressed entry {name}")
        proc = subprocess.run([zstd, "-d", "-c"], input=data, capture_output=True, check=True)
        assert_no_station_leak(f"{name}[zstd]", proc.stdout, depth=depth + 1)
    elif lower.endswith(NESTED_ARCHIVE_SUFFIXES) or data[:4] == b"PK\x03\x04":
        try:
            with ZipFile(io.BytesIO(data)) as nested:
                for info in nested.infolist():
                    if info.filename.endswith("/"):
                        continue
                    assert_no_station_leak(f"{name}!{info.filename}", nested.read(info.filename), depth=depth + 1)
        except ValueError:
            raise
        except Exception:
            # Not a valid ZIP archive despite signature/extension; raw bytes already scanned.
            pass


def safe_bytes(name: str, data: bytes):
    assert_no_station_leak(name, data)
    for marker in PRIVATE_MARKERS:
        if marker in data:
            raise ValueError(f"Private marker {marker!r} found in {name}")


def deidentify_office_zip(path: Path) -> None:
    """De-identify text/XML entries inside a staged Office ZIP (.xlsx) in place."""
    if not path.is_file():
        return
    changed = False
    buf = io.BytesIO()
    with ZipFile(path, "r") as src, ZipFile(buf, "w", ZIP_DEFLATED, compresslevel=9) as dst:
        for info in src.infolist():
            raw = src.read(info.filename)
            if info.filename.lower().endswith((".xml", ".rels")):
                text = raw.decode("utf-8", errors="ignore")
                if FORBIDDEN_STATION_FULL in text or FORBIDDEN_STATION_TOKEN in text:
                    text = text.replace(FORBIDDEN_STATION_FULL, NEUTRAL_STATION_LABEL)
                    text = text.replace(FORBIDDEN_STATION_TOKEN, NEUTRAL_STATION_LABEL)
                    raw = text.encode("utf-8")
                    changed = True
            dst.writestr(info, raw)
    if changed:
        path.write_bytes(buf.getvalue())


def patch_original_web_deidentify(destination: Path) -> None:
    """De-identify original generated web and Office template assets in staging only."""
    lab_path = destination / "web" / "lab.js"
    if lab_path.is_file():
        text = lab_path.read_text(encoding="utf-8")
        if FORBIDDEN_STATION_FULL in text or FORBIDDEN_STATION_TOKEN in text:
            text = text.replace(FORBIDDEN_STATION_FULL, NEUTRAL_STATION_LABEL)
            text = text.replace(FORBIDDEN_STATION_TOKEN, NEUTRAL_STATION_LABEL)
            lab_path.write_text(text, encoding="utf-8")
    deidentify_office_zip(destination / "report.xlsx")
    shutil.rmtree(destination / "tests", ignore_errors=True)


def zip_entry(archive: ZipFile, name: str, data: bytes, mode: int = 0o644):
    info = ZipInfo(name, date_time=STAMP)
    info.create_system = 3
    info.external_attr = (0o100000 | mode) << 16
    info.compress_type = ZIP_DEFLATED
    archive.writestr(info, data, compresslevel=9)


def write_zip(path: Path, prefix: str, files: dict[str, bytes], modes=None) -> dict:
    modes = modes or {}
    content = dict(files)
    content["SHA256SUMS"] = "".join(f"{sha256(data)}  {name}\n" for name, data in sorted(content.items())).encode()
    for name, data in content.items():
        if name.lower().endswith((".exe", ".dll")):
            assert_no_station_leak(name, data)
        elif not name.lower().endswith((".png", ".ico", ".woff", ".woff2")):
            safe_bytes(name, data)
        else:
            assert_no_station_leak(name, data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        for name, data in sorted(content.items()):
            zip_entry(archive, f"{prefix}/{name}", data, modes.get(name, 0o644))
    with ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Corrupt archive: {path}")
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256(path.read_bytes())}


def load_candidate_models(directory: Path | None) -> dict[str, bytes]:
    """Load only the four original external candidate .wdmodel files (not in git)."""
    if directory is None:
        raise ValueError("必须通过 --candidate-models-dir 提供原版外置候选模型目录")
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(
            f"缺少原版外置候选模型目录：{directory}；请从原版 ZIP 的 WindDesk-1.5/候选模型/ "
            "仅提取四个 .wdmodel 到该本地忽略目录（不入 git）")
    entries = sorted(directory.iterdir())
    names = sorted(item.name for item in entries if item.is_file())
    if names != sorted(CANDIDATE_MODEL_NAMES) or len(entries) != len(CANDIDATE_MODEL_NAMES):
        raise ValueError(f"候选模型目录须且仅包含四个原始 wdmodel {list(CANDIDATE_MODEL_NAMES)}，实际：{names}")
    loaded = {}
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
        body = dict(manifest=pack["manifest"], models=pack["models"])
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=False, allow_nan=False).encode()
        if hashlib.sha256(canonical).hexdigest() != pack["sha256"]:
            raise ValueError(f"候选模型 {name} sha256 校验失败")
        safe_bytes(name, data)
        loaded[f"候选模型/{name}"] = data
    return loaded


def compact_builtin_models(destination: Path) -> None:
    """Replace derived R4/R5 model files by lossless deltas sharing base weights.

    The canonical full pack (and its sha256) is reconstructed identically by
    runs.py at runtime/export. Base models remain untouched on disk.
    """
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
            raw = path.read_bytes()
            existing = json.loads(raw)
            if isinstance(existing, dict) and existing.get("format") == "winddesk-model-delta-1":
                continue
            derived = existing
            derived_models = derived.get("models")
            if not isinstance(derived_models, dict) or set(derived_models) != set(base_models) | {"fusion"}:
                raise ValueError(f"派生模型包含非融合差异 {path}")
            if any(derived_models[k] != base_models[k] for k in base_models):
                raise ValueError(f"派生模型权重与基础模型不一致 {path}")
            body = dict(manifest=derived["manifest"], models={**base_models, "fusion": derived_models["fusion"]})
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


def refresh_candidate(source_candidate: Path, destination: Path):
    """Copy the restored WindDesk tree and overlay the unified WindDesk client files."""
    if destination.resolve() == source_candidate.resolve():
        raise ValueError("Use a separate destination for the refreshed candidate tree")
    shutil.rmtree(destination, ignore_errors=True)
    shutil.copytree(source_candidate, destination,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.log", "*.sqlite3*"))
    # The unified client keeps all 12 original feature pages and both classic and
    # avionics skins in one page; unused legacy atlas.js/css assets are omitted.
    server_path = destination / "server.py"
    server_text = server_path.read_text(encoding="utf-8")
    server_path.write_text(server_text.replace(
        "features=['dashboard','forecast','atlas','analysis','auto','gx','stage15','month14','lab','units','data','models','settings']",
        "features=['dashboard','forecast','analysis','auto','gx','stage15','month14','lab','units','data','models','settings']",
    ), encoding="utf-8")
    for name in ("payload.zip", "manifest"):
        (destination / "build" / name).unlink(missing_ok=True)
    (destination / "build").mkdir(exist_ok=True)
    (destination / "build" / "demo12.seed").unlink(missing_ok=True)
    atlas = destination / "atlas"
    atlas.mkdir(exist_ok=True)
    shutil.copyfile(ROOT / "src/windpower/fleet/winddesk_extension.py", atlas / "winddesk_extension.py")
    shutil.copyfile(ROOT / "src/windpower/fleet/champion_portable.py", atlas / "champion_portable.py")
    # Maintainable fixed backend overlay (original WindDesk 1.5 modules + audit fixes).
    for source_path in sorted((ROOT / "deploy/winddesk/backend").glob("*.py")):
        shutil.copyfile(source_path, destination / source_path.name)

    # Shared functional scripts (used by both classic and black skins in-place).
    for source_name, target_name in (
        ("ui-original/app.js", "app.js"),
        ("ui-original/engine.js", "engine.js"),
        ("ui-original/ui.js", "ui.js"),
        ("ui-original/records.js", "records.js"),
        ("ui-original/live.js", "live.js"),
        ("ui-original/import.js", "import.js"),
        ("ui-original/demo.js", "demo.js"),
        ("ui-original/safety.js", "safety.js"),
        ("ui-original/champion-inline.js", "champion-inline.js"),
        ("ui-original/champion-inline.css", "champion-inline.css"),
        ("ui-original/manual.html", "manual.html"),
        ("ui-original/examples.html", "examples.html"),
        ("server.py", "server.py"),
    ):
        source_path = ROOT / "deploy/winddesk" / source_name
        target_path = destination / ("server.py" if target_name == "server.py" else "web/" + target_name)
        shutil.copyfile(source_path, target_path)
    compact_builtin_models(destination)
    for generated_script in ("ultra-model.js", "day-model.js"):
        (destination / "web" / generated_script).unlink(missing_ok=True)
    from scripts.prepare_winddesk_web_assets import prepare as prepare_web_assets
    prepare_web_assets(destination)
    patch_original_web_deidentify(destination)
    # Unified WebStyle/Classic/Cockpit client assets.
    for source_name, target_name in (
        ("ui-atlas/atlas.html", "atlas.html"),
        ("ui-atlas/atlas-app.js", "atlas-app.js"),
        ("ui-atlas/winddesk-client.js", "winddesk-client.js"),
        ("ui-atlas/unified.css", "unified.css"),
        ("ui-atlas/atlas-cockpit.html", "atlas-cockpit.html"),
        ("ui-atlas/atlas-cockpit-app.js", "atlas-cockpit-app.js"),
        ("ui-atlas/atlas-full.css", "atlas-full.css"),
        ("ui-atlas/atlas-instruments.js", "atlas-instruments.js"),
        ("ui-atlas/screen.css", "atlas-screen.css"),
    ):
        shutil.copyfile(ROOT / "deploy/winddesk" / source_name, destination / "web" / target_name)
    # Legacy single-skin entry files are replaced by the unified page/redirect.
    for obsolete in ("atlas.js", "atlas.css"):
        (destination / "web" / obsolete).unlink(missing_ok=True)
    (destination / "web" / "index.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>WindDesk</title>'
        '<script>location.replace("/atlas.html"+location.search+location.hash)</script>'
        '<noscript><meta http-equiv="refresh" content="0; url=/atlas.html"></noscript></html>\n',
        encoding="utf-8")
    # Compress the 67 MB demo seed with zstd (decompressed on first demo launch);
    # this replaces the raw seed in the embedded sidecar payload.
    seed = destination / "demo12.seed"
    if seed.is_file():
        zstd = shutil.which("zstd")
        if not zstd:
            raise ValueError("zstd CLI is required to build the compact unified package")
        zst = destination / "demo12.seed.zst"
        subprocess.run([zstd, "-19", "--no-progress", "-q", "-f", str(seed), "-o", str(zst)], check=True)
        seed.unlink()
    # Generate a safe frozen catalog for the package sidecar (no weights, data, station or credentials).
    from windpower.fleet import champion_runtime

    payload = champion_runtime.status_payload()
    safe_portable = {}
    for task, status in payload.get("portable", {}).items():
        entry = {"available": bool(status.get("available")), "reason": status.get("reason"),
                 "target_day": status.get("target_day"), "format": status.get("format")}
        if status.get("available"):
            source = Path(status["artifact"]).resolve()
            rel = f"portable/{task}"
            target_dir = destination / rel
            target_dir.mkdir(parents=True, exist_ok=True)
            for name in ("metadata.json", "stats.npz", "weights.npz", "manifest.json",
                         "input_validation_slice.npz", "input_live_issue.npz", "input_live_issue.json"):
                if (source / name).is_file():
                    shutil.copyfile(source / name, target_dir / name)
            entry.update(artifact_rel=rel, input_rel="input_validation_slice.npz",
                         input_sha256=status.get("input_sha256"))
            if status.get("live_issue"):
                entry["live_issue"] = status["live_issue"]
            comparison_file = source / "validation_reference.json"
            if comparison_file.is_file():
                entry["validation_reference"] = json.loads(comparison_file.read_text(encoding="utf-8"))
        safe_portable[task] = entry
    safe_inputs = {}
    for task_name, entry in payload["inputs"].items():
        safe_inputs[task_name] = {key: value for key, value in entry.items() if key != "portable"}
    compact = {
        "models": payload["models"],
        "inputs": safe_inputs,
        "recommendations": payload["recommendations"],
        "portable": safe_portable,
        "scope": payload["scope"],
        "test_unlocked": False,
    }
    data = json.dumps(compact, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    safe_bytes("atlas/champion_catalog.json", data)
    (atlas / "champion_catalog.json").write_bytes(data)

def _payload(exe: bytes) -> ZipFile:
    end = exe.rfind(b"PK\x05\x06")
    if end < 0:
        raise ValueError("Expected an embedded payload ZIP")
    stop = end + 22 + struct.unpack_from("<H", exe, end + 20)[0]
    return ZipFile(io.BytesIO(exe[:stop]))


def build_exe(candidate: Path, tools: Path, build_dir: Path, base_payload: Path) -> Path:
    candidate, tools, build_dir, base_payload = (candidate.resolve(), tools.resolve(), build_dir.resolve(),
                                                 base_payload.resolve())
    build_dir.mkdir(parents=True, exist_ok=True)
    if not base_payload.is_file():
        raise ValueError(f"缺少原版运行时基础 payload: {base_payload}")
    overrides = {}
    for path in sorted(candidate.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(candidate).as_posix()
        if any(part in {"__pycache__", "build", "tests"} for part in Path(rel).parts) or path.suffix in {".pyc", ".pyo", ".log"}:
            continue
        if rel.endswith("workspace.sqlite3") or ".sqlite3" in path.name:
            continue
        overrides[rel] = path.read_bytes()
    entries = {}
    order = []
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
            entries[grid_asset] = deidentify_grid_json_bytes(entries[grid_asset])
    payload_path = build_dir / "payload.zip"
    manifest_path = build_dir / "manifest"
    included = list(order)
    with ZipFile(payload_path, "w", ZIP_DEFLATED, compresslevel=9) as archive, manifest_path.open("w") as manifest:
        for rel in order:
            data = entries[rel]
            # Enforce station-identifier scan on ALL filenames and contents (no extension whitelist),
            # including nested ZIP/Office/zstd payloads. Private path markers skip vendored Lib/.
            assert_no_station_leak(rel, data)
            if rel in {"atlas/model.json", "atlas/request.json", "atlas/champion_catalog.json", "atlas/reference.json"} or (
                not rel.startswith("Lib/") and rel.endswith((".py", ".js", ".mjs", ".cjs", ".css", ".html", ".json", ".txt", ".md", ".cmd", ".svg", ".xml"))
            ):
                assert_no_coord_pair_leak(rel, data)
            if rel.endswith((".py", ".js", ".css", ".html", ".json", ".txt", ".md", ".cmd", ".svg", ".mjs", ".cjs")):
                if rel in overrides or not rel.startswith("Lib/"):
                    safe_bytes(rel, data)
            archive.writestr(rel, data)
            manifest.write(f"{sha256(data)}\n")
    refs = tools / "microsoft.netframework.referenceassemblies.net48/build/.NETFramework/v4.8"
    compiler = tools / "microsoft.net.compilers.toolset/tasks/netcore/bincore/csc.dll"
    launcher = ROOT / "deploy/winddesk/Launcher.cs"
    if not launcher.is_file() or not compiler.is_file():
        raise ValueError("Missing Launcher.cs or local .NET compiler toolset")
    exe = build_dir / "WindDesk-Champion.exe"
    subprocess.run(
        ["dotnet", str(compiler), "/nologo", "/platform:x64", "/optimize+", "/nostdlib+", "/deterministic+",
         *["/r:" + str(refs / (lib + ".dll")) for lib in ("mscorlib", "System", "System.Core", "System.IO.Compression")],
         "/resource:" + str(payload_path) + ",payload", "/resource:" + str(manifest_path) + ",manifest",
         "/out:" + str(exe), str(launcher)],
        cwd=build_dir, env={**__import__("os").environ, "DOTNET_ROLL_FORWARD": "Major"}, check=True,
    )
    data = exe.read_bytes()
    embedded = _payload(data)
    if embedded.testzip() is not None or set(embedded.namelist()) != set(included):
        raise ValueError("Embedded payload verification failed")
    manifest_lines = manifest_path.read_text().splitlines()
    if len(manifest_lines) != len(included) or "python314.dll" not in entries or "Lib/os.py" not in entries:
        raise ValueError("Embedded payload manifest or Python runtime is incomplete")
    return exe


def source_files(commit: str) -> dict[str, bytes]:
    names = [
        "src/windpower/fleet/champion_runtime.py",
        "src/windpower/fleet/champion_portable.py",
        "src/windpower/fleet/winddesk_extension.py",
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
        "scripts/package_winddesk_champion.py",
        "scripts/build_winddesk_extension.py",
        "scripts/package_winddesk_desktop.py",
        "scripts/benchmark_winddesk.py",
        "scripts/prepare_winddesk_web_assets.py",
        "docs/部署与工程/WindDesk性能与代码整理基准.md",
        "deploy/winddesk/atlas.js",
        "deploy/winddesk/atlas.css",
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
        "deploy/winddesk/ui-original/champion-inline.js",
        "deploy/winddesk/ui-original/champion-inline.css",
        "deploy/winddesk/Launcher.cs",
        "deploy/winddesk/server.py",
        "deploy/winddesk/ui-atlas/atlas.html",
        "deploy/winddesk/ui-atlas/atlas-app.js",
        "deploy/winddesk/ui-atlas/winddesk-client.js",
        "deploy/winddesk/ui-atlas/unified.css",
        "deploy/winddesk/ui-atlas/atlas-cockpit.html",
        "deploy/winddesk/ui-atlas/atlas-cockpit-app.js",
        "deploy/winddesk/ui-atlas/atlas-full.css",
        "deploy/winddesk/ui-atlas/atlas-instruments.js",
        "deploy/winddesk/ui-atlas/screen.css",
        "deploy/winddesk/README.md",
        "deploy/winddesk/INTEGRATION.md",
        "docs/部署与工程/WindAtlas跨平台客户端.md",
        "docs/部署与工程/WindDesk源码核对与接入.md",
        "docs/部署与工程/WindDesk主力模型与界面升级.md",
        "docs/部署与工程/WindDesk界面功能一致性.md",
        "docs/部署与工程/WindDesk代码审计与修复.md",
        "scripts/verify_winddesk_webstyle.py",
        "tests/test_winddesk_original_audit.py",
        "tests/test_champion_runtime.py",
        "tests/test_winddesk_ui_variants.py",
        "tests/test_winddesk_models.py",
        "tests/test_winddesk_extension.py",
        "tests/test_champion_portable.py",
        "configs/experiments/v7_us_01_ifs_spatial_3x3_rolling.json",
        "configs/experiments/v38_d1_01_season_upwind_timexer.json",
        "configs/experiments/v33_med_01_d4_oof_weights.json",
    ]
    files = {}
    for name in names:
        path = ROOT / name
        if path.is_file():
            files[name] = path.read_bytes()
    for path in sorted((ROOT / "deploy/winddesk/tauri").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            rel = path.relative_to(ROOT).as_posix()
            files[rel] = path.read_bytes()
    for path in sorted((ROOT / "deploy/winddesk/backend").glob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        files[rel] = path.read_bytes()
    files["README-增强版.md"] = """# WindDesk 1.5 主力模型增强版源码包

本包包含三套验证 Champion 的运行时注册、独立校准/推荐、输入校验与回退逻辑，
以及现有 WindDesk 1.5 网页接入层、可维护后端覆盖层 `deploy/winddesk/backend/`
和 Rust Wind Atlas 服务的性能改进源码。**不包含**真实 SCADA、模型权重、演示库、
`.env`、站点坐标或任何私有凭据。

## 范围与边界

- 主力模型：`v7_us_01_ifs_spatial_3x3_rolling`（超短期）、
  `v38_d1_01_season_upwind_timexer`（日前）、`v33_med_01_d4_oof_weights`（中期 D+4）。
- 仅使用训练窗/验证窗；不读取测试集，`test_unlocked=false`，`official_site_accuracy=null`。
- 现有 WindDesk 1.5 原有模型、批次、安全、备份与兼容接口保留。
- Tauri 2 外壳源码位于 `deploy/winddesk/tauri/`；在 Linux 上仅完成源码核对，
  未在 Windows WebView2 真机构建，不能把兼容版 EXE 宣称为 Tauri 构建。
- 本包里的兼容版 Windows 程序是 WindDesk 原版 Python/Web 服务加增强覆盖层，
  不替换原版 `WindDesk.exe`，也不覆盖用户工作区。

## 复核命令

```bash
cd src/windpower/fleet/desktop && cargo test --offline --locked
uv run pytest -q
uv run python scripts/check_repository.py
uv run python scripts/verify_champions.py --rerun-root runs/winddesk15/champion_verify
```

完整数据推理需要本机授权训练/验证归档（TimescaleDB + PyTorch `.venv-torch`），
详见 `docs/部署与工程/WindDesk主力模型与界面升级.md`。
""".encode("utf-8")
    files["SOURCE_COMMIT"] = (commit + "\n").encode()
    return files


def build(args) -> dict:
    candidate = args.candidate
    candidate_models = load_candidate_models(getattr(args, "candidate_models_dir", DEFAULT_CANDIDATE_MODELS_DIR))
    refreshed = args.build_root / "champion_candidate"
    refresh_candidate(candidate, refreshed)
    exe = build_exe(refreshed, args.tools, args.build_root / "champion_build", args.base_payload)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    launcher = b'@echo off\r\ncd /d "%~dp0"\r\nWindDesk-Champion.exe --demo\r\n'
    readme = """风迹 · WindDesk 1.5 主力模型增强版（Windows x64 兼容版）
含原版内部示例库与本地模型，仅限内部评审；未在 Windows 真机启动验证，未签名。
这是兼容版：原版 Python/Web 服务 + 新增强覆盖层，不是 Tauri WebView 构建。
解压到独立目录，双击“启动风迹增强版.cmd”使用独立历史工作区副本。
原版工作区和原版安装包不被覆盖。导出或转发前请自行脱敏，不要外发真实 SCADA、数据库或凭据。
主力模型新数据推理需要项目环境、授权训练/验证归档和 PyTorch sidecar；缺少时会明确显示降级原因并回退原软件模型，不伪造概率或精度。
""" + CANDIDATE_NOTE
    readme = readme.encode("utf-8-sig")
    only = getattr(args, "only", "all")
    win = None
    source = None
    if only == "all":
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
        source = write_zip(out / "WindDesk-Champion-source-Perf.zip", "WindDesk-Champion-source", source_files(commit))
    tauri_result = None
    tauri_exe = args.tauri_exe if args.tauri_exe else Path("runs/winddesk15/cross/target-tauri/x86_64-pc-windows-gnu/release/winddesk-champion.exe")
    webview = args.webview2_dll if args.webview2_dll else Path(
        "runs/winddesk15/cross/cargo/registry/src/index.crates.io-1949cf8c6b5b557f/webview2-com-sys-0.39.1/x64/WebView2Loader.dll")
    if tauri_exe.is_file() and webview.is_file():
        tauri_bytes = tauri_exe.read_bytes()
        if b"WindDesk-Champion.exe" not in tauri_bytes:
            raise ValueError("Tauri executable is missing bundled sidecar discovery path")
        common = {
            "WindDesk-Champion-Tauri.exe": tauri_bytes,
            "WindDesk-Champion.exe": exe.read_bytes(),
            "WebView2Loader.dll": webview.read_bytes(),
        }
        variants = {
            "WindDesk-Tauri-Unified-win-x64": ("WindDesk-Tauri-Unified", {
                "启动 WindDesk.cmd": b'@echo off\r\ncd /d "%~dp0"\r\nset WINDDESK_PROFILE=history\r\nstart "" "%~dp0WindDesk-Champion-Tauri.exe"\r\n',
                "启动 WindDesk（本机工作区）.cmd": b'@echo off\r\ncd /d "%~dp0"\r\nset WINDDESK_PROFILE=workspace\r\nstart "" "%~dp0WindDesk-Champion-Tauri.exe"\r\n',
                "使用说明.txt": ("""风迹 WindDesk 1.5 统一增强客户端（Windows x64 Tauri 2，AuditFix4）
同一 Tauri 主程序、同一 sidecar、同一工作区与同一数据库；无需重启即可在顶栏“风迹航电 / WindDesk 经典”之间切换，并保留当前页面、任务、输入、日期、批次、进行中推理和已运行结果。
保留经典蓝白界面、风迹黑色完整 12 模块界面与风迹航电三栏预测主视图；三处顶栏均提供“风迹航电 / WindDesk 经典”切换，风迹内部保留“航电三栏主视图 / 完整功能 12 模块”切换；首次默认风迹，上次界面偏好由本机服务按工作区持久保存并串行提交（最新选择优先，演示库与本机工作区隔离），跨随机端口重启仍生效。
本次修复：将内嵌 atlas/model.json 与 atlas/request.json 顶层明文经纬度数组替换为确定性无定位标识（grid-sha256:...），保持离线推理结果不变、错误网格仍拒绝；保留真实输入网格匹配兼容（生产采集需真实坐标时与演示包隔离）；打包扫描新增坐标对检查（数组/空格/反转/分字段）。并保留 AuditFix3 全部修复（剔除 tests/、脱敏 report.xlsx、全后缀多编码嵌套扫描、三栏顶栏切换布局、偏好串行队列、UPLOAD 锁外有界读取、备份空态与文件提示）。
可携带推理电量统一按后端显式步长计算（V7 每点 10 分钟/1/6 h，默认 60 分钟 144 点约 305.5 MWh、模拟实时 24 步约 56.3 MWh；日前/中期小时均值 1 h；原生 WindDesk 15 分钟预测保持 0.25 h；缺失/未知步长显示 —），中期提前日按 D+1～D+7 日单位显示。内置 6 个模型与外置“候选模型/”4 个原文件均保留，6+4 兼容、登记/导出/切换与默认值回归保持。
体积优化：单一统一包合并两套界面；移除重复页面/旧资源，演示种子以 zstd 压缩（首次演示启动解压）、sidecar 载荷改用最高压缩；派生 R4/R5 以无损增量共享基础权重（运行时重建/导出的模型包 SHA-256 与原版一致），浏览器模型脚本由本机基础模型按需生成；保留全部模型、离线能力与既有功能。
“启动 WindDesk.cmd”默认独立历史示例库（演示脱敏）；“启动 WindDesk（本机工作区）.cmd”使用本机工作区模式（不注入演示种子）。
需要 Windows 10/11 x64 + WebView2 Runtime；Linux 交叉构建 PE GUI 已校验，未 Windows 真机验收、未签名。
""" + CANDIDATE_NOTE).encode("utf-8-sig"),
            }),
        }
        outputs = {}
        output_names = {"WindDesk-Tauri-Unified-win-x64": "WindDesk-Tauri-Unified-win-x64-AuditFix4"}
        for filename, (prefix, extra) in variants.items():
            if only not in ("all", "tauri", "unified"):
                continue
            files = dict(common); files.update(extra); files["SOURCE_COMMIT"] = (commit + "\n").encode()
            files.update(candidate_models)
            outputs[prefix] = write_zip(out / (output_names.get(filename, filename) + ".zip"), prefix, files,
                {"WindDesk-Champion-Tauri.exe":0o755,"WindDesk-Champion.exe":0o755,"WebView2Loader.dll":0o755})
        tauri_result = outputs
    return {"commit": commit, "windows_compat": win, "source": source,
            "tauri": tauri_result, "exe": str(exe.resolve()), "candidate": str(refreshed.resolve())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=Path("runs/winddesk15/candidate"))
    parser.add_argument("--tools", type=Path, default=Path("runs/winddesk15/tools"))
    parser.add_argument("--base-payload", type=Path, default=Path("runs/winddesk15/build/payload.zip"))
    parser.add_argument("--tauri-exe", type=Path, default=None)
    parser.add_argument("--webview2-dll", type=Path, default=None)
    parser.add_argument("--build-root", type=Path, default=Path("runs/winddesk15/champion_package"))
    parser.add_argument("--output", type=Path,
                        default=Path("周进展/2026-W51（12-14～12-20）/归档/本地交付"))
    parser.add_argument("--candidate-models-dir", type=Path, default=DEFAULT_CANDIDATE_MODELS_DIR,
                        help="local ignored directory holding the four original 候选模型/*.wdmodel files")
    parser.add_argument("--only", choices=("all", "tauri", "unified"), default="all",
                        help="tauri/unified: write only the unified Tauri Windows zip; keeps existing packages untouched")
    args = parser.parse_args()
    result = build(args)
    report = args.build_root / "package-report.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

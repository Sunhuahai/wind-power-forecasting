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
PRIVATE_MARKERS = (b"/" + b"home/", b"/" + b"Users/", b"postgres" + b"ql://", b"windpower" + b"_local", b"PRIVATE " + b"KEY")
CANDIDATE_MODEL_NAMES = (
    "day-R3.wdmodel", "ET-Local-R2.wdmodel", "ultra-R3.wdmodel", "XGB-Residual-R2.wdmodel",
)
DEFAULT_CANDIDATE_MODELS_DIR = Path("runs/winddesk15/original/候选模型")
CANDIDATE_NOTE = """附带原版外置“候选模型/”四个原文件：day-R3.wdmodel、ET-Local-R2.wdmodel、ultra-R3.wdmodel、XGB-Residual-R2.wdmodel。不会自动登记、不改变原模型默认值；需要时在“模型管理”页的“独立预测引擎”登记可信模型包选择对应 .wdmodel，再按原流程导出或设为默认。内置 6 个模型保留原版本与默认值（超短期 XGB-B、日前 ET-1），6+4 共 10 个均通过结构兼容校验。
旧库隔离与手动迁移：旧版 WindDesk 使用 %LOCALAPPDATA%\\WindDesk\\workspace.sqlite3（历史示例 %LOCALAPPDATA%\\WindDesk-History-1.5\\workspace.sqlite3），本增强版使用 %LOCALAPPDATA%\\WindDesk-Atlas\\workspace.sqlite3（历史示例 %LOCALAPPDATA%\\WindDesk-Atlas-History\\workspace.sqlite3）；程序不会自动读写、覆盖或迁移旧库。若需手动迁移：先完全退出新旧两版程序和 sidecar，并备份旧库；再把旧库 workspace.sqlite3 复制到对应的 WindDesk-Atlas 或 WindDesk-Atlas-History 目录；启动本增强版确认模型/批次正常，切勿同时运行新旧两版写入同一工作区。可随时删除新目录恢复初始空库/示例库，旧库保持不动。
"""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_bytes(name: str, data: bytes):
    for marker in PRIVATE_MARKERS:
        if marker in data:
            raise ValueError(f"Private marker {marker!r} found in {name}")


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
        if not name.lower().endswith((".exe", ".dll", ".zip", ".png", ".ico", ".woff", ".woff2")):
            safe_bytes(name, data)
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


def refresh_candidate(source_candidate: Path, destination: Path):
    """Copy the restored WindDesk tree and overlay the champion extension files."""
    if destination.resolve() == source_candidate.resolve():
        raise ValueError("Use a separate destination for the refreshed candidate tree")
    shutil.rmtree(destination, ignore_errors=True)
    shutil.copytree(source_candidate, destination,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.log", "*.sqlite3*"))
    # The original-style UI keeps the pristine WindDesk navigation without the
    # old separate "atlas" page; the web-style UI is opened at /atlas.html.
    server_path = destination / "server.py"
    server_text = server_path.read_text(encoding="utf-8")
    server_path.write_text(server_text.replace(
        "features=['dashboard','forecast','atlas','analysis','auto','gx','stage15','month14','lab','units','data','models','settings']",
        "features=['dashboard','forecast','analysis','auto','gx','stage15','month14','lab','units','data','models','settings']",
    ), encoding="utf-8")
    for name in ("payload.zip", "manifest"):
        (destination / "build" / name).unlink(missing_ok=True)
    (destination / "build").mkdir(exist_ok=True)
    if not (destination / "build" / "demo12.seed").exists() and (destination / "demo12.seed").exists():
        shutil.copyfile(destination / "demo12.seed", destination / "build" / "demo12.seed")
    atlas = destination / "atlas"
    atlas.mkdir(exist_ok=True)
    shutil.copyfile(ROOT / "src/windpower/fleet/winddesk_extension.py", atlas / "winddesk_extension.py")
    shutil.copyfile(ROOT / "src/windpower/fleet/champion_portable.py", atlas / "champion_portable.py")
    shutil.copyfile(ROOT / "deploy/winddesk/atlas.js", destination / "web/atlas.js")
    shutil.copyfile(ROOT / "deploy/winddesk/atlas.css", destination / "web/atlas.css")
    # Original-style UI: pristine WindDesk 1.5 plus compact in-place champion panel
    # and lazy/binary asset loading for faster start-up and lower memory.
    for source_name, target_name in (
        ("ui-original/index.html", "index.html"),
        ("ui-original/app.js", "app.js"),
        ("ui-original/engine.js", "engine.js"),
        ("ui-original/ui.js", "ui.js"),
        ("ui-original/records.js", "records.js"),
        ("ui-original/live.js", "live.js"),
        ("ui-original/champion-inline.js", "champion-inline.js"),
        ("ui-original/champion-inline.css", "champion-inline.css"),
        ("server.py", "server.py"),
    ):
        source_path = ROOT / "deploy/winddesk" / source_name
        target_path = destination / ("server.py" if target_name == "server.py" else "web/" + target_name)
        shutil.copyfile(source_path, target_path)
    from scripts.prepare_winddesk_web_assets import prepare as prepare_web_assets
    prepare_web_assets(destination)
    # Web/Atlas-style UI: black avionics three-column layout reusing fleet-dashboard assets.
    for source_name, target_name in (
        ("ui-atlas/atlas.html", "atlas.html"),
        ("ui-atlas/atlas-app.js", "atlas-app.js"),
        ("ui-atlas/atlas-cockpit.html", "atlas-cockpit.html"),
        ("ui-atlas/atlas-cockpit-app.js", "atlas-cockpit-app.js"),
        ("ui-atlas/atlas-full.css", "atlas-full.css"),
        ("ui-atlas/atlas-instruments.js", "atlas-instruments.js"),
        ("ui-atlas/screen.css", "atlas-screen.css"),
    ):
        shutil.copyfile(ROOT / "deploy/winddesk" / source_name, destination / "web" / target_name)
    # Generate a safe frozen catalog for the package sidecar (no weights, data, station or credentials).
    from windpower.fleet import champion_runtime

    payload = champion_runtime.status_payload()
    safe_portable = {}
    portable_root = destination / "portable"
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
        if any(part in {"__pycache__", "build"} for part in Path(rel).parts) or path.suffix in {".pyc", ".pyo", ".log"}:
            continue
        if rel.endswith("workspace.sqlite3") or ".sqlite3" in path.name:
            continue
        overrides[rel] = path.read_bytes()
    entries = {}
    order = []
    with ZipFile(base_payload) as base:
        for name in base.namelist():
            if name.endswith("/"):
                continue
            order.append(name)
            entries[name] = overrides.get(name, base.read(name))
    for name in sorted(overrides):
        if name not in entries:
            order.append(name)
            entries[name] = overrides[name]
    payload_path = build_dir / "payload.zip"
    manifest_path = build_dir / "manifest"
    included = list(order)
    with ZipFile(payload_path, "w", ZIP_DEFLATED, compresslevel=2) as archive, manifest_path.open("w") as manifest:
        for rel in order:
            data = entries[rel]
            if rel in overrides and rel.endswith((".py", ".js", ".css", ".html", ".json", ".txt", ".md", ".cmd")):
                safe_bytes(rel, data)
            archive.writestr(rel, data)
            manifest.write(f"{sha256(data)}\n")
    refs = tools / "microsoft.netframework.referenceassemblies.net48/build/.NETFramework/v4.8"
    compiler = tools / "microsoft.net.compilers.toolset/tasks/netcore/bincore/csc.dll"
    launcher = candidate / "tests" / "Launcher.cs"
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
        "deploy/winddesk/ui-original/champion-inline.js",
        "deploy/winddesk/ui-original/champion-inline.css",
        "deploy/winddesk/server.py",
        "deploy/winddesk/ui-atlas/atlas.html",
        "deploy/winddesk/ui-atlas/atlas-app.js",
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
        "scripts/verify_winddesk_webstyle.py",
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
    files["README-增强版.md"] = """# WindDesk 1.5 主力模型增强版源码包

本包包含三套验证 Champion 的运行时注册、独立校准/推荐、输入校验与回退逻辑，
以及现有 WindDesk 1.5 网页接入层 `deploy/winddesk/atlas.js` / `atlas.css`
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
            "WindDesk-Tauri-OriginalStyle-win-x64-EnergyFix": ("WindDesk-Tauri-OriginalStyle", {
                "启动 WindDesk 增强版.cmd": b'@echo off\r\ncd /d "%~dp0"\r\nset WINDDESK_PROFILE=history\r\nstart "" "%~dp0WindDesk-Champion-Tauri.exe"\r\n',
                "启动 WindDesk 增强版（本机工作区）.cmd": b'@echo off\r\ncd /d "%~dp0"\r\nset WINDDESK_PROFILE=workspace\r\nstart "" "%~dp0WindDesk-Champion-Tauri.exe"\r\n',
                "使用说明.txt": ("""风迹 WindDesk 1.5 增强版 · 原版风格 Tauri 2 包（Models / EnergyFix）
复用原版 WindDesk 1.5 浅色蓝白界面、原始左侧导航、综合驾驶舱、机组概览、功率预测和原有暗色主题，仅在综合驾驶舱/功率预测原位补紧凑的算法选择、可信度、推荐与输入就绪说明；可携带推理电量按后端显式步长计算（V7 每点 10 分钟/1/6 h、日前/中期小时均值 1 h，未知步长显示 —），中期提前日不再误标为分钟；原生 WindDesk 15 分钟预测仍按 0.25 h。
同包含内嵌 CPython 的原版 sidecar 与 WebView2Loader.dll；双击 WindDesk-Champion-Tauri.exe 或“启动 WindDesk 增强版.cmd”无需开发环境，自动启动同目录 WindDesk-Champion.exe 并在退出时结束。
“启动 WindDesk 增强版.cmd”默认进入独立历史示例库（演示脱敏）；“启动 WindDesk 增强版（本机工作区）.cmd”使用本机工作区模式（不注入演示种子，按本机实际工作区显示）。
需要 Windows 10/11 x64 + WebView2 Runtime；Linux 交叉构建 PE GUI 已校验，未 Windows 真机验收、未签名。
""" + CANDIDATE_NOTE).encode("utf-8-sig"),
            }),
            "WindDesk-Tauri-WebStyle-win-x64-EnergyFix": ("WindDesk-Tauri-WebStyle", {
                "启动 WindDesk 网页风格版.cmd": b'@echo off\r\ncd /d "%~dp0"\r\nset WINDDESK_UI=atlas\r\nset WINDDESK_PROFILE=history\r\nstart "" "%~dp0WindDesk-Champion-Tauri.exe"\r\n',
                "启动 WindDesk 网页风格版（本机工作区）.cmd": b'@echo off\r\ncd /d "%~dp0"\r\nset WINDDESK_UI=atlas\r\nset WINDDESK_PROFILE=workspace\r\nstart "" "%~dp0WindDesk-Champion-Tauri.exe"\r\n',
                "ui_mode_atlas": b"web-atlas-style\n",
                "使用说明.txt": ("""风迹 WindDesk 1.5 增强版 · 网页版全功能黑航电 Tauri 2 包（Cockpit / Models / EnergyFix）
与原版风格包共用同一 Tauri 后端/sidecar/模型/数据口径/权限/批次；入口 /atlas.html 在风迹黑色航电视觉中完整提供原版增强版功能：综合驾驶舱、功率预测、批次对比、自动运行、广西考核、双目标验证、整月验证、模型评估、风机/数据/模型管理、系统设置、备份恢复、使用说明与冠军模型面板（V7/V38/V33、可信度/推荐、可携带推理）。
顶栏“航电三栏主视图”进入 /atlas-cockpit.html：恢复原风迹航电三栏预测主视图（日前/超短期/中期七日、验证回放与提前量控制、三栏仪表、验证回放风速/误差热力图、V7/V38/V33 可携带推理曲线及不同提前量复用），与 12 个完整模块同属黑色航电视图并可互相切换，不跳回蓝白界面。
两版及三栏主视图统一按后端显式步长计算电量：V7 固定/模拟单次起报每点 10 分钟（1/6 h，与提前量无关，默认 60 分钟 144 点约 305.5 MWh、模拟实时 24 步约 56.3 MWh）；日前/中期小时均值每点 1 h；原生 WindDesk 15 分钟预测保持 0.25 h；缺失/未知步长显示 — 而不按 0.25 h 误报；中期提前量按 D+1～D+7 日单位显示，不再标注为分钟。
所有功能均在当前黑色航电视图原位提供，不依赖跳回原版蓝白界面，也无重复算法或数据副本；Cockpit 包含全部已输出提前量选择与复用、模拟单次起报 24 步、导出时验证最大差标注，以及延迟请求/跨任务隔离、脏节点脱敏和 sidecar 有界启动清理修复；原版独立风格包及旧包保留不覆盖。两包共用同一内核但使用独立启动入口；同一时间只启动一个版本可避免历史库/工作区写入竞争。
“启动 WindDesk 网页风格版.cmd”默认独立历史示例库（演示脱敏）；带“（本机工作区）”的启动脚本使用本机工作区模式（不注入演示种子）。
需要 Windows 10/11 x64 + WebView2 Runtime；Linux 交叉构建 PE GUI 已校验，未 Windows 真机验收、未签名。
""" + CANDIDATE_NOTE).encode("utf-8-sig"),
            }),
        }
        outputs = {}
        for filename, (prefix, extra) in variants.items():
            if only == "webstyle" and not filename.startswith("WindDesk-Tauri-WebStyle"):
                continue
            if only == "originalstyle" and not filename.startswith("WindDesk-Tauri-OriginalStyle"):
                continue
            files = dict(common); files.update(extra); files["SOURCE_COMMIT"] = (commit + "\n").encode()
            files.update(candidate_models)
            outputs[prefix] = write_zip(out / (filename + ".zip"), prefix, files,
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
    parser.add_argument("--only", choices=("all", "tauri", "webstyle", "originalstyle"), default="all",
                        help="tauri: write only both new Tauri model zips; keeps existing packages untouched")
    args = parser.parse_args()
    result = build(args)
    report = args.build_root / "package-report.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

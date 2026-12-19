"""Assemble Wind Atlas desktop packages for internal trial and source delivery.

Binaries and model JSON are supplied explicitly; private SCADA data and site
databases are never copied into any archive.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

PRIVATE_MARKERS = (b"/" + b"home/", b"/" + b"Users/", b"/" + b"mnt/", b"C:\\" + b"Users\\")
STAMP = (2026, 12, 19, 0, 0, 0)


def zip_bytes(archive: ZipFile, name: str, data: bytes, mode: int = 0o644):
    info = ZipInfo(name, date_time=STAMP)
    info.create_system = 3
    info.external_attr = (0o100000 | mode) << 16
    info.compress_type = ZIP_DEFLATED
    archive.writestr(info, data, compresslevel=9)


def checksum_manifest(files: dict[str, bytes]) -> bytes:
    return "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode()


def assert_safe(files: dict[str, bytes]):
    for name, data in files.items():
        if any(marker in data for marker in PRIVATE_MARKERS):
            raise ValueError(f"Private absolute path marker found in {name}")
        if name.endswith((".csv", ".sqlite", ".sqlite3", ".db", ".joblib", ".pkl")):
            raise ValueError(f"Unexpected private data file in package: {name}")


def write_package(destination: Path, prefix: str, files: dict[str, bytes], modes=None):
    modes = modes or {}
    content = dict(files)
    content["SHA256SUMS"] = checksum_manifest(content)
    assert_safe(content)
    with ZipFile(destination / f"{prefix}.zip", "w") as archive:
        for name, data in sorted(content.items()):
            zip_bytes(archive, f"{prefix}/{name}", data, modes.get(name, 0o644))
    with ZipFile(destination / f"{prefix}.zip") as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Corrupt archive: {prefix}.zip")
    digest = sha256((destination / f"{prefix}.zip").read_bytes()).hexdigest()
    print(f"{destination / (prefix + '.zip')}  {(destination / (prefix + '.zip')).stat().st_size}  {digest}")


def common_text(platform: str, extra: str = "") -> bytes:
    return f"""风迹 Wind Atlas · {platform} 内部联调包
含本地研究模型 models.json，请仅限内部使用；包内不含真实 SCADA 或原始站点数据库。

启动：{extra}
程序会启动只监听 127.0.0.1 的本地控制台并打开浏览器。数据默认保存在用户目录 WindAtlas
（Windows 为 %LOCALAPPDATA%\\WindAtlas，也可用环境变量 WIND_ATLAS_HOME 指定）。
控制台页面按“超短期 / 日前 / 七日中期”展示；右下角“退出程序”可关闭本地服务。
命令行：wind-atlas --help；--once 立即下载并保存八天气象快照；--week/--ultra 可离线计算样例。

模型口径：从训练集（不含验证/测试标签）导出的本地轻量研究模型——超短期 24×60 棵十分钟滞后树，
日前/中期为逐提前日的风速梯度树与样条曲线。不是历史回放中的 V7 / V33 融合模型，也不用于正式考核。
气象：运行期间自动从 Open-Meteo GFS Global 获取 8 天滚动预报，每 6 小时检查，失败 15 分钟后重试，
断网/失败时保留旧快照并标记过期；页面不显示站点与坐标。滚动试算没有 18Z 固定批次证明，受服务商
非商用条款约束，不替代 WindDesk 原有严格 GFS 18Z request.json 站点采集流程。
超短期自动跟随用户目录 WindAtlas/scada.csv（北京时间、十机总功率两列，连续 10 分钟）；也可页面导入
CSV，超过 30 分钟未更新会暂停自动滚动。仅研究试算，未计入实时调度限电。
""".encode()


def source_files(root: Path) -> dict[str, bytes]:
    names = [
        "src/windpower/fleet/desktop/Cargo.toml",
        "src/windpower/fleet/desktop/Cargo.lock",
        "src/windpower/fleet/desktop/src/main.rs",
        "src/windpower/fleet/desktop/src/model.rs",
        "src/windpower/fleet/desktop/index.html",
        "src/windpower/fleet/desktop_models.py",
        "scripts/check_winddesk_desktop.py",
        "scripts/package_winddesk_desktop.py",
        "tests/test_winddesk_desktop.py",
    ]
    files = {name: (root / name).read_bytes() for name in names}
    files["README.md"] = """# Wind Atlas source package

This is the Rust desktop client and its training/export helpers. Build inside a
checkout of the wind-power-forecasting repository after copying these paths back:

1. Build the Rust binary (requires Rust and the cached crates or network):
   `cd src/windpower/fleet/desktop && cargo build --release --locked`
2. Place `models.json` next to the binary (the model is not included here).
   Train-only export from the project checkout:
   `uv run python -m windpower.fleet.desktop_models runs/models.json`
3. Run tests: `cargo test --offline --locked` and `uv run pytest -q`.
4. Check Rust output against the repository Python inference API:
   `uv run python scripts/check_winddesk_desktop.py --binary <path>/wind-atlas --models <path>/models.json --forecast <forecast.json> --ultra <scada.csv>`
5. Package binaries and models with `scripts/package_winddesk_desktop.py`.

The desktop client computes only local research forecasts. It reads only the
provided model JSON and public Open-Meteo GFS Global rolling forecasts; it does
not contain private SCADA data, site databases, or formal assessment metrics.
""".encode()
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--linux-x64", type=Path)
    parser.add_argument("--linux-arm64", type=Path)
    parser.add_argument("--windows-x64", type=Path)
    parser.add_argument("--macos-x64", type=Path)
    parser.add_argument("--macos-arm64", type=Path)
    parser.add_argument("--lipo", default=shutil.which("llvm-lipo"))
    parser.add_argument("--output", type=Path,
                        default=Path("周进展/2026-W51（12-14～12-20）/归档/本地交付"))
    parser.add_argument("--commit", default=None)
    parser.add_argument("--source-only", action="store_true")
    args = parser.parse_args()
    root = Path(".").resolve()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    commit = (args.commit or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True)).strip()
    assert len(commit) == 40 and all(c in "0123456789abcdef" for c in commit)

    if not args.source_only:
        if args.models is None:
            parser.error("--models is required unless --source-only is used")
        model_bytes = args.models.read_bytes()
        bundle = json.loads(model_bytes)
        if not all(key in bundle for key in ("day", "ultra", "medium")):
            raise ValueError("Unexpected models.json structure")
        binary_targets = {
            "linux-x64": args.linux_x64,
            "linux-arm64": args.linux_arm64,
            "windows-x64": args.windows_x64,
        }
        for name, path in binary_targets.items():
            if path is None:
                continue
            binary = path.read_bytes()
            if name.startswith("windows"):
                exe_name, launcher_name, launcher = "wind-atlas.exe", "启动 Wind Atlas.cmd", (
                    b'@echo off\r\ncd /d "%~dp0"\r\nwind-atlas.exe %*\r\nif errorlevel 1 pause\r\n')
                launcher_mode = 0o644
            else:
                exe_name, launcher_name, launcher = "wind-atlas", "启动 Wind Atlas.sh", (
                    b'#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\nexec ./wind-atlas "$@"\n')
                launcher_mode = 0o755
            files = {
                exe_name: binary,
                "models.json": model_bytes,
                launcher_name: launcher,
                "使用说明.txt": common_text(
                    name, "双击启动脚本，或在命令行运行 wind-atlas.exe"
                    if name.startswith("windows") else "双击启动脚本，或在终端运行 ./wind-atlas"),
                "SOURCE_COMMIT": (commit + "\n").encode(),
            }
            if name.startswith("windows"):
                files["使用说明.txt"] = files["使用说明.txt"].decode().encode("utf-8-sig")
            write_package(output, f"WindAtlas-{name}", files,
                          {exe_name: 0o755, launcher_name: launcher_mode})

        mac_x64, mac_arm64 = args.macos_x64, args.macos_arm64
        if mac_x64 and mac_arm64:
            if not args.lipo:
                raise ValueError("llvm-lipo is required for the universal macOS app")
            with tempfile.TemporaryDirectory(prefix="windatlas-lipo-") as tmp:
                universal = Path(tmp) / "wind-atlas"
                subprocess.run([args.lipo, "-create", str(mac_x64), str(mac_arm64),
                                "-output", str(universal)], check=True)
                binary = universal.read_bytes()
        elif mac_x64 or mac_arm64:
            binary = (mac_x64 or mac_arm64).read_bytes()
        else:
            binary = None
        if binary is not None:
            variant = "macos-universal" if (mac_x64 and mac_arm64) else (
                "macos-x64" if mac_arm64 is None else "macos-arm64")
            plist = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
 "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>wind-atlas</string>
<key>CFBundleIdentifier</key><string>cn.windpower.windatlas</string>
<key>CFBundleName</key><string>Wind Atlas</string>
<key>CFBundleDisplayName</key><string>风迹 Wind Atlas</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>0.1.0</string>
<key>CFBundleVersion</key><string>1</string>
<key>LSMinimumSystemVersion</key><string>10.12</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
""".encode()
            app = "WindAtlas.app/Contents"
            files = {
                f"{app}/Info.plist": plist,
                f"{app}/PkgInfo": b"APPL????",
                f"{app}/MacOS/wind-atlas": binary,
                f"{app}/Resources/models.json": model_bytes,
                "使用说明.txt": common_text(
                    variant, "双击 WindAtlas.app；命令行见 WindAtlas.app/Contents/MacOS/wind-atlas --help"),
                "SOURCE_COMMIT": (commit + "\n").encode(),
            }
            write_package(output, f"WindAtlas-{variant}", files,
                          {f"{app}/MacOS/wind-atlas": 0o755})

    source = source_files(root)
    source["SOURCE_COMMIT"] = (commit + "\n").encode()
    write_package(output, "WindAtlas-source", source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

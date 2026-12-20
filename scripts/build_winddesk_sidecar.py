"""One-click sidecar materializer from the verified WindDesk-Champion compatible EXE.

The compatible EXE embeds a payload ZIP (CPython 3.14 runtime, server.py, web,
atlas, models, portable runtime and demo seed).  This script extracts that
payload into a sidecar directory for inspection or Tauri development without
touching the user's WindDesk workspace.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import struct
from pathlib import Path
from zipfile import ZipFile


def embedded_payload(exe_path: Path) -> ZipFile:
    data = exe_path.read_bytes()
    end = data.rfind(b"PK\x05\x06")
    if end < 0:
        raise ValueError("EXE 未包含内嵌 payload ZIP")
    stop = end + 22 + struct.unpack_from("<H", data, end + 20)[0]
    payload = ZipFile(io.BytesIO(data[:stop]))
    if payload.testzip() is not None:
        raise ValueError("内嵌 payload ZIP 校验失败")
    return payload


def materialize(exe: Path, output: Path, *, clean: bool = False) -> dict:
    if clean and output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    payload = embedded_payload(exe)
    names = payload.namelist()
    for name in names:
        if name.endswith("/"):
            continue
        target = (output / name).resolve()
        if not target.is_relative_to(output.resolve()):
            raise ValueError(f"非法内部路径: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload.read(name))
    shutil.copyfile(exe, output / "winddesk-sidecar.exe")
    (output / "启动本地服务.cmd").write_bytes(
        b'@echo off\r\ncd /d "%~dp0"\r\nwinddesk-sidecar.exe --demo --no-browser --port 0\r\n')
    (output / "SIDECAR_MANIFEST.json").write_text(json.dumps({
        "format": "WindDesk embedded payload extraction",
        "source_exe_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
        "entries": len(names),
        "contains": ["python314.dll", "python314._pth", "Lib", "DLLs", "server.py", "web", "atlas", "models",
                     "portable/ultra_short"],
        "test_unlocked": False,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    required = ["server.py", "web/index.html", "web/atlas.html", "web/atlas-cockpit.html",
                "models/ultra.wdmodel", "models/day.wdmodel",
                "atlas/winddesk_extension.py", "atlas/champion_portable.py",
                "portable/ultra_short/weights.npz"]
    missing = [name for name in required if not (output / name).is_file()]
    if missing:
        raise ValueError(f"sidecar 缺少必要文件: {missing}")
    return {"output": str(output.resolve()), "entries": len(names), "bytes": sum(p.stat().st_size for p in output.rglob("*") if p.is_file())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path,
                        default=Path("周进展/2026-W51（12-14～12-20）/归档/本地交付/WindDesk-Champion-compat-win-x64.zip"))
    parser.add_argument("--output", type=Path, default=Path("runs/winddesk15/champion_sidecar"))
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    exe = args.exe
    if exe.suffix.lower() == ".zip":
        from zipfile import ZipFile as Z
        with Z(exe) as archive:
            member = next(name for name in archive.namelist() if name.endswith("WindDesk-Champion.exe"))
            extracted = args.output.parent / (args.output.name + "-source.exe")
            extracted.parent.mkdir(parents=True, exist_ok=True)
            extracted.write_bytes(archive.read(member))
            exe = extracted
    result = materialize(exe, args.output, clean=args.clean)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

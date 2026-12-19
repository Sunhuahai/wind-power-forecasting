"""Generate a private WindDesk copy from a restored 1.5 source tree, never edit the original."""
import argparse
from datetime import date
import io
import json
from pathlib import Path
import shutil
import struct
import tempfile
from zipfile import ZipFile

from windpower.fleet import dashboard, dashboard_forecast, dashboard_insights, weather_delivery


def restore(source_zip, windows_zip, root):
    """Recover omitted resources only from the matching user-provided Windows release."""
    with ZipFile(source_zip) as source:
        for entry in source.namelist():
            if "/WindDesk-Flagship/" not in entry or entry.endswith("/"):
                continue
            name = entry.split("/WindDesk-Flagship/", 1)[1]
            path = root / name
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("Invalid source path")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(source.read(entry))
    with ZipFile(windows_zip) as windows:
        exe = windows.read("WindDesk-1.5/WindDesk.exe")
    end = exe.rfind(b"PK\x05\x06")
    if end < 0:
        raise ValueError("Expected WindDesk embedded payload")
    stop = end + 22 + struct.unpack_from("<H", exe, end+20)[0]
    with ZipFile(io.BytesIO(exe[:stop])) as resources:
        for name in resources.namelist():
            if name.startswith(("web/", "models/")) or name in {
                    "report.xlsx", "demo12.seed", "bias.csv", "calibration.json"}:
                path = root / name
                if not path.resolve().is_relative_to(root.resolve()):
                    raise ValueError("Invalid resource path")
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(resources.read(name))
        for path in [*root.glob("*.py"), *(root/"web").glob("*.*")]:
            name = path.relative_to(root).as_posix()
            if path.read_bytes().replace(b"\r\n", b"\n") != resources.read(name).replace(b"\r\n", b"\n"):
                raise ValueError(f"Source does not match release: {name}")


def replace(path, before, after):
    text = path.read_text(encoding="utf-8")
    if text.count(before) != 1:
        raise ValueError(f"Unexpected WindDesk version: {path.name}, {before}")
    path.write_text(text.replace(before, after), encoding="utf-8")


def build(source, dest, desktop_dir=None):
    if dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("Output must be separate from original")
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns("__pycache__", "WindDesk*", "*.log", "*.sqlite3*"))
    root = dest / "atlas"
    root.mkdir()
    (root / "__init__.py").touch()
    for name in ("confidence.py", "wind_inference.py", "forecast_advice.py", "winddesk_extension.py"):
        shutil.copyfile(Path("src/windpower/fleet") / name, root / name)

    def save(name, value):
        (root / name).write_text(json.dumps(value, allow_nan=False, separators=(",", ":")), encoding="utf-8")

    summary = json.loads(Path("runs/nwp_sync/latest.json").read_bytes())
    request = weather_delivery.gfs_request(summary, date.fromisoformat(summary["primary_target"]))
    if not request:
        raise ValueError("No verified GFS input available for the bundled example")
    model, cfg, _, _ = dashboard_forecast.build_model()
    save("model.json", model)
    save("request.json", request)
    save("reference.json", dashboard_insights.reference_days(model, cfg))
    for task in dashboard.RUNS:
        save(task+".json", dashboard.replay(Path("runs"), task))

    if desktop_dir is not None:
        desktop_dir = Path(desktop_dir)
        if not all((desktop_dir / name).is_file() for name in ("wind-atlas.exe", "models.json")):
            raise ValueError("Desktop bundle must contain wind-atlas.exe and models.json")
        shutil.copytree(desktop_dir, root / "desktop",
                        ignore=shutil.ignore_patterns("__pycache__", "*.log"))

    for name in ("atlas.js", "atlas.css"):
        shutil.copyfile(Path("deploy/winddesk") / name, dest / "web" / name)
    try:
        from windpower.fleet import champion_runtime
        payload = champion_runtime.status_payload()
        catalog = json.dumps({
            "models": payload["models"], "inputs": payload["inputs"],
            "recommendations": payload["recommendations"], "scope": payload["scope"],
            "test_unlocked": False,
        }, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        (root / "champion_catalog.json").write_text(catalog, encoding="utf-8")
    except Exception:
        # The source build can still be produced on a machine without local archives;
        # the package sidecar will report the missing runtime and fall back honestly.
        pass
    server = dest / "server.py"
    replace(server, "import reports", "import reports\nfrom atlas import winddesk_extension")
    replace(server, "'dashboard','forecast','analysis'", "'dashboard','forecast','atlas','analysis'")
    replace(server, "('/api/ingest','/api/features'", "('/api/atlas','/api/ingest','/api/features'")
    replace(server, "if self.path=='/api/register' else 1024",
            "if self.path=='/api/register' else 32768 if self.path=='/api/atlas' else 1024")
    replace(server, "if self.path=='/api/features':",
            "if self.path=='/api/atlas':\n                            return self.reply("
            "winddesk_extension.dispatch(ROOT/'atlas', DB.parent, params))\n"
            "                        if self.path=='/api/features':")
    # Independent databases so the original application remains usable side by side.
    replace(server, "/ 'WindDesk' /", "/ 'WindDesk-Atlas' /")
    replace(server, "'WindDesk-History-1.5'/DB.name", "'WindDesk-Atlas-History'/DB.name")
    replace(server, "=='WindDesk-History-1.5'", "=='WindDesk-Atlas-History'")
    index = dest / "web/index.html"
    replace(index, "</head>", '<link rel="stylesheet" href="atlas.css"></head>')
    replace(index, '<div id="workspace">', '<section id="atlas" hidden></section><div id="workspace">')
    replace(index, '<script src="app.js">', '<script src="atlas.js"></script><script src="app.js">')
    replace(index, '<button id="newRun">', '<button id="atlasQuick">风迹日前</button><button id="newRun">')
    replace(index, '<button id="analyse"', '<button id="atlasForecast">风迹算法</button><button id="analyse"')
    app = dest / "web/app.js"
    replace(app, "const pages={", "const pages={\n atlas:['风迹算法','M2 18h20 M3 14l5-6 4 4 7-9'],")
    replace(app, "if(k==='stage15')validation15()", "$('atlas').hidden=k!=='atlas'\n"
            " if(k==='atlas')window.windAtlas()\n if(k==='stage15')validation15()")
    # The native packager reads the seed under build/ and expects a sample directory.
    (dest / "build").mkdir(exist_ok=True)
    shutil.copyfile(dest / "demo12.seed", dest / "build/demo12.seed")
    (dest / "示例数据").mkdir(exist_ok=True)
    replace(dest / "tests/build_exe.py", "*tree(root/'models')", "*tree(root/'atlas'),*tree(root/'models')")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--windows-zip", type=Path, help="When supplied, source is the source ZIP")
    parser.add_argument("--desktop-dir", type=Path,
                        help="Optional Windows Wind Atlas bundle (wind-atlas.exe + models.json)")
    args = parser.parse_args()
    if args.windows_zip:
        with tempfile.TemporaryDirectory() as tmp:
            restore(args.source, args.windows_zip, Path(tmp))
            build(Path(tmp), args.destination, args.desktop_dir)
    else:
        build(args.source, args.destination, args.desktop_dir)

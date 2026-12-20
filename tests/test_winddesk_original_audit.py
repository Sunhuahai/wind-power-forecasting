"""Regression tests for newly found issues in the original WindDesk 1.5 backend."""
from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import sqlite3
import struct
import sys
import threading
import types
from contextlib import closing
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "deploy/winddesk/backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import automation  # noqa: E402
import features  # noqa: E402
import ingest  # noqa: E402
import predictor  # noqa: E402
import recovery  # noqa: E402
import runs  # noqa: E402


def _valid_workspace(path: Path) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(
            """
            CREATE TABLE obs(unit TEXT,stamp TEXT,p_real REAL,bad INTEGER,PRIMARY KEY(unit,stamp)) WITHOUT ROWID;
            CREATE TABLE wx(issue TEXT,valid TEXT,PRIMARY KEY(issue,valid)) WITHOUT ROWID;
            CREATE TABLE intake(digest TEXT PRIMARY KEY);
            CREATE TABLE packages(hash TEXT PRIMARY KEY,task TEXT NOT NULL,version TEXT NOT NULL,
              builtin INTEGER NOT NULL,body BLOB NOT NULL,UNIQUE(task,version));
            CREATE TABLE defaults(task TEXT PRIMARY KEY,hash TEXT NOT NULL REFERENCES packages);
            CREATE TABLE forecasts(id INTEGER PRIMARY KEY);
            CREATE TABLE settings(id INTEGER PRIMARY KEY,prefs TEXT NOT NULL);
            CREATE TABLE turbines(id TEXT PRIMARY KEY,rated_kw INTEGER NOT NULL);
            INSERT INTO packages VALUES('u','ultra','XGB-B',1,X'7b7d');
            INSERT INTO packages VALUES('d','day','ET-1',1,X'7d');
            INSERT INTO defaults VALUES('ultra','u'),('day','d');
            INSERT INTO settings VALUES(1,'{"theme":"light"}');
            """
        )


def test_recovery_failed_begin_releases_lock_and_does_not_leave_running_marker(tmp_path, monkeypatch):
    fake = types.SimpleNamespace(
        LK_NBLCK=fcntl.LOCK_EX | fcntl.LOCK_NB,
        locking=lambda fd, mode, n: fcntl.lockf(fd, mode, n),
    )
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    db = tmp_path / "workspace.sqlite3"
    db.write_bytes(b"not-a-sqlite-database")
    safety = recovery.Safety(db)
    with pytest.raises(RuntimeError, match="没有可用备份"):
        safety.begin()
    assert not (tmp_path / "running").exists()
    assert safety.lock.closed

    db.unlink()
    _valid_workspace(db)
    second = recovery.Safety(db)
    second.begin()
    try:
        assert (tmp_path / "running").exists()
        assert all("上次未正常退出" not in item for item in second.notice)
    finally:
        second.finish()
    assert not (tmp_path / "running").exists()
    assert second.lock.closed


def test_recovery_valid_begin_keeps_prior_unclean_exit_notice(tmp_path, monkeypatch):
    fake = types.SimpleNamespace(
        LK_NBLCK=fcntl.LOCK_EX | fcntl.LOCK_NB,
        locking=lambda fd, mode, n: fcntl.lockf(fd, mode, n),
    )
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    db = tmp_path / "workspace.sqlite3"
    _valid_workspace(db)
    (tmp_path / "running").write_text("1234")
    safety = recovery.Safety(db)
    safety.begin()
    try:
        assert any("上次未正常退出" in item for item in safety.notice)
    finally:
        safety.finish()


def test_automation_error_is_persisted_with_lock_and_state_reload_resets_scan(tmp_path):
    db_path = tmp_path / "workspace.sqlite3"
    worker = automation.Worker(db_path, threading.RLock(), False)
    worker.s["enabled"] = True
    worker.seen = {"old.csv": "stale"}
    worker.lastScan = 12345
    worker._record_error(RuntimeError("boom"))
    with closing(sqlite3.connect(db_path)) as db:
        row = db.execute("SELECT state FROM automation WHERE id=1").fetchone()
    assert row is not None
    state = json.loads(row[0])
    assert "调度异常" in state["alarm"]
    assert state["events"][0]["error"] is True
    with closing(sqlite3.connect(db_path)) as db:
        worker.load(db)
    assert worker.seen == {}
    assert worker.lastScan == 0


def test_observations_ignore_rows_flagged_bad():
    db = sqlite3.connect(":memory:")
    ingest.init(db)
    for stamp, power in (("2024-10-01 00:00", 1000.0), ("2024-10-01 00:10", 2000.0), ("2024-10-01 00:20", 3000.0)):
        db.execute(
            "INSERT INTO obs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("F01", stamp, power, 8.0, 10.0, 100.0, 5.0, 5.0, 5.0, 1.0, 0.0, 0.0, 0),
        )
    db.commit()
    ok = runs.observations(db, "day", ["2024-10-01 00:00"])["F01"][0]
    assert ok is not None and abs(ok - 1.3333333333) < 1e-6
    db.execute("UPDATE obs SET bad=1")
    db.commit()
    assert runs.observations(db, "day", ["2024-10-01 00:00"])["F01"] == [None]
    db.execute("UPDATE obs SET bad=0")
    db.commit()
    assert runs.observations(db, "ultra", ["2024-10-01 00:00"])["F01"][0] is not None
    db.close()


def test_ingest_detects_gb18030_body_even_when_header_is_ascii():
    raw = (
        "issue_time_bj,valid_time_bj,lead_hour,u100,v100,t2m,sp,rh,note\n"
        "2024-10-01 00:00,2024-10-01 01:00,1,1,2,280,101000,60,气象备注\n"
    ).encode("gb18030")
    table, frame, report = ingest.normalise(raw)
    assert table == "wx"
    assert len(frame) == 1
    assert report["cycles"] == 1
    assert report["source"] == "GFS"


def _leaf_model():
    code = base64.b64encode(b"\x01\x00" + struct.pack("<hhf", -1, 0, 1.0)).decode("ascii")
    return [0.0, code]


def _synthetic_models(directory: Path) -> None:
    (directory / "models").mkdir(parents=True)
    ultra_leaf = _leaf_model()
    ultra_base = {k: [ultra_leaf] * 16 for k in [*predictor.UNITS, "cluster"]}
    day_base = {k: [1.0] for k in predictor.UNITS}
    packs = {
        "ultra.wdmodel": predictor.package("ultra", "XGB-B", ultra_base),
        "day.wdmodel": predictor.package("day", "ET-1", day_base),
    }
    for task, base_models, fusion in (
        ("ultra", ultra_base, {"bias": [0, 1, 0, 0], "curve": [0.0] * 21, "weights": [0.5, 0.3, 0.2]}),
        ("ultra", ultra_base, {"r5": [0.9, 1.1, 0.05]}),
        ("day", day_base, {"bias": [0, 1, 0, 0], "curve": [0.0] * 21, "weights": [0.5, 0.3, 0.2]}),
        ("day", day_base, {"r5": [0.9, 1.1]}),
    ):
        suffix = "14" if "bias" in fusion else "15"
        rev = "R4" if suffix == "14" else "R5"
        full = predictor.package(task, f"GX-{task}-{rev}", {**base_models, "fusion": fusion})
        packs[f"{task}{suffix}.wdmodel"] = {
            "format": "winddesk-model-delta-1",
            "base": f"{task}.wdmodel",
            "manifest": full["manifest"],
            "models": {"fusion": fusion},
            "sha256": full["sha256"],
        }
    for name, obj in packs.items():
        (directory / "models" / name).write_bytes(
            json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()
        )


def test_delta_builtin_models_reconstruct_exact_pack_and_cache(tmp_path, monkeypatch):
    _synthetic_models(tmp_path)
    monkeypatch.setattr(runs, "ROOT", tmp_path)
    runs._MODEL_CACHE.clear()
    db = sqlite3.connect(":memory:")
    runs.init(db)
    packages = runs.catalogue(db)
    assert len(packages) == 6
    by_version = {p["version"]: p for p in packages}
    assert {p["task"]: p["version"] for p in packages if p["active"]} == {"ultra": "XGB-B", "day": "ET-1"}
    raw_body = db.execute("SELECT body FROM packages WHERE version='GX-ultra-R4'").fetchone()[0]
    stored = json.loads(raw_body)
    assert stored["format"] == "winddesk-package-delta-1" and len(raw_body) < 2000
    original = json.loads((tmp_path / "models/ultra14.wdmodel").read_bytes())
    reconstructed = runs.read_pack(db, by_version["GX-ultra-R4"]["hash"])
    assert reconstructed["manifest"] == original["manifest"]
    assert reconstructed["models"]["fusion"] == original["models"]["fusion"]
    assert reconstructable_digest(reconstructed) == original["sha256"]
    key = by_version["GX-ultra-R4"]["hash"]
    first = runs.load_model(db, key)
    second = runs.load_model(db, key)
    assert first is second and first.meta["version"] == "GX-ultra-R4"
    with pytest.raises(ValueError, match="所选模型不适用于此任务"):
        runs.features_for(db, "day", "2024-10-01", key)

    tampered = dict(stored)
    tampered["models"] = {"fusion": {"r5": [0.9, 1.1, 0.06]}}
    db.execute("UPDATE packages SET body=? WHERE version='GX-ultra-R4'",
               (json.dumps(tampered).encode(),))
    db.commit()
    with pytest.raises(ValueError, match="登记摘要异常"):
        runs.read_pack(db, key)
    db.close()


def reconstructable_digest(pack: dict) -> str:
    body = dict(manifest=pack["manifest"], models=pack["models"])
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(canonical).hexdigest()


def test_fixed_source_contracts_for_paths_and_generated_model_assets():
    server = (ROOT / "deploy/winddesk/server.py").read_text(encoding="utf-8")
    assert "MODEL_SCRIPTS" in server and "'/ultra-model.js'" in server and "'/day-model.js'" in server
    assert "runs.features_for(db,params['task'],params['when'],params.get('hash'))" in server
    assert "with UPLOAD:\n                return self.reply(write_ui_preference(params))" in server
    assert "self.start('application/json',len(data),'no-store')" in server
    assert "cache:'no-store'" in (ROOT / "deploy/winddesk/ui-original/records.js").read_text(encoding="utf-8")
    import_js = (ROOT / "deploy/winddesk/ui-original/import.js").read_text(encoding="utf-8")
    assert "...(active?{hash:active.hash}:{})" in import_js
    assert "createRun(task,when,input_hash,active?.hash||'')" in import_js
    records = (ROOT / "deploy/winddesk/ui-original/records.js").read_text(encoding="utf-8")
    assert "previewHash" in records and "engineAPI('features'" in records
    atlas = (ROOT / "deploy/winddesk/ui-atlas/atlas.html").read_text(encoding="utf-8")
    assert r"%LOCALAPPDATA%\WindDesk-Atlas\backups" in atlas
    demo = (ROOT / "deploy/winddesk/ui-original/demo.js").read_text(encoding="utf-8")
    assert r"%LOCALAPPDATA%\\WindDesk-Atlas-History\\backups" in demo
    manual = (ROOT / "deploy/winddesk/ui-original/manual.html").read_text(encoding="utf-8")
    assert "WindDesk-Atlas" in manual and "启动 WindDesk.cmd" in manual
    launcher = (ROOT / "deploy/winddesk/Launcher.cs").read_text(encoding="utf-8")
    assert 'Path.Combine(home,"WindDesk-Atlas","runtime-"' in launcher
    assert 'Path.Combine(home,"WindDesk","runtime-"' not in launcher
    cockpit = (ROOT / "deploy/winddesk/ui-atlas/atlas-cockpit-app.js").read_text(encoding="utf-8")
    shared = (ROOT / "deploy/winddesk/ui-shared/winddesk-shared.js").read_text(encoding="utf-8")
    assert "clockDate.nodeValue" in cockpit and "maskSubtree" in shared and "state.patterns" in shared
    assert "setTimeout(applyDemoMask" not in cockpit
    package_src = (ROOT / "src/windpower/fleet/winddesk_packaging.py").read_text(encoding="utf-8")
    assert "compact_builtin_models" in package_src and "WindDesk-Tauri-Unified-win-x64-Maintainable" in package_src


def test_atlas_grid_deidentification_preserves_inference_and_rejects_wrong_grid():
    from scripts import package_winddesk_champion as pkg
    from windpower.fleet import winddesk_extension

    sample_lat, sample_lon = 2475 / 100, 10975 / 100
    assert pkg.grid_token([sample_lat, sample_lon]) == winddesk_extension.grid_token([sample_lat, sample_lon])
    token = pkg.grid_token([sample_lat, sample_lon])
    assert token.startswith("grid-sha256:") and f"{sample_lat:.2f}" not in token and f"{sample_lon:.2f}" not in token

    # Coordinator-pair scanner catches array, spaced, reversed, and named lat/lon fields.
    for bad in (
        json.dumps({"grid": [sample_lat, sample_lon]}),
        json.dumps({"grid": [sample_lon, sample_lat]}),
        f"{sample_lat:.2f} , {sample_lon:.2f}",
        json.dumps({"lat": sample_lat}),
        json.dumps({"longitude": sample_lon}),
    ):
        with pytest.raises(ValueError, match="coordinate"):
            pkg.assert_no_coord_pair_leak("atlas/test.json", bad.encode("utf-8"))
    # Ordinary single numeric power/wind floats must not trigger false positives.
    pkg.assert_no_coord_pair_leak("web/data.js", json.dumps({"power_mw": [sample_lat, 12.3]}).encode("utf-8"))

    # Synthetic model + request + refs: identical output, wrong grid rejected.
    model = {
        "grid": [sample_lat, sample_lon],
        "cap_kw": 52160,
        "train_end": "2024-01-01",
        "trees": [[0, 10.0, 1000.0, 2000.0]],
        "spline": {"edges": [0.0, 20.0], "pieces": [[0.0, 1000.0, 500.0]], "linear": [0.0, 0.0, 0.0, 0.0]},
        "calibration": {
            "split_mw": 2.0,
            "all": {"days": 80, "hits": {"LightGBM": 50, "Spline": 46}},
            "groups": [
                {"days": 40, "hits": {"LightGBM": 30, "Spline": 28}},
                {"days": 40, "hits": {"LightGBM": 20, "Spline": 18}},
            ],
        },
    }
    request = {
        "station": "QK",
        "source": "GFS_18Z",
        "grid": [sample_lat, sample_lon],
        "target_day": "2024-12-20",
        "issued_at": "2024-12-19T02:00:00+08:00",
        "received_at": "2024-12-19T08:00:00+08:00",
        "hours": [
            {"valid_at": f"2024-12-20T{h:02d}:00:00+08:00", "u100": 5.0, "v100": 2.0}
            for h in range(24)
        ],
    }
    refs = []
    opaque_model = json.loads(pkg.deidentify_grid_json_bytes(json.dumps(model).encode("utf-8")))
    opaque_request = json.loads(pkg.deidentify_grid_json_bytes(json.dumps(request).encode("utf-8")))
    assert opaque_model["grid"] == token and opaque_request["grid"] == token

    ref_out = winddesk_extension.calculate(request, model, refs)
    opaque_out = winddesk_extension.calculate(opaque_request, opaque_model, refs)
    real_req_out = winddesk_extension.calculate(request, opaque_model, refs)
    assert opaque_out == ref_out
    assert real_req_out == ref_out

    for bad_grid in ([sample_lat + 0.25, sample_lon], "grid-sha256:000000000000000000000000", None):
        bad_req = dict(opaque_request, grid=bad_grid)
        with pytest.raises(ValueError, match="grid"):
            winddesk_extension.calculate(bad_req, opaque_model, refs)


def test_winddesk_sources_and_packaging_are_deidentified(tmp_path):
    import io
    from zipfile import ZipFile

    from scripts import package_winddesk_champion as pkg

    forbidden = "\u65d7\u5f00"
    forbidden_full = "\u65d7\u5f00\u98ce\u7535\u573a"
    for path in sorted((ROOT / "deploy/winddesk").rglob("*")):
        if not path.is_file():
            continue
        if path.suffix in {".py", ".js", ".mjs", ".cjs", ".css", ".html", ".md", ".txt", ".cs", ".json", ".svg", ".toml", ".rs"}:
            text = path.read_text(encoding="utf-8")
            assert forbidden not in text, f"Forbidden station token found in {path}"
    with pytest.raises(ValueError, match="Forbidden station identifier"):
        pkg.safe_bytes("web/test.js", f"const s = '{forbidden}';".encode("utf-8"))

    # No extension whitelist: .mjs, .bin, filenames, UTF-8/UTF-16LE/GB18030 must all fail.
    for enc in ("utf-8", "utf-16-le", "gb18030"):
        with pytest.raises(ValueError, match="Forbidden station identifier"):
            pkg.assert_no_station_leak("tests/reportdev/template.mjs", forbidden_full.encode(enc))
        with pytest.raises(ValueError, match="Forbidden station identifier"):
            pkg.assert_no_station_leak("data/blob.bin", forbidden.encode(enc))
    with pytest.raises(ValueError, match="filename"):
        pkg.assert_no_station_leak(f"docs/{forbidden}.bin", b"ok")

    # Nested ZIP / Office XML content must also be scanned and caught.
    nested_buf = io.BytesIO()
    with ZipFile(nested_buf, "w") as zf:
        zf.writestr("xl/worksheets/sheet1.xml", f"<x:v>{forbidden_full}功率预测报告</x:v>".encode("utf-8"))
    with pytest.raises(ValueError, match="Forbidden station identifier"):
        pkg.assert_no_station_leak("report.xlsx", nested_buf.getvalue())

    # Packaging overlay de-identifies lab.js and report.xlsx, and removes tests/ dev templates.
    stage = tmp_path / "stage"
    (stage / "web").mkdir(parents=True)
    (stage / "tests" / "reportdev").mkdir(parents=True)
    (stage / "tests" / "reportdev" / "template.mjs").write_text(forbidden_full, encoding="utf-8")
    lab = stage / "web/lab.js"
    lab.write_text(f"<p>{forbidden_full} · 固定历史样本</p>", encoding="utf-8")
    xlsx = stage / "report.xlsx"
    xlsx.write_bytes(nested_buf.getvalue())
    pkg.patch_original_web_deidentify(stage)
    assert not (stage / "tests").exists()
    assert forbidden not in lab.read_text(encoding="utf-8")
    assert "十机风电场" in lab.read_text(encoding="utf-8")
    pkg.assert_no_station_leak("report.xlsx", xlsx.read_bytes())
    with ZipFile(xlsx) as zf:
        sheet = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
        assert "十机风电场功率预测报告" in sheet


def test_ingest_error_message_deidentified_and_unit_matching_preserved():
    header = (
        "统计时间,设备名称,型号名称,平均网侧有功功率(kW),平均风速(m/s),"
        "平均叶轮转速瞬时值(rpm),平均发电机转速瞬时值(rpm),"
        "平均1#变桨桨距角(deg),平均2#变桨桨距角(deg),平均3#变桨桨距角(deg),"
        "风机正常运行时间(h),风机故障时间(h),风机维护时间(h)\n"
    )
    bad_csv = (header + "2024-10-01 00:00,F99,GW191/5270,1000,6,8,1000,0,0,0,0.1667,0,0\n").encode("utf-8")
    with pytest.raises(ValueError, match="十机风电场 10 台机组不匹配"):
        ingest.normalise(bad_csv)

    # Confirm valid unit names still pass unit matching.
    good_csv = (header + "2024-10-01 00:00,F01,GW191/5270,1000,6,8,1000,0,0,0,0.1667,0,0\n").encode("utf-8")
    table, frame, report = ingest.normalise(good_csv)
    assert table == "obs" and len(frame) == 1 and report["source"] == "F01"


def test_server_bounded_read_and_upload_budget_do_not_hold_lock():
    import ast
    import io
    import time

    source = (ROOT / "deploy/winddesk/server.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    # Extract only the pure helper definitions without importing Windows/atlas deps.
    ns = {"threading": threading, "time": time, "contextmanager": __import__("contextlib").contextmanager}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {
                    "MAX_INFLIGHT_UPLOAD_BYTES",
                    "UPLOAD_BUDGET_LOCK",
                    "INFLIGHT_UPLOAD_BYTES",
                    "UPLOAD_READ_CHUNK",
                }:
                    exec(compile(ast.Module([node], []), "server.py", "exec"), ns)
        elif isinstance(node, ast.FunctionDef) and node.name in {
            "reserve_upload_budget",
            "read_bounded_body",
        }:
            exec(compile(ast.Module([node], []), "server.py", "exec"), ns)

    read_bounded_body = ns["read_bounded_body"]
    reserve_upload_budget = ns["reserve_upload_budget"]
    assert read_bounded_body(io.BytesIO(b"abcdef"), 6, 10, deadline_seconds=5) == b"abcdef"
    with pytest.raises(ValueError, match="文件传输不完整"):
        read_bounded_body(io.BytesIO(b"abc"), 6, 10, deadline_seconds=5)
    with pytest.raises(ValueError, match="空文件或大小超限"):
        read_bounded_body(io.BytesIO(b"abc"), 11, 10, deadline_seconds=5)

    class SlowStream:
        def read(self, _n):
            time.sleep(0.05)
            return b"a"

    with pytest.raises(TimeoutError, match="上传超时"):
        read_bounded_body(SlowStream(), 10, 20, deadline_seconds=0.02)

    cap = ns["MAX_INFLIGHT_UPLOAD_BYTES"]
    with reserve_upload_budget(cap - 10):
        assert ns["INFLIGHT_UPLOAD_BYTES"] == cap - 10
        with pytest.raises(BufferError, match="内存上限"):
            with reserve_upload_budget(11):
                pass
    assert ns["INFLIGHT_UPLOAD_BYTES"] == 0

    # Static check: do_POST must not wrap self.post() inside UPLOAD lock, and
    # read_bounded_body() must occur before entering `with UPLOAD` in ingest route.
    assert "with UPLOAD:\n            if getattr(self.server,'stopping',False):\n                return self.send_error(503)\n            return self.post()" not in source
    ingest_pos = source.index("with reserve_upload_budget(size):")
    read_pos = source.index("data=read_bounded_body(self.rfile,size,max_size", ingest_pos)
    lock_pos = source.index("with UPLOAD, closing(sqlite3.connect(DB,timeout=30))", ingest_pos)
    assert read_pos < lock_pos


def test_topbar_switch_css_and_empty_states_and_pref_queue():
    unified = (ROOT / "deploy/winddesk/ui-atlas/unified.css").read_text(encoding="utf-8")
    screen = (ROOT / "deploy/winddesk/ui-atlas/screen.css").read_text(encoding="utf-8")
    full = (ROOT / "deploy/winddesk/ui-atlas/atlas-full.css").read_text(encoding="utf-8")
    assert ".tools .ui-switch button" in unified and "width: auto;" in unified and "white-space: nowrap;" in unified
    assert ".tools>button{" in screen and ".tools button{" not in screen
    assert ".tools > button {" in full and ".tools button {" not in full

    client = (ROOT / "deploy/winddesk/ui-atlas/winddesk-client.js").read_text(encoding="utf-8")
    assert "flushPreferenceQueue" in client and "prefQueue.pending" in client and "prefQueue.userInteracted" in client

    cockpit_bridge = (ROOT / "deploy/winddesk/ui-atlas/atlas-cockpit-bridge.js").read_text(encoding="utf-8")
    assert "flushPreferenceQueue" in cockpit_bridge

    safety = (ROOT / "deploy/winddesk/ui-original/safety.js").read_text(encoding="utf-8")
    assert "暂无备份" in safety and "pick.disabled=true" in safety
    imp = (ROOT / "deploy/winddesk/ui-original/import.js").read_text(encoding="utf-8")
    assert "尚未选择 CSV 文件" in imp


@pytest.mark.skipif(
    not (ROOT / "runs/winddesk15/original/demo12.seed").is_file()
    or not (ROOT / "runs/winddesk15/original/models/ultra14.wdmodel").is_file(),
    reason="local ignored original WindDesk fixtures not extracted",
)
def test_r4_extended_preview_hash_matches_execution_with_demo_fixture(tmp_path, monkeypatch):
    import shutil

    original = ROOT / "runs/winddesk15/original"
    monkeypatch.setattr(runs, "ROOT", original)
    monkeypatch.setattr(ingest, "ROOT", original)
    monkeypatch.setattr(features, "ROOT", original)
    runs._MODEL_CACHE.clear()
    features._COEF = None
    ingest.CAL = None
    db_path = tmp_path / "demo.sqlite3"
    shutil.copyfile(original / "demo12.seed", db_path)
    db = sqlite3.connect(db_path)
    runs.init(db)
    key = db.execute("SELECT hash FROM packages WHERE task='ultra' AND version='GX-ultra-R4'").fetchone()[0]
    preview = runs.features_for(db, "ultra", "2024-10-01 06:00", key)
    saved = runs.run(db, "ultra", "2024-10-01 06:00", key, expected=predictor.digest(preview["input"]))
    assert saved["id"] > 0
    db.close()

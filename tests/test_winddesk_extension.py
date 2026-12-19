from datetime import datetime, timedelta
import json

import pytest

from windpower.fleet import confidence, wind_inference, winddesk_extension as ext


def test_atlas_batches_check_cutoff_and_do_not_mutate_native_db(tmp_path):
    start = datetime(2026, 12, 20, tzinfo=wind_inference.BJ)
    target = start.date().isoformat()
    request = dict(station="QK", source="GFS_18Z", grid=[0, 1], target_day=target,
                   issued_at=(start-timedelta(hours=22)).isoformat(),
                   received_at=(start-timedelta(hours=16)).isoformat(),
                   hours=[dict(valid_at=(start+timedelta(hours=h)).isoformat(), u100=1, v100=0)
                          for h in range(24)])
    flags = dict.fromkeys(wind_inference.NAMES, True)
    model = dict(grid=request["grid"], train_end="2025-10-18", cap_kw=5000,
                 trees=[[0, 2, 1000, 2000]], calibration=confidence.calibrate([(0, flags)]*60),
                 spline=dict(edges=[0, 2], pieces=[[0, 0, 1000]], linear=[0]*4))
    for name, data in (("model", model), ("request", request), ("reference", [])):
        (tmp_path / f"{name}.json").write_text(json.dumps(data))

    def call(action, **args):
        return ext.dispatch(tmp_path, tmp_path, dict(action=action, **args))

    first = call("demo")
    assert first["output"]["example"]
    assert first["output"]["minutes"] == 60
    assert first["output"]["forecasts"]["LightGBM"]["power"] == [1]*24
    assert call("demo") == first
    assert call("read", id=first["id"]) == first["output"]
    assert call("run", request=request)["id"] != first["id"]
    with pytest.raises(ValueError):
        call("run", request=dict(request, received_at=start.isoformat()))
    with pytest.raises(ValueError):
        call("run", request=dict(request, hours=request["hours"][:-1]))
    with pytest.raises(ValueError):
        call("replay", task="../model", lead=1)
    assert len(call("list")) == 2
    assert not (tmp_path / "workspace.sqlite3").exists()


def test_desktop_launch_uses_only_bundled_fixed_path(tmp_path, monkeypatch):
    directory = tmp_path / "atlas"
    bundle = directory / "desktop"
    bundle.mkdir(parents=True)
    name = "wind-atlas.exe" if __import__("os").name == "nt" else "wind-atlas"
    exe = bundle / name
    exe.write_bytes(b"stub")
    (bundle / "models.json").write_text("{}")
    calls = []
    monkeypatch.setattr(ext.subprocess, "Popen", lambda args, **kwargs: calls.append((args, kwargs)))
    assert ext.dispatch(directory, tmp_path / "db", {"action": "launch"}) == {"launched": True}
    assert calls and calls[0][0] == [str(exe)]
    assert calls[0][1]["cwd"] == str(bundle)
    assert not (tmp_path / "db" / "wind-atlas.sqlite3").exists()


def test_desktop_launch_reports_missing_bundle(tmp_path):
    with pytest.raises(ValueError, match="WindAtlas"):
        ext.dispatch(tmp_path / "atlas", tmp_path, {"action": "launch"})
    assert not (tmp_path / "wind-atlas.sqlite3").exists()


def test_series_from_csv_lead_filter_and_live_aggregation(tmp_path):
    from windpower.fleet import winddesk_extension as ext

    headers = "turbine,valid_at,lead,prediction_kw\r\n"
    rows = [
        "F01,2025-10-20 00:10:00,60,1000\r\n",
        "F02,2025-10-20 00:10:00,60,2000\r\n",
        "F01,2025-10-20 00:10:00,10,5000\r\n",
        "F01,2025-10-20 00:20:00,60,4000\r\n",
        "F02,2025-10-20 00:20:00,60,4000\r\n",
    ]
    path = tmp_path / "fixed.csv"
    path.write_text(headers + "".join(rows), encoding="utf-8")
    fixed = ext._series_from_csv(path, task="ultra_short", lead_minutes=60)
    assert fixed["lead_minutes"] == 60 and fixed["lead_unit"] == "minute"
    assert fixed["step_minutes"] == 10 and fixed["step_hours"] == pytest.approx(1 / 6)
    assert fixed["labels"] == ["00:10", "00:20"]
    assert fixed["values_mw"] == [3.0, 8.0]
    live = ext._series_from_csv(path, task="ultra_short", lead_minutes=60, live_issue=True)
    assert live["aggregation"] == "future_24_steps"
    assert live["step_minutes"] == 10 and live["step_hours"] == pytest.approx(1 / 6)
    assert live["labels"] == ["00:10", "00:20"]
    assert live["values_mw"] == [8.0, 8.0]

    medium_rows = [
        "F01,2026-04-19 00:00:00,4,1000\r\n",
        "F02,2026-04-19 00:00:00,4,2000\r\n",
        "F01,2026-04-19 00:30:00,4,2500\r\n",
        "F02,2026-04-19 00:30:00,4,2500\r\n",
        "F01,2026-04-19 01:10:00,4,1000\r\n",
        "F02,2026-04-19 01:10:00,4,1000\r\n",
        "F01,2026-04-19 00:00:00,5,9999\r\n",
    ]
    medium = tmp_path / "medium.csv"
    medium.write_text(headers + "".join(medium_rows), encoding="utf-8")
    hourly = ext._series_from_csv(medium, task="medium_term", lead_minutes=4)
    assert hourly["lead"] == 4 and hourly["lead_days"] == 4 and hourly["lead_unit"] == "day"
    assert hourly["aggregation"] == "hourly_mean"
    assert hourly["step_minutes"] == 60 and hourly["step_hours"] == pytest.approx(1.0)
    assert "lead_minutes" not in hourly
    assert hourly["labels"] == ["00:00", "01:00"]
    assert hourly["values_mw"] == [4.0, 2.0]


def test_replay_cache_invalidates_on_file_change_and_is_bounded(tmp_path):
    import os
    from windpower.fleet import winddesk_extension as ext

    previous = dict(ext._REPLAY_CACHE)
    ext._REPLAY_CACHE.clear()
    try:
        replay_dir = tmp_path / "atlas"
        replay_dir.mkdir()
        path = replay_dir / "ultra.json"
        path.write_text(json.dumps({"60": {"values_mw": [1.0]}}), encoding="utf-8")
        first = ext.dispatch(replay_dir, tmp_path, {"action": "replay", "task": "ultra", "lead": 60})
        assert first == {"values_mw": [1.0]}
        cached = list(ext._REPLAY_CACHE.values())
        assert len(cached) == 1

        # Same path but a new mtime/signature must invalidate the cached payload.
        path.write_text(json.dumps({"60": {"values_mw": [2.0]}}), encoding="utf-8")
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
        second = ext.dispatch(replay_dir, tmp_path, {"action": "replay", "task": "ultra", "lead": 60})
        assert second == {"values_mw": [2.0]}
        assert len(list(ext._REPLAY_CACHE.values())) == 1

        # Only the four most recently used replay files are retained.
        for index in range(5):
            folder = tmp_path / f"atlas-{index}"
            folder.mkdir()
            (folder / "ultra.json").write_text(
                json.dumps({"60": {"values_mw": [float(index)]}}), encoding="utf-8")
            assert ext.dispatch(folder, tmp_path, {"action": "replay", "task": "ultra", "lead": 60}) == {
                "values_mw": [float(index)]}
        assert len(ext._REPLAY_CACHE) == ext._MAX_REPLAY_FILES == 4
        assert str((tmp_path / "atlas-0" / "ultra.json").resolve()) not in ext._REPLAY_CACHE
        with pytest.raises(ValueError, match="提前量"):
            ext.dispatch(replay_dir, tmp_path, {"action": "replay", "task": "ultra", "lead": 120})
    finally:
        ext._REPLAY_CACHE.clear()
        ext._REPLAY_CACHE.update(previous)


def test_series_bundle_keeps_all_leads_and_live_keeps_24_steps(tmp_path):
    from datetime import datetime, timedelta
    from windpower.fleet import winddesk_extension as ext

    header = "turbine,valid_at,lead,prediction_kw\n"
    ultra = tmp_path / "ultra.csv"
    ultra.write_text(header + "\n".join([
        "F01,2025-10-20 00:00:00,10,1000",
        "F01,2025-10-20 00:10:00,10,2000",
        "F01,2025-10-20 00:00:00,60,3000",
        "F01,2025-10-20 00:10:00,60,4000",
        "F01,2025-10-20 00:00:00,70,5000",
        "F01,2025-10-20 00:10:00,70,6000",
    ]) + "\n", encoding="utf-8")
    bundle = ext._series_by_lead_from_csv(ultra, task="ultra_short")
    assert bundle["leads"] == [10, 60, 70]
    assert bundle["default_lead"] == 60
    assert list(bundle["series_by_lead"]) == ["10", "60", "70"]
    assert bundle["series_by_lead"]["10"]["values_mw"] == [1.0, 2.0]
    assert bundle["series_by_lead"]["60"]["values_mw"] == [3.0, 4.0]
    assert bundle["series_by_lead"]["70"]["values_mw"] == [5.0, 6.0]
    assert bundle["series"] == bundle["series_by_lead"]["60"]
    assert ext._series_from_csv(ultra, task="ultra_short", lead_minutes=70)["values_mw"] == [5.0, 6.0]
    assert all(series["step_minutes"] == 10 and series["step_hours"] == pytest.approx(1 / 6)
               and series["lead_unit"] == "minute" for series in bundle["series_by_lead"].values())
    with pytest.raises(ValueError, match="提前量"):
        ext._series_from_csv(ultra, task="ultra_short", lead_minutes=80)

    medium = tmp_path / "medium.csv"
    rows = []
    for lead, base in ((1, 1000), (4, 4000), (7, 7000)):
        rows.append(f"F01,2026-04-19 00:00:00,{lead},{base}")
        rows.append(f"F01,2026-04-19 01:00:00,{lead},{base + 500}")
    medium.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    medium_bundle = ext._series_by_lead_from_csv(medium, task="medium_term")
    assert medium_bundle["leads"] == [1, 4, 7] and medium_bundle["default_lead"] == 4
    assert medium_bundle["series"]["lead"] == 4
    assert medium_bundle["series_by_lead"]["1"]["values_mw"] == [1.0, 1.5]
    assert medium_bundle["series_by_lead"]["4"]["values_mw"] == [4.0, 4.5]
    assert medium_bundle["series_by_lead"]["7"]["values_mw"] == [7.0, 7.5]
    assert all(block["lead_days"] == int(key) and block["lead_unit"] == "day"
               and block["step_minutes"] == 60 and block["step_hours"] == pytest.approx(1.0)
               and "lead_minutes" not in block
               for key, block in medium_bundle["series_by_lead"].items())
    medium_lead = ext._series_from_csv(medium, task="medium_term", lead_minutes=1)
    assert medium_lead["lead_days"] == 1 and "lead_minutes" not in medium_lead
    assert medium_lead["values_mw"] == [1.0, 1.5]

    live = tmp_path / "live.csv"
    start = datetime(2025, 10, 21, 12, 10)
    live_rows = []
    for index in range(24):
        stamp = (start + timedelta(minutes=10 * index)).strftime("%Y-%m-%d %H:%M:%S")
        live_rows.append(f"F01,{stamp},{10 * (index + 1)},{1000 * (index + 1)}")
    live.write_text(header + "\n".join(live_rows) + "\n", encoding="utf-8")
    live_bundle = ext._series_by_lead_from_csv(live, task="ultra_short", live_issue=True)
    assert live_bundle["leads"] == list(range(10, 241, 10))
    assert live_bundle["series_by_lead"] == {} and live_bundle["default_lead"] is None
    assert live_bundle["live_steps"] == 24
    assert len(live_bundle["series"]["labels"]) == 24
    assert live_bundle["series"]["aggregation"] == "future_24_steps"
    assert live_bundle["series"]["step_minutes"] == 10
    assert live_bundle["series"]["step_hours"] == pytest.approx(1 / 6)
    assert live_bundle["series"]["labels"][0] == "12:10" and live_bundle["series"]["labels"][-1] == "16:00"
    assert live_bundle["series"]["values_mw"][0] == 1.0 and live_bundle["series"]["values_mw"][-1] == 24.0


def test_packaged_champion_infer_exposes_leads_and_reference_label(tmp_path, monkeypatch):
    import time
    from pathlib import Path
    from windpower.fleet import winddesk_extension as ext

    bundle_root = tmp_path / "bundle"
    artifact_dir = bundle_root / "portable" / "ultra_short"
    artifact_dir.mkdir(parents=True)
    (artifact_dir / "input_validation_slice.npz").write_bytes(b"input")
    monkeypatch.setattr(ext, "__file__", str(bundle_root / "atlas" / "winddesk_extension.py"))
    monkeypatch.setenv("WIND_ATLAS_PROJECT_ROOT", str(tmp_path / "jobs"))
    monkeypatch.setattr(ext, "_champion_module", lambda: None)
    catalog = {
        "portable": {
            "ultra_short": {
                "available": True,
                "target_day": "2025-10-20",
                "artifact_rel": "portable/ultra_short",
                "input_rel": "input_validation_slice.npz",
                # Deliberately missing max_abs_diff_kw -> must remain None, never 0.
                "validation_reference": {"samples": 2, "target_day": "2025-10-20"},
            }
        }
    }
    monkeypatch.setattr(ext, "_packaged_catalog", lambda: catalog)

    class FakePortable:
        @staticmethod
        def predict_artifact(artifact, input_path, output_path):
            Path(output_path).write_text(
                "turbine,valid_at,lead,prediction_kw\n"
                "F01,2025-10-20 00:00:00,10,1000\n"
                "F01,2025-10-20 00:10:00,10,2000\n"
                "F01,2025-10-20 00:00:00,60,3000\n"
                "F01,2025-10-20 00:10:00,60,4000\n",
                encoding="utf-8",
            )
            return {"rows": 4}

    monkeypatch.setattr(ext, "_portable_module", lambda: FakePortable)
    started = ext.dispatch(bundle_root / "atlas", tmp_path, {
        "action": "champion_infer", "task": "ultra_short", "target_day": "2025-10-20"})
    job_id = started["job_id"]
    deadline = time.time() + 5
    while time.time() < deadline:
        job = ext.dispatch(bundle_root / "atlas", tmp_path, {
            "action": "champion_job", "job_id": job_id})
        if job["state"] in ("done", "error"):
            break
        time.sleep(0.01)
    assert job["state"] == "done", job
    comparison = job["comparison"]
    assert comparison["comparison_source"] == "export_validation_reference"
    assert comparison["comparison_reference_label"] == "导出时验证最大差"
    assert "max_abs_diff_kw" in comparison and comparison["max_abs_diff_kw"] is None
    assert comparison["leads"] == [10, 60]
    result = job["result"]
    assert result["default_lead"] == 60 and result["leads"] == [10, 60]
    assert set(result["series_by_lead"]) == {"10", "60"}
    assert result["series"]["values_mw"] == [3.0, 4.0]
    assert result["series"]["step_minutes"] == 10 and result["series"]["step_hours"] == pytest.approx(1 / 6)
    assert result["series_by_lead"]["10"]["step_hours"] == pytest.approx(1 / 6)
    assert result["series_by_lead"]["60"]["lead_minutes"] == 60
    assert result["series_by_lead"]["60"]["lead_unit"] == "minute"

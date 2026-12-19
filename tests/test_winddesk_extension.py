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
    assert fixed["lead_minutes"] == 60
    assert fixed["labels"] == ["00:10", "00:20"]
    assert fixed["values_mw"] == [3.0, 8.0]
    live = ext._series_from_csv(path, task="ultra_short", lead_minutes=60, live_issue=True)
    assert live["aggregation"] == "future_24_steps"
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
    assert hourly["lead"] == 4 and hourly["aggregation"] == "hourly_mean"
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

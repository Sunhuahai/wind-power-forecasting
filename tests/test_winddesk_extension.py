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

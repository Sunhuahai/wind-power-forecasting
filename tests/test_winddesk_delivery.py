from datetime import datetime, timedelta

import numpy as np
import pytest

from windpower.fleet import dashboard_forecast as live
from windpower.fleet import weather_delivery as bridge
from windpower.fleet import wind_inference as api


def test_confidence_uses_both_models_and_falls_back_when_sparse():
    records = [(i, {"a": i < 15, "b": i >= 30}) for i in range(60)]
    table = api.calibrate(records)
    assert api.reliability(table, 0)["a"]["probability"] == 0.5
    assert api.reliability(table, 30)["b"]["probability"] == 1
    assert api.reliability(api.calibrate(records[:50]), 2)["a"]["days"] == 50
    assert api.reliability(api.calibrate(records[:15]), 2)["a"]["probability"] is None
    for train, hold in live.calibration_folds(600*24):
        assert train.stop + 24 == hold.start and hold.stop <= 600*24


def test_weather_bridge_and_energy(monkeypatch):
    now = datetime(2026, 12, 19, 8, 30, tzinfo=api.BJ)
    assert bridge.next_run(now) == now.replace(day=20, hour=5, minute=0)
    target = now.date()+timedelta(days=1)
    issue = now.replace(hour=2, minute=0)
    slots = [dict(lead=h, source="gfs_18z", target_day=str(target), status="ok",
                  issued_at=issue.isoformat(), received_at=now.isoformat()) for h in range(22, 46)]
    monkeypatch.setattr(bridge.sync, "inspect_cached_tile", lambda *_: ("ok", {"issued": issue.isoformat()}, None))
    monkeypatch.setattr(bridge.sync, "_check_wind", lambda *_: np.ones((3, 3, 2)))
    request = bridge.gfs_request(dict(slots=slots), target)
    flags = {k: True for k in api.NAMES}
    model = dict(grid=request["grid"], train_end="2025-10-18", cap_kw=5000,
                 trees=[[0, 2, 1000, 2000]], calibration=api.calibrate([(0, flags)]*60),
                 spline=dict(edges=[0, 2], pieces=[[0, 0, 1000]], linear=[0]*4))
    result = api.predict(dict(request, minutes=15), model)
    assert result["forecasts"]["LightGBM"]["power"] == [1]*96
    assert result["forecasts"]["Spline"]["confidence"]["probability"] == 1
    with pytest.raises(ValueError):
        api.predict(dict(request, received_at=now.replace(hour=9).isoformat()), model)
    with pytest.raises(ValueError):
        api.predict(dict(request, hours=request["hours"][::-1]), model)
    slots.pop()
    assert bridge.gfs_request(dict(slots=slots), target) is None


def test_adapter_selects_only_runnable_models_and_checks_availability(tmp_path, monkeypatch):
    import json
    from windpower.fleet import winddesk_adapter as host

    assert [item["id"] for item in host.algorithms()] == list(api.NAMES)
    day = "2026-12-20"
    now = "2026-12-19T08:00:00+08:00"
    args = dict(target_day=day, as_of=now, algorithm="Spline")
    with pytest.raises(host.ForecastError) as exc:
        host.from_collection(tmp_path, **args)
    assert exc.value.code == "NOT_READY"
    folder = tmp_path / day
    folder.mkdir()
    req = dict(target_day=day, issued_at="2026-12-19T02:00:00+08:00", received_at=now)
    (folder / "request.json").write_text(json.dumps(req))
    for field, value, code in [
        ("target_day", "2026-12-21", "DAY"), ("as_of", "2026-12-19T07:59:59+08:00", "UNAVAILABLE"),
        ("as_of", "2026-12-19T08:00:00", "TIME"), ("algorithm", "medium", "ALGORITHM"),
        ("minutes", 60.0, "INTERVAL"),
    ]:
        with pytest.raises(host.ForecastError) as exc:
            host.run(req, **dict(args, **{field: value}))
        assert exc.value.code == code

    def predict(payload):
        assert payload["algorithm"] == "Spline"
        item = dict(name="Spline", power=[0.0]*24, confidence=dict(probability=None))
        return dict(forecasts={"Spline": item}, stamps=list(range(24)), task="day",
                    scope="fleet_sum", unit="MW", method="hourly", event="proxy", disagreement_mw=1)

    monkeypatch.setattr(api, "predict", predict)
    out = host.from_collection(tmp_path, **args)
    assert out["confidence_text"] == "样本不足"
    assert out["points"][-1] == {"time": 23, "mw": 0.0}

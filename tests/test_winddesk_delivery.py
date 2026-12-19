from datetime import datetime, timedelta

import numpy as np
import pytest

from windpower.fleet import dashboard_forecast as live
from windpower.fleet import weather_delivery as bridge
from windpower.fleet import confidence, wind_inference as api


def test_confidence_uses_both_models_and_falls_back_when_sparse():
    records = [(i, {"a": i < 15, "b": i >= 30}) for i in range(60)]
    table = confidence.calibrate(records)
    assert confidence.reliability(table, 0)["a"]["probability"] == 0.5
    assert confidence.reliability(table, 30)["b"]["probability"] == 1
    assert confidence.reliability(confidence.calibrate(records[:50]), 2)["a"]["days"] == 50
    assert confidence.reliability(confidence.calibrate(records[:15]), 2)["a"]["probability"] is None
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
                 trees=[[0, 2, 1000, 2000]], calibration=confidence.calibrate([(0, flags)]*60),
                 spline=dict(edges=[0, 2], pieces=[[0, 0, 1000]], linear=[0]*4))
    result = api.predict(dict(request, minutes=15), model)
    assert result["forecasts"]["LightGBM"]["power"] == [1]*96
    assert result["forecasts"]["Spline"]["confidence"]["probability"] == 1
    with pytest.raises(ValueError):
        api.predict(dict(request, received_at=now.replace(hour=9).isoformat()), model)
    with pytest.raises(ValueError):
        api.predict(dict(request, hours=request["hours"][::-1]), model)
    with pytest.raises(ValueError, match="Require 24"):
        api.predict(dict(request, hours=request["hours"][:-1]), model)
    with pytest.raises(ValueError, match="Unknown algorithm"):
        api.predict(dict(request, algorithm="unknown"), model)
    slots.pop()
    assert bridge.gfs_request(dict(slots=slots), target) is None

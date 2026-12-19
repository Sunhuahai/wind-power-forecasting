import json
from datetime import date, timedelta
from io import BytesIO

import numpy as np

from windpower.fleet import dashboard_insights as insights


def test_advice_excludes_issue_day_and_later():
    target = date(2026, 1, 1)
    rows = [dict(day=str(target - timedelta(days=i)), speed=[i]*24, errors=[1, 3] if i > 1 else [999, 1])
            for i in range(32)]
    assert insights.recommend(rows[:-1], target, [0]*24) is None
    result = insights.recommend(rows, target, [0]*24)
    assert result["mae"] == [1., 3.]
    assert result["wins"] == [30, 0]
    assert insights.recommendation_check(rows) == {"days": 1, "mae": [999., 1., 999.]}
    assert insights.recommend(rows, target, [np.nan]*24) is None


def test_screen_requires_sustained_simultaneous_deficit_and_excludes_faults():
    ratings = np.full(5, 5000)
    expected = np.full((7, 5), 4000)
    observations = np.tile([2000., 8., 0., 0., 1.], (7, 5, 1))
    observations[:, 3:, 0] = 4000
    observations[2, 1, 2] = 1
    observations[-1, 1, 4] = 0
    assert insights.screen_events(observations, expected, ratings) == [
        dict(start=3, minutes=30, share=60, wind=8., deficit=40.)]
    observations[4, 1, 3] = np.nan
    assert not insights.screen_events(observations, expected, ratings)


def test_weather_sources_share_identical_hours():
    observed = np.ones((18, 2))
    observed[17, 1] = np.nan
    result = insights.weather_summary(observed, {"a": np.array([0, 20, 1]), "b": np.array([2, np.nan, 1])})
    assert result["common"] == 1 and result["observed"] == 2
    assert result["metrics"]["a"] == dict(mae=1., bias=-1., rmse=1., hours=2)
    assert result["metrics"]["b"]["mae"] == 1.


def test_log_rollover_and_redaction(tmp_path):
    assert list(insights.recent_lines(BytesIO(b"test\n"+b"x"*300000+b"\nend"))) == [
        b"end", b"x"*300000, b"test"]
    path = tmp_path/"status.jsonl"
    rows = [dict(run_at=f"2026-01-01T00:{m:02}:00+00:00", source="gfs_18z", target_day="2026-01-02",
                 status="ok", action="cached", error="PRIVATE") for m in range(40)]
    rows.append(dict(rows[-1], target_day="2026-01-01"))
    path.write_text("".join(json.dumps(r)+"\n" for r in rows)+"{")
    log = insights.collection_history(path)
    assert len(log) == 30 and log[-1]["ok"] == 1
    assert "PRIVATE" not in json.dumps(log)


def test_dashboard_shards_preserve_rows_and_isolate_anonymous_batches(tmp_path):
    for name, lead in (("medium", "7"), ("ultra", "60")):
        rows = {lead: {"2025-01-31": {"scores": {"a": 61.128}}}}
        (tmp_path / f"{name}.json").write_text(json.dumps(rows))
    units = {"2025-02-01": [[2]], "2025-01-31": [[1]], "2025-02-02": [[3]]}
    insights.write_shards(tmp_path, units)
    for name, lead in (("medium", "7"), ("ultra", "60")):
        assert json.loads((tmp_path / f"{name}-{lead}.json").read_text()) == json.loads(
            (tmp_path / f"{name}.json").read_text())
    index = json.loads((tmp_path / "units-index.json").read_text())
    earlier = json.loads((tmp_path / "units-2025-01.json").read_text())
    assert earlier["batch"] == index["batch"]
    assert index["dates"] == sorted(units)
    assert earlier["rows"] | index["rows"] == units
    assert set(index["rows"]) == {"2025-02-01", "2025-02-02"}
    insights.write_shards(tmp_path, units)
    assert json.loads((tmp_path / "units-index.json").read_text())["batch"] != index["batch"]

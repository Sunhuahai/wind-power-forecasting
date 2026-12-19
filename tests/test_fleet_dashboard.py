from datetime import date

import numpy as np
import polars as pl

from windpower.fleet import dashboard as view


def test_weather_filters_late_and_missing(monkeypatch):
    sync = view.nwp_sync
    monkeypatch.setattr(sync, "ALL_SOURCES", ["gfs_18z"])
    issue = "2026-12-18T18:00:00+00:00"
    slot = dict(target_day="2026-12-20", source="gfs_18z", issued_at=issue, received_at=issue)
    monkeypatch.setattr(sync, "inspect_cached_tile", lambda *_: ("ok", {"issued": issue}, None))
    monkeypatch.setattr(sync, "_check_wind", lambda *_: np.full((3, 3, 2), [3, 4]))
    result = view.weather(dict(primary_target="2026-12-20", run_at=issue,
                               slots=[dict(slot, lead=22, status="ok"), dict(slot, lead=23, status="late")]))
    assert result["sources"][0]["points"] == [[0, 5.0]]
    assert result["sources"][0]["expected"] == 24


def test_only_complete_aggregate_validation(tmp_path):
    (tmp_path / "per_day.csv").write_text(
        "split,scope,target_day,accuracy,complete\nvalidation,fleet_sum,2025-11-01,0.65,true\n")
    times = pl.datetime_range(date(2025, 11, 1), date(2025, 11, 2), interval="10m",
                              closed="left", eager=True, time_zone="Asia/Shanghai")
    frame = pl.DataFrame(dict(valid_at=times, split="validation", actual_kw=2000, prediction_kw=1000))
    path = tmp_path / "predictions.parquet"
    pl.concat([frame] * 10 + [frame.with_columns(pl.lit("train").alias("split"))]).write_parquet(path)
    assert view.validation(tmp_path) == {"2025-11-01": dict(score=65, actual=[20]*24, forecast=[10]*24)}
    # Preserve the unrounded score so a near miss does not count as a passing day.
    (tmp_path / "per_day.csv").write_text(
        "split,scope,target_day,accuracy,complete\nvalidation,fleet_sum,2025-11-01,0.59999,true\n")
    score = view.validation(tmp_path)["2025-11-01"]["score"]
    assert score < 60 and round(score, 2) == 60
    frame.write_parquet(path)
    assert not view.validation(tmp_path)
    # The same reading can occur on the half-kW rounding boundary.
    tied = pl.concat([frame.with_columns(pl.lit(2702.05).alias("actual_kw"))] * 10)
    tied.write_parquet(path)
    first = view.validation(tmp_path)
    tied.reverse().write_parquet(path)
    assert first and first == view.validation(tmp_path)


def test_future_weather_requires_full_on_time_batch(monkeypatch):
    from windpower.fleet import dashboard_forecast as live

    target = date(2026, 12, 20)
    issue, _, cutoff = live.data.day_times(target, 18)
    slots = [dict(lead=h, source="gfs_18z", target_day=str(target), status="ok",
                  issued_at=issue.isoformat(), received_at=cutoff.isoformat()) for h in range(22, 46)]
    monkeypatch.setattr(view.nwp_sync, "inspect_cached_tile",
                        lambda *_: ("ok", {"issued": issue.isoformat()}, None))
    monkeypatch.setattr(view.nwp_sync, "_check_wind", lambda s, r, t, h: np.full((3, 3, 2), h))
    assert live.tomorrow_uv(dict(slots=slots[:-1]), target) is None
    uv = live.tomorrow_uv(dict(slots=slots[::-1]), target)
    np.testing.assert_array_equal(uv[:, 0], np.arange(22, 46))
    np.testing.assert_allclose(live.features(uv)[:, 0], np.arange(22, 46) * np.sqrt(2))
    slots[-1]["received_at"] = "2026-12-19T08:45:01+08:00"
    assert live.tomorrow_uv(dict(slots=slots), target) is None


def test_replay_separates_leads_and_intersects_complete_days(monkeypatch):
    monkeypatch.setattr(view, "RUNS", {"medium": {"A": "first", "B": "second"}})

    def rows(folder, multi):
        assert multi
        return {(lead, d): dict(actual=[1]*24, forecast=[lead]*24, score=lead)
                for lead in range(1, 8) for d in ["x", folder.name]}

    monkeypatch.setattr(view, "validation_by_lead", rows)
    from pathlib import Path
    history = view.replay(Path("runs"), "medium")
    assert list(history[7]) == ["x"]
    assert history[7]["x"]["curves"]["B"] == [7]*24
    assert history[4]["x"]["scores"]["A"] == 4


def test_site_metadata_stays_out_of_web_payload():
    import json

    c = {"days": 45, "hits": 13, "probability": 0.289, "station": "PRIVATE"}
    payload = view.public_forecast(dict(
        station="PRIVATE", grid=[123, 456], generated="2026-01-01", trainEnd="2025-10-18",
        samples=50, disagreement=1, curves={"LightGBM": [1], "Spline": [2], "PRIVATE": []},
        confidence={"LightGBM": c, "Spline": c}))
    assert "PRIVATE" not in json.dumps(payload)
    assert "grid" not in payload
    assert view.public_forecast(None) is None

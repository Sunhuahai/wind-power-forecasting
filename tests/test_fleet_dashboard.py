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
    frame.write_parquet(path)
    assert not view.validation(tmp_path)
    # The same reading can occur on the half-kW rounding boundary.
    tied = pl.concat([frame.with_columns(pl.lit(2702.05).alias("actual_kw"))] * 10)
    tied.write_parquet(path)
    first = view.validation(tmp_path)
    tied.reverse().write_parquet(path)
    assert first and first == view.validation(tmp_path)

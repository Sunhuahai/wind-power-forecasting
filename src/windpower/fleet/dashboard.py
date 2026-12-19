"""Project only verified weather and aggregate validation series into a static dashboard."""
from __future__ import annotations

import csv
from datetime import date, datetime, timedelta
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl

from windpower.fleet import nwp_sync

CST = ZoneInfo("Asia/Shanghai")
RUNS = {"V38": "v38_d1_01_season_upwind_timexer", "V6": "v6_d1_01_ifs_ens_spatial_3x3"}


def local(iso):
    return datetime.fromisoformat(iso).astimezone(CST)


def weather(summary):
    target = date.fromisoformat(summary["primary_target"])
    midnight = datetime.combine(target, datetime.min.time(), CST)
    sources = []
    for name in nwp_sync.ALL_SOURCES:
        spec = nwp_sync.SOURCE_REGISTRY[name]
        slots = {s["lead"]: s for s in summary["slots"]
                 if s["target_day"] == target.isoformat() and s["source"] == name}
        points, arrivals = [], []
        issue = None
        for lead in spec.leads:
            slot = slots.get(lead)
            if not slot or slot["status"] != "ok" or not slot.get("received_at"):
                continue
            status, row, _ = nwp_sync.inspect_cached_tile(spec, target, lead)
            if status != "ok" or local(row["issued"]) != local(slot["issued_at"]):
                continue
            issue = local(row["issued"])
            wind = nwp_sync._check_wind(spec, row, target, lead)
            speed = wind["speed_mean"] if isinstance(wind, dict) else math.hypot(*wind[1, 1])
            hour = int((issue - midnight).total_seconds() / 3600) + lead
            points.append([hour, round(speed, 2)])
            arrivals.append(local(slot["received_at"]))
        sources.append(dict(name=name, expected=len(spec.leads), points=points,
                            issued=issue.isoformat() if issue else None,
                            received=max(arrivals).isoformat() if arrivals else None))
    return dict(target=target.isoformat(), checked=local(summary["run_at"]).isoformat(), sources=sources)


def validation(folder):
    with (folder / "per_day.csv").open() as f:
        scores = {r["target_day"]: round(float(r["accuracy"]) * 100, 2)
                  for r in csv.DictReader(f) if r["split"] == "validation"
                  and r["scope"] == "fleet_sum" and r["complete"] == "true"}
    # Integer sums avoid thread-order dependent rounding at half-kW boundaries.
    def hourly_mw(key):
        units = (pl.col(key) * 1_000_000).round().cast(pl.Int64, strict=False)
        return (units.sum() / 6_000_000_000).round(3).alias(key)

    hourly = (pl.scan_parquet(folder / "predictions.parquet")
              .filter((pl.col("split") == "validation") & pl.col("actual_kw").is_finite()
                      & pl.col("prediction_kw").is_finite())
              .group_by(pl.col("valid_at").dt.truncate("1h").alias("hour"))
              .agg(pl.len().alias("count"), hourly_mw("actual_kw"), hourly_mw("prediction_kw"))
              .sort("hour").collect())
    result = {}
    for hour, count, actual, pred in hourly.iter_rows():
        day = hour.date().isoformat()
        if count == 60 and day in scores:
            r = result.setdefault(day, dict(score=scores[day], actual=[], forecast=[]))
            r["actual"].append(actual)
            r["forecast"].append(pred)
    return {d: r for d, r in result.items() if len(r["actual"]) == 24}


def snapshot(root=Path("runs")):
    summary = json.loads((root / "nwp_sync/latest.json").read_text())
    if summary["primary_target"] != (date.fromisoformat(summary["today_cst"]) + timedelta(days=1)).isoformat():
        raise ValueError("仅发布日前采集任务")
    a, b = [validation(root / run) for run in RUNS.values()]
    history = {d: dict(actual=r["actual"], V38=r["forecast"], V6=b[d]["forecast"],
                       scores=[r["score"], b[d]["score"]])
               for d, r in a.items() if d in b and r["actual"] == b[d]["actual"]}
    if not history:
        raise ValueError("缺少共同完整验证日")
    return dict(**weather(summary), history=history)


if __name__ == "__main__":
    print(json.dumps(snapshot(), allow_nan=False, separators=(",", ":")))

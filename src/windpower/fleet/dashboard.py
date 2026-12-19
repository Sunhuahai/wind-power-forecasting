"""Project only verified weather and aggregate validation series into a static dashboard."""
from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timedelta
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl

from windpower.fleet import nwp_sync
from windpower.fleet.dashboard_forecast import predict

CST = ZoneInfo("Asia/Shanghai")
RUNS = {
    "day": {"V38": "v38_d1_01_season_upwind_timexer", "V6": "v6_d1_01_ifs_ens_spatial_3x3"},
    "ultra": {"V7": "v7_us_01_ifs_spatial_3x3_rolling", "V2": "v2_us_01_dedicated_oof"},
    "medium": {"V33": "v33_med_01_d4_oof_weights", "V40": "v40_med_01_d4_timexer_cross_attn",
               "V2": "v2_med_01_d4_upgrade"},
}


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


def validation_by_lead(folder, *, multi):
    with (folder / "per_day.csv").open() as f:
        scores = {(int(r.get("lead", 1)), r["target_day"]): round(float(r["accuracy"]) * 100, 2)
                  for r in csv.DictReader(f) if r["split"] == "validation"
                  and r["scope"] == "fleet_sum" and r["complete"] == "true"}
    # Integer sums avoid thread-order dependent rounding at half-kW boundaries.
    def hourly_mw(key):
        units = (pl.col(key) * 1_000_000).round().cast(pl.Int64, strict=False)
        return (units.sum() / 6_000_000_000).round(3).alias(key)

    hourly = (pl.scan_parquet(folder / "predictions.parquet")
              .filter((pl.col("split") == "validation") & pl.col("actual_kw").is_finite()
                      & pl.col("prediction_kw").is_finite())
              .with_columns(pl.col("lead") if multi else pl.lit(1).alias("lead"))
              .group_by("lead", pl.col("valid_at").dt.truncate("1h").alias("hour"))
              .agg(pl.len().alias("count"), hourly_mw("actual_kw"), hourly_mw("prediction_kw"))
              .sort("lead", "hour").collect())
    result = {}
    for lead, hour, count, actual, pred in hourly.iter_rows():
        day = hour.date().isoformat()
        if count == 60 and (lead, day) in scores:
            r = result.setdefault((lead, day), dict(score=scores[lead, day], actual=[], forecast=[]))
            r["actual"].append(actual)
            r["forecast"].append(pred)
    return {d: r for d, r in result.items() if len(r["actual"]) == 24}


def validation(folder):
    return {day: row for (_, day), row in validation_by_lead(folder, multi=False).items()}


def replay(root, task):
    runs = RUNS[task]
    models = {key: validation_by_lead(root / run, multi=task != "day") for key, run in runs.items()}
    common = set.intersection(*(set(rows) for rows in models.values()))
    history = {}
    for lead, day in sorted(common):
        rows = {key: values[lead, day] for key, values in models.items()}
        actual = next(iter(rows.values()))["actual"]
        if any(row["actual"] != actual for row in rows.values()):
            raise ValueError(f"实测不一致 {task} {lead} {day}")
        history.setdefault(lead, {})[day] = dict(
            actual=actual, curves={k: r["forecast"] for k, r in rows.items()},
            scores={k: r["score"] for k, r in rows.items()})
    expected = {"day": {1}, "ultra": set(range(10, 241, 10)), "medium": set(range(1, 8))}
    if set(history) != expected[task]:
        raise ValueError(f"缺少共同完整验证日 {task}")
    return history


def snapshot(root=Path("runs")):
    summary = json.loads((root / "nwp_sync/latest.json").read_text())
    if summary["primary_target"] != (date.fromisoformat(summary["today_cst"]) + timedelta(days=1)).isoformat():
        raise ValueError("仅发布日前采集任务")
    return dict(**weather(summary), forecast=public_forecast(predict(summary)))


def public_forecast(result):
    """Keep station and location metadata out of the website even if the API grows."""
    if result is None:
        return None
    public = {key: result[key] for key in ("samples", "trainEnd", "generated", "disagreement")}
    models = ("LightGBM", "Spline")
    public["curves"] = {k: result["curves"][k] for k in models}
    public["confidence"] = {
        k: {field: result["confidence"][k][field] for field in ("days", "hits", "probability")}
        for k in models
    }
    return public


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", choices=RUNS)
    task = parser.parse_args().replay
    payload = replay(Path("runs"), task) if task else snapshot()
    print(json.dumps(payload, allow_nan=False, separators=(",", ":")))

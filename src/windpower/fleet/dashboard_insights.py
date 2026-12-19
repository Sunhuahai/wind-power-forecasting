"""Offline validation summaries and small allowlisted operational indicators."""
from __future__ import annotations

from collections import Counter, deque
from datetime import datetime, timedelta
import json
from pathlib import Path
from secrets import SystemRandom, token_hex

import numpy as np
import polars as pl

from windpower.fleet import data, dashboard_forecast as live, nwp_sync
from windpower.fleet.curtailment import WIND_CENTERS, fit_healthy_power_curve
from windpower.fleet.ifs_ens_archive import load_ifs_context
from windpower.fleet.ifs_oper_archive import load_oper_context
from windpower.fleet.turbine_ratings import rated_power_kw
from windpower.fleet.wind_inference import curves

STATE = Path("runs/fleet-dashboard")


def reference_days(model, config):
    """Keep per-day reference features local. Both deployed models use the same frozen fit."""
    wind, power = live.inputs_for(config, "validation")
    start = datetime.fromisoformat(config["data"]["windows"]["validation_start"]).date()
    records = []
    for i, (uv, actual) in enumerate(zip(wind.reshape(-1, 24, 2), power.reshape(-1, 24, 6), strict=True)):
        if not (np.isfinite(uv).all() and np.isfinite(actual).all()):
            continue
        predictions = curves(model, uv)
        truth = actual.mean(axis=1) / 1000
        records.append(dict(day=(start+timedelta(days=i)).isoformat(),
                            speed=np.linalg.norm(uv, axis=1).tolist(),
                            errors=[float(np.abs(predictions[k]-truth).mean()) for k in ("LightGBM", "Spline")]))
    return records


def recommend(records, target, speed):
    """Use the nearest 30 complete wind profiles, excluding the issue day and later."""
    prior = [r for r in records if r["day"] < (target-timedelta(days=1)).isoformat()]
    if len(prior) < 30 or len(speed) != 24 or not np.isfinite(speed).all():
        return None
    distances = np.abs(np.array([r["speed"] for r in prior])-speed).mean(axis=1)
    nearest = np.argsort(distances, kind="stable")[:30]
    errors = np.array([prior[i]["errors"] for i in nearest])
    return dict(days=len(nearest), available=len(prior), distance=round(float(distances[nearest].mean()), 2),
                mae=errors.mean(axis=0).round(3).tolist(),
                wins=[int((errors[:, i] < errors[:, 1-i]).sum()) for i in range(2)])


def recommendation_check(records):
    """Forward-only validation. Compare both fixed choices on the exact same days."""
    losses = []
    for row in records:
        target = datetime.fromisoformat(row["day"]).date()
        advice = recommend(records, target, row["speed"])
        if advice is None or advice["mae"][0] == advice["mae"][1]:
            continue
        selected = int(advice["mae"][1] < advice["mae"][0])
        losses.append([*row["errors"], row["errors"][selected]])
    if not losses:
        return None
    return dict(days=len(losses), mae=np.mean(losses, axis=0).round(3).tolist())


def screen_events(observed, expected, ratings):
    """Return aggregated evidence only for consecutive, generating, fault-free deficits."""
    power, wind, fault, maintenance, running = np.moveaxis(observed, -1, 0)
    valid = (np.isfinite(observed).all(axis=-1) & np.isfinite(expected) &
             (fault == 0) & (maintenance == 0) & (running > 0) & (power >= 0) & (wind >= 6))
    low = valid & (expected >= .35*ratings) & (expected-power >= .25*ratings)
    simultaneous = low.sum(axis=1) >= np.ceil(.6*len(ratings))
    events = []
    edges = np.flatnonzero(np.diff(np.r_[False, simultaneous, False]))
    for a, b in edges.reshape(-1, 2):
        if b-a < 3:
            continue
        mask = low[a:b]
        events.append(dict(start=int(a), minutes=int(b-a)*10,
                           share=round(float(mask.mean())*100),
                           wind=round(float(wind[a:b][mask].mean()), 2),
                           deficit=round(float(((expected[a:b]-power[a:b])/ratings)[mask].mean())*100, 1)))
    return events


def weather_summary(observed, sources):
    """Compare matched hourly mean nacelle speed against 100 m forecast speeds."""
    ref = observed.reshape(-1, 6, observed.shape[1]).mean(axis=(1, 2))
    valid = np.isfinite(ref) & (ref >= 0)
    matched = valid.copy()
    for values in sources.values():
        matched &= np.isfinite(values)
    metrics = {}
    for key, values in sources.items():
        e = values[matched]-ref[matched]
        if len(e):
            metrics[key] = dict(mae=round(float(np.mean(abs(e))), 3),
                                rmse=round(float(np.sqrt(np.mean(e**2))), 3),
                                bias=round(float(np.mean(e)), 3),
                                hours=int((valid & np.isfinite(values)).sum()))
    return dict(common=int(matched.sum()), observed=int(valid.sum()), metrics=metrics)


def unit_profiles(folder, names, days):
    """Produce rounded hourly means only, omitting all source identifiers and raw rows."""
    df = (pl.scan_parquet(folder / "predictions.parquet")
          .filter((pl.col("split") == "validation") & pl.col("prediction_kw").is_finite()
                  & pl.col("actual_kw").is_finite())
          .group_by("turbine", pl.col("valid_at").dt.truncate("1h").alias("hour"))
          .agg(pl.len().alias("n"), pl.col("prediction_kw").mean(), pl.col("actual_kw").mean())
          .filter(pl.col("n") == 6).sort("hour").collect())
    index = {name: i for i, name in enumerate(names)}
    result = {d: [[] for _ in names] for d in days}
    for name, hour, _, pred, actual in df.iter_rows():
        d = hour.date().isoformat()
        if d in result:
            result[d][index[name]].append([round(pred/1000, 2), round(actual/1000, 2)])
    return {d: series for d, series in result.items() if all(len(row) == 24 for row in series)}


def build_static(root, runs, days):
    folder = root/runs["V38"]
    cfg = json.loads((folder/"manifest.json").read_bytes())["config"]["data"]
    names = cfg["turbines"].copy()
    SystemRandom().shuffle(names)
    unit_data = {k: unit_profiles(root/run, names, days) for k, run in runs.items()}
    common = sorted(set.intersection(*(set(d) for d in unit_data.values())))
    if not common:
        raise ValueError("No complete days for unit replay")
    units = {}
    for d in common:
        blocks = list(unit_data.values())
        if any(a[1] != b[1] for left, right in zip(blocks[0][d], blocks[1][d], strict=True)
               for a, b in zip(left, right, strict=True)):
            raise ValueError("Mismatched observations")
        units[d] = {k: [[p[0] for p in row] for row in block[d]] for k, block in unit_data.items()}
        units[d]["actual"] = [[p[1] for p in row] for row in blocks[0][d]]
    dates = cfg["windows"]
    start, end, train_end = [datetime.fromisoformat(dates[k]) for k in
                             ("validation_start", "validation_end_exclusive", "train_end_exclusive")]
    scada = dict(cfg["scada"], turbines=names)
    obs, grid = data.read_scada_matrix(scada, start, end, data.SCADA_COLUMNS, all_partitions=True)
    train, _ = data.read_scada_matrix(scada, datetime.fromisoformat(dates["train_start"]), train_end,
                                      data.SCADA_COLUMNS[:2], all_partitions=True)
    ratings = np.array([rated_power_kw(t) for t in names])
    expected = np.full(obs.shape[:2], np.nan)
    for i, rating in enumerate(ratings):
        curve = fit_healthy_power_curve(train[:, i, 1], train[:, i, 0], rating)
        if len(curve):
            expected[:, i] = np.interp(obs[:, i, 1], WIND_CENTERS, curve, left=np.nan, right=np.nan)
    events = screen_events(obs, expected, ratings)
    for event in events:
        event["start"] = (start+timedelta(minutes=event["start"]*10)).isoformat(timespec="minutes")
    sources = {}
    for key, model in (("ifs_oper_12z", "ifs"), ("aifs_single_12z", "aifs-single"),
                       ("aifs_single_18z", "aifs-single-18z")):
        arr = load_oper_context(cfg[key+"_snapshot"], grid, start.date(), end.date(), model,
                                scalar_speed_interp=True)
        sources[key] = arr[:, 6:30, 2].ravel()
    gfs, _ = data.load_gfs(cfg["gfs"]["snapshot"], grid, start, end, cycle=18,
                           variables=("wind_speed_100m",), allow_missing=True)
    sources["gfs_18z"] = gfs.ravel()
    ens, _ = load_ifs_context(cfg["ifs_ens"]["snapshot"], grid, start.date(), end.date(), 1)
    sources["ifs_ens_00z"] = ens[:, 6:30, 2].ravel()
    weather = weather_summary(obs[:, :, 1], sources)
    return units, dict(first=start.date().isoformat(), last=(end-timedelta(days=1)).date().isoformat(),
                       events=events, weather=weather)


def recent_lines(f):
    """Iterate backwards in bounded blocks, including lines spanning a block boundary."""
    pos = f.seek(0, 2)
    carry = b""
    while pos:
        size = min(pos, 262144)
        pos -= size
        f.seek(pos)
        carry, *lines = (f.read(size)+carry).split(b"\n")
        yield from reversed(lines)
    if carry:
        yield carry


def collection_history(path):
    """One record per recent acquisition, restricted to its next-day target."""
    if not path.exists():
        return []
    groups = {}
    with path.open("rb") as f:
        for line in recent_lines(f):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            stamp = datetime.fromisoformat(row["run_at"]).astimezone(data.SITE_TZ)
            target = stamp.date()+timedelta(days=1)
            name = row["source"]
            if row["target_day"] != target.isoformat() or name not in nwp_sync.ALL_SOURCES:
                continue
            if stamp not in groups and len(groups) == 30:
                break
            group = groups.setdefault(stamp, Counter())
            group["checked"] += 1
            if row["status"] == "ok":
                group["ok"] += 1
                group[name] += 1
            if row["action"] == "downloaded":
                group["downloads"] += 1
    return [dict(time=t.isoformat(timespec="seconds"), checked=g["checked"], ok=g["ok"],
                 downloaded=g["downloads"], counts=[g[name] for name in nwp_sync.ALL_SOURCES])
            for t, g in sorted(groups.items())]


def operations(root, snapshot):
    history = collection_history(root/"nwp_sync/status.jsonl")
    forecast = snapshot["forecast"]
    path = root/"fleet-dashboard"/"forecast-log.json"
    previous = json.loads(path.read_bytes()) if path.exists() else []
    previous = [dict(time=r["time"], target=r["target"], ready=r["ready"]) for r in previous]
    log = deque(previous, maxlen=30)
    time = forecast["generated"] if forecast else snapshot["checked"]
    record = dict(time=time, target=snapshot["target"], ready=forecast is not None)
    if not log or log[-1] != record:
        log.append(record)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(list(log)))
    tmp.replace(path)
    return dict(collections=history, forecasts=list(log))


def write_shards(directory, units):
    """Keep the full exports for existing tabs, split new requests by lead and month."""
    def write(name, payload):
        (directory / f"{name}.json").write_text(
            json.dumps(payload, allow_nan=False, separators=(",", ":")))

    for task in ("ultra", "medium"):
        for lead, history in json.loads((directory / f"{task}.json").read_bytes()).items():
            if not lead.isdecimal():
                raise ValueError("Invalid lead")
            write(f"{task}-{lead}", {lead: history})

    # A fresh anonymous ordering must never be merged into an older open tab.
    batch = token_hex(12)
    months = {}
    for day in sorted(units):
        month = datetime.fromisoformat(day).strftime("%Y-%m")
        months.setdefault(month, {})[day] = units[day]
    latest = max(months)
    for month, rows in months.items():
        if month != latest:
            write(f"units-{month}", dict(batch=batch, rows=rows))
    write("units-index", dict(batch=batch, dates=sorted(units), rows=months[latest]))


def export(directory, static=False):
    from windpower.fleet import dashboard
    root = Path("runs")
    STATE.mkdir(parents=True, exist_ok=True)
    directory.mkdir(parents=True, exist_ok=True)
    def save(path, payload):
        path.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")))
    if static:
        days = json.loads((directory/"day.json").read_bytes())["1"]
        units, insights = build_static(root, dashboard.RUNS["day"], days)
        save(directory/"units.json", units)
        write_shards(directory, units)
        save(directory/"insights.json", insights)
        model, config, _, _ = live.build_model()
        records = reference_days(model, config)
        save(STATE/"reference.json", dict(records=records, check=recommendation_check(records)))
    else:
        payload = json.loads((directory/"data.json").read_bytes())
        ref = STATE/"reference.json"
        if payload["forecast"] and ref.exists():
            wind = next(s for s in payload["sources"] if s["name"] == "gfs_18z")
            speed = [v for h,v in wind["points"] if 0 <= h < 24]
            reference = json.loads(ref.read_bytes())
            target = datetime.fromisoformat(payload["target"]).date()
            payload["advice"] = recommend(reference["records"], target, speed)
            if payload["advice"]:
                payload["advice"]["check"] = reference["check"]
        payload["operations"] = operations(root, payload)
        save(directory/"data.json", payload)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--static", action="store_true")
    args = parser.parse_args()
    export(args.directory, args.static)

"""WindDesk handoff for the existing daily seven-source collector."""
from datetime import datetime, timedelta
import json
from pathlib import Path

from windpower.fleet import nwp_sync as sync
from windpower.fleet.ifs_oper_archive import GRID


def next_run(now):
    for hour, minute in [(5, 0), (7, 30), (8, 15), (8, 30)]:
        stamp = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if stamp > now:
            return stamp
    return (now+timedelta(days=1)).replace(hour=5, minute=0, second=0, microsecond=0)


def gfs_request(summary, target):
    spec = sync.SOURCE_REGISTRY["gfs_18z"]
    issued, start, cutoff = sync.day_times(target, 18)
    slots = {s["lead"]: s for s in summary["slots"] if s["source"] == spec.name
             and s["target_day"] == target.isoformat()}
    hours, arrivals = [], []
    for lead in spec.leads:
        slot = slots.get(lead)
        if not slot or slot["status"] != "ok" or not slot.get("received_at"):
            return None
        received = datetime.fromisoformat(slot["received_at"])
        if not issued <= received <= cutoff or datetime.fromisoformat(slot["issued_at"]) != issued:
            return None
        status, row, _ = sync.inspect_cached_tile(spec, target, lead)
        if status != "ok" or datetime.fromisoformat(row["issued"]) != issued:
            return None
        u, v = sync._check_wind(spec, row, target, lead)[1, 1]
        valid = issued + timedelta(hours=lead)
        if valid != start + timedelta(hours=len(hours)):
            raise ValueError("Invalid GFS lead grid")
        hours.append(dict(valid_at=valid.isoformat(), u100=float(u), v100=float(v)))
        arrivals.append(received)
    if len(hours) != 24:
        return None
    return dict(station="QK", source="GFS_18Z", grid=list(GRID), target_day=str(target),
                issued_at=issued.isoformat(), received_at=max(arrivals).isoformat(), hours=hours)


def collect(predict, *, dry_run=False, sources=None):
    today = sync.today_cst()
    target = today + timedelta(days=1)
    summary = sync.sync_window(sync.default_targets(today), sources=sources, today=today,
                               primary_target=target, dry_run=dry_run, mode="incremental")
    if dry_run:
        return summary
    result = {"target": str(target), "counts": summary["counts"], "forecast": False}
    request = gfs_request(summary, target)
    if request:
        forecast = predict(request)
        directory = Path("output") / str(target)
        directory.mkdir(exist_ok=True, parents=True)
        for filename, obj in (("request.json", request), ("forecast.json", forecast)):
            tmp = directory / (filename+".tmp")
            tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            tmp.replace(directory / filename)
        result["forecast"] = True
    return result

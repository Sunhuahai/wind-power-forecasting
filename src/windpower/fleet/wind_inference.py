"""Portable ten-turbine inference. Python 3.10+, standard library only."""
import math
from datetime import date, datetime, timedelta, timezone

from .confidence import difference, reliability

BJ = timezone(timedelta(hours=8))
NAMES = {"LightGBM": "风速梯度树", "Spline": "风速样条曲线"}


def _tree(node, row):
    while isinstance(node, list):
        feature, threshold, left, right = node
        node = left if row[feature] <= threshold else right
    return node


def _spline(model, row):
    edges = model["edges"]
    speed = min(max(row[0], edges[0]), edges[-1])
    i = next(j for j, edge in enumerate(edges[1:]) if speed <= edge)
    t = (speed-edges[i]) / (edges[i+1]-edges[i])
    a, b, c = model["pieces"][i]
    return (a*t+b)*t+c+sum(w*v for w, v in zip(model["linear"], row[1:]))


def curves(model, uv):
    """Convert ordered hourly (u100, v100) pairs in m/s to fleet mean MW."""
    out = {k: [] for k in NAMES}
    for h, (u, v) in enumerate(uv):
        phase = h * (2*math.pi/24)
        row = [math.hypot(u, v), u, v, math.sin(phase), math.cos(phase)]
        values = [sum(_tree(tree, row) for tree in model["trees"]), _spline(model["spline"], row)]
        for key, kw in zip(NAMES, values):
            out[key].append(round(max(0, min(kw, model["cap_kw"]))/1000, 3))
    return out


def _time(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Timestamp requires a UTC offset")
    return dt.astimezone(BJ)


def predict(request, model):
    """Accept one ordered GFS 18Z batch. All timestamps must include UTC offsets."""
    target = date.fromisoformat(request["target_day"])
    start = datetime.combine(target, datetime.min.time(), BJ)
    issue = start - timedelta(hours=22)
    cutoff = start - timedelta(hours=15, minutes=15)
    if request["station"] != "QK" or request["source"] != "GFS_18Z" or request["grid"] != model["grid"]:
        raise ValueError("Unsupported station, source or grid")
    if issue.date() <= date.fromisoformat(model["train_end"]):
        raise ValueError("Target overlaps training or embargo")
    if _time(request["issued_at"]) != issue or not issue <= _time(request["received_at"]) <= cutoff:
        raise ValueError("Wrong cycle or receipt outside the permitted window")
    uv = []
    for i, point in enumerate(request["hours"]):
        if _time(point["valid_at"]) != start + timedelta(hours=i):
            raise ValueError("Missing, duplicate or unordered valid hour")
        pair = (point["u100"], point["v100"])
        if any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 150 for v in pair):
            raise ValueError("Invalid 100 m wind component")
        uv.append(pair)
    if len(uv) != 24:
        raise ValueError("Require 24 hours")
    series = curves(model, uv)
    gap = difference(*series.values())
    confidence = reliability(model["calibration"], gap)
    selected = request.get("algorithm", "all")
    if selected not in (*NAMES, "all"):
        raise ValueError("Unknown algorithm")
    minutes = request.get("minutes", 60)
    if type(minutes) is not int or minutes not in (15, 60):
        raise ValueError("Expected 15 or 60 minutes")
    return dict(target_day=str(target), task="day", scope="fleet_sum", unit="MW", minutes=minutes,
                method="hourly" if minutes == 60 else "hourly_hold",
                stamps=[(start+timedelta(minutes=i)).isoformat() for i in range(0, 1440, minutes)],
                disagreement_mw=round(gap, 3), event="GX_10min_proxy_ge_60pct",
                forecasts={k: dict(name=NAMES[k], confidence=confidence[k],
                                   power=[v for v in seq for _ in range(60//minutes)])
                           for k, seq in series.items() if selected in ("all", k)})

"""Portable ten-turbine inference. Python 3.10+, standard library only."""
import json
import math
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import median

BJ = timezone(timedelta(hours=8))
NAMES = {"LightGBM": "风速梯度树", "Spline": "风速样条曲线"}


def difference(a, b):
    if not a or len(a) != len(b) or not all(math.isfinite(x) for x in (*a, *b)):
        raise ValueError("Expected two aligned finite power curves")
    return sum(abs(x-y) for x, y in zip(a, b)) / len(a)


def calibrate(records):
    """Each record contains the precomputed MW disagreement and per-model pass flags."""
    if not records:
        raise ValueError("No complete calibration days")
    split = median(d for d, _ in records)
    keys = set(records[0][1])
    if not keys or any(not math.isfinite(d) or d < 0 or set(flags) != keys
                       or any(type(x) is not bool for x in flags.values()) for d, flags in records):
        raise ValueError("Invalid calibration history")

    def counts(group):
        return {"days": len(group), "hits": {k: sum(flags[k] for _, flags in group) for k in sorted(keys)}}

    return {"split_mw": split, "all": counts(records),
            "groups": [counts([(d, f) for d, f in records if (d >= split) == high])
                       for high in (False, True)]}


def reliability(table, disagreement_mw):
    if not math.isfinite(disagreement_mw) or disagreement_mw < 0:
        raise ValueError("Invalid curve disagreement")
    high = disagreement_mw >= table["split_mw"]
    group = table["groups"][int(high)]
    label = "较大" if high else "较小"
    if group["days"] < 30:
        group, label = table["all"], "全样本"
    n = group["days"]
    return {k: dict(days=n, hits=hits, group=label, probability=round(hits/n, 4) if n >= 30 else None)
            for k, hits in group["hits"].items()}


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


def predict(request, model=None):
    """Accept one ordered GFS 18Z batch. All timestamps must include UTC offsets."""
    if model is None:
        model = json.loads(Path(__file__).with_name("model.json").read_text(encoding="utf-8"))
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


if __name__ == "__main__":
    try:
        payload = Path(sys.argv[1]).read_bytes() if len(sys.argv) > 1 else sys.stdin.buffer.read()
        print(json.dumps(predict(json.loads(payload)), allow_nan=False))
    except (ValueError, TypeError, KeyError, OSError, OverflowError, AttributeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        sys.exit(2)

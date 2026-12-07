"""F01 单机 D+1 流程实验：区域 GFS 历史预报与十分钟 SCADA，仅训练及验证。"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from windpower.data.quality_scada import parse_number
from windpower.evaluation.scada_scores import basic_metrics

WIND = "wind_speed_80m_previous_day2"
DIRECTION = "wind_direction_80m_previous_day2"
SOURCE = ("https://previous-runs-api.open-meteo.com/v1/forecast?latitude=23&longitude=108"
          "&start_date=2023-12-10&end_date=2024-12-11"
          f"&hourly={WIND},{DIRECTION}&models=gfs_seamless&wind_speed_unit=ms&timezone=GMT")


def run(scada, archive):
    cfg = json.loads(Path("configs/f01_experiment.json").read_text())
    semantics = json.loads(Path("configs/f01_data_semantics.json").read_text())
    local = ZoneInfo(semantics["declared_semantics"]["timezone"])
    start, validation = map(datetime.fromisoformat, cfg["splits"]["train"])
    end = datetime.fromisoformat(cfg["splits"]["validation"][1])
    digest = hashlib.sha256(scada.read_bytes()).hexdigest()
    if digest != cfg["dataset"]["file_sha256"]:
        raise ValueError("Unregistered F01 input")
    powers = {}
    with scada.open(encoding="gb18030", newline="") as f:
        for row in csv.DictReader(f):
            t = datetime.strptime(row["统计时间"], "%Y/%m/%d %H:%M")
            if t >= end:
                break  # 已审计的源文件为时间升序；到测试边界即结束
            if t >= start:
                powers[t] = parse_number(row["平均网侧有功功率(kW)"])[0]

    raw = archive.read_bytes()
    data = json.loads(raw)
    h = data["hourly"]
    if (data["utc_offset_seconds"] != 0 or data["hourly_units"][WIND] != "m/s"
            or abs(data["latitude"]-23) > .25 or abs(data["longitude"]-108) > .25):
        raise ValueError("Unexpected forecast point, timezone or units")
    weather = {}
    for stamp, speed, direction in zip(h["time"], h[WIND], h[DIRECTION], strict=True):
        if speed is not None and direction is not None:
            utc = datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc)
            weather[utc.astimezone(local).replace(tzinfo=None)] = (speed, np.deg2rad(direction))

    features, actual, times = [], [], []
    excluded = Counter()
    for t, y in powers.items():
        history = powers.get(t - timedelta(days=2))
        if y is None or history is None:
            excluded["missing_label_or_48h_history"] += 1
            continue
        wind = weather.get(t.replace(minute=0))
        if wind is None:
            excluded["missing_nwp"] += 1
            continue
        speed, angle = wind
        clock = 2*np.pi*(t.hour+t.minute/60)/24
        features.append([history, np.sin(clock), np.cos(clock), speed, speed**2,
                         speed*np.sin(angle), speed*np.cos(angle)])
        actual.append(y)
        times.append(t)
    x, y = np.asarray(features), np.asarray(actual)
    train = np.array([t < validation for t in times])
    val = ~train
    days = defaultdict(list)
    for i, t in enumerate(np.asarray(times)[val]):
        days[t.date()].append(i)
    complete = [idx for idx in days.values() if len(idx) == 144]
    scale = max(p for t, p in powers.items() if t < validation and p is not None)
    if not complete or not np.any(train):
        raise ValueError("Missing training samples or complete paired validation days")
    results = {}
    for name, columns in (("scada", 3), ("scada_and_regional_gfs", 7)):
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(x[train, :columns], y[train])
        pred = model.predict(x[val, :columns])
        truth = y[val]
        relative = (pred-truth)/np.maximum(truth, .2*scale)
        results[name] = dict(**basic_metrics(truth, pred),
                             proxy_daily_accuracy=mean(1-np.sqrt(np.mean(relative[idx]**2))
                                                      for idx in complete))
    return dict(scada_sha256=digest, archive_sha256=hashlib.sha256(raw).hexdigest(),
                source_url=SOURCE, returned_point=[data["latitude"], data["longitude"]],
                archive_hours=len(h["time"]), available_wind_hours=len(weather),
                excluded=dict(excluded), train_rows=int(train.sum()), validation_rows=int(val.sum()),
                validation_days=len(days), complete_proxy_days=len(complete),
                validation_start=str(validation), validation_end_exclusive=str(end),
                training_power_max_kw=scale, results_kw=results, GX_policy_accuracy=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scada", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.scada, args.archive), indent=2))

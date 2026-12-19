"""Build a causal V7 rolling input slice from historical SCADA + NWP archives.

This is a development-time builder for simulating a real issue on a validation
date when no live site SCADA feed is connected.  It never reads the locked test
split: targets are restricted to the registered validation window.  Power,
nacelle and reference fields strictly after the simulated issue time are written
as NaN; issued rolling weather features are publication-causal via the project
loaders.  The resulting slice can be passed to
``python -m windpower.fleet.champion_portable predict`` without a database.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, time, timedelta
import hashlib
import json
from pathlib import Path

import numpy as np

from windpower.data.scada_grid import STEP_MINUTES, STEPS_PER_DAY
from windpower.fleet import experiment
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.experiment_products import ULTRA_LEADS
from windpower.fleet.ultra_joint import PHYSICAL_LAGS, WEATHER_REFERENCES

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/v7_us_01_ifs_spatial_3x3_rolling.json"


def build_live_slice(target: date, issue_time: time, output: Path) -> dict:
    cfg = parse_experiment_config(CONFIG.read_bytes())
    windows = cfg.windows
    if not windows.validation_start <= target < windows.validation_end_exclusive:
        raise ValueError("仅允许在已登记的验证窗内模拟起报，避免误读锁定测试集")
    if not (time.min <= issue_time <= time(20, 0)):
        raise ValueError("模拟起报时间须在该验证日 00:00–20:00 之间，确保 240 分钟预报落于同一验证目标日")
    data = cfg.document["data"]
    left = datetime.combine(target - timedelta(days=2), time.min)
    right = datetime.combine(target + timedelta(days=1), time.min)
    power, grid, _ = experiment._load_power(data, left, right, False)
    weather_all, weather_hash, options, _ = experiment._load_ultra_inputs(cfg, grid, left, right)
    physical = options["physical"]
    lags = list(cfg.document["product"]["lags"])
    horizons = np.asarray(ULTRA_LEADS) // STEP_MINUTES
    physical_lags = [int(np.max(PHYSICAL_LAGS[name])) for name in physical
                     if name not in WEATHER_REFERENCES]
    max_lag = int(max([*lags, *physical_lags]))
    issue_dt = datetime.combine(target, issue_time)
    # Time axis contains exactly the strictly-pre-issue lag window, the issue
    # timestamp, and the 24 future target steps (up to 240 minutes).
    times = [issue_dt + timedelta(minutes=STEP_MINUTES * (index - max_lag))
             for index in range(max_lag + 1 + len(horizons))]
    positions = [int((stamp - left).total_seconds() // (STEP_MINUTES * 60)) for stamp in times]
    if min(positions) < 0 or max(positions) >= len(power):
        raise ValueError("模拟起报所需历史窗超出本地加载范围")
    if weather_all.shape[0] != len(power) or weather_all.shape[1:] != (len(horizons), 18):
        raise ValueError("V7 滚动气象特征形状不符")
    if physical["nacelle"].shape != power.shape or physical["gfs_reference"].shape != (len(power),) \
            or physical["ifs_reference"].shape != (len(power),):
        raise ValueError("V7 历史物理输入形状不符")
    count = len(times)
    power_slice = np.full((count, power.shape[1]), np.nan, dtype=np.float64)
    nacelle_slice = np.full((count, power.shape[1]), np.nan, dtype=np.float64)
    gfs_reference = np.full(count, np.nan, dtype=np.float64)
    ifs_reference = np.full(count, np.nan, dtype=np.float64)
    for index, (stamp, position) in enumerate(zip(times, positions, strict=True)):
        if stamp < issue_dt:
            power_slice[index] = power[position]
            nacelle_slice[index] = physical["nacelle"][position]
            gfs_reference[index] = physical["gfs_reference"][position]
            ifs_reference[index] = physical["ifs_reference"][position]
        elif stamp == issue_dt:
            # Issue-time NWP references are known at the issue, not future SCADA.
            gfs_reference[index] = physical["gfs_reference"][position]
            ifs_reference[index] = physical["ifs_reference"][position]
    issue_position = positions[max_lag]
    weather_slice = np.asarray(weather_all[issue_position][None, :, :], dtype=np.float64)
    time_strings = np.asarray([stamp.strftime("%Y-%m-%d %H:%M") for stamp in times])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        time=time_strings,
        issue_time=np.asarray([issue_dt.strftime("%Y-%m-%d %H:%M")]),
        power=power_slice,
        nacelle=nacelle_slice,
        gfs_reference=gfs_reference,
        ifs_reference=ifs_reference,
        weather=weather_slice,
        target_day=np.asarray(target.isoformat()),
    )
    metadata = {
        "kind": "simulated_live_issue_history_scada_nwp",
        "target_day": target.isoformat(),
        "issue_at": issue_dt.strftime("%Y-%m-%d %H:%M"),
        "issue_index": max_lag,
        "future_steps": len(horizons),
        "leads_minutes": list(ULTRA_LEADS),
        "causal_policy": {
            "power_nacelle_after_issue": "NaN",
            "gfs_ifs_reference_after_issue": "NaN",
            "issue_reference_known_at_issue": True,
            "weather_publication_causal": True,
            "source": "historical per-turbine SCADA + rolling NWP archives",
        },
        "validation_window_only": True,
        "test_unlocked": False,
        "weather_columns": 18,
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "weather_hash": weather_hash,
        "data_archive_sha256": data["scada"]["archive_sha256"],
        "no_live_site_feed": True,
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=date.fromisoformat, required=True)
    parser.add_argument("--issue", type=time.fromisoformat, default=time(12, 0))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build_live_slice(args.target, args.issue, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

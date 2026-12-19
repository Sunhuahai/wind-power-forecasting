"""Compare the Rust Wind Atlas client with the repository's Python inference API.

This reads only the model JSON and forecast/SCADA examples supplied on the
command line. It never opens the held-out test split or downloads data.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import subprocess
import sys

from windpower.fleet import wind_inference


def parse_stamp(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S")


def week_reference(model: dict, forecast: dict, received: datetime) -> dict:
    hourly = forecast["hourly"]
    start = received.replace(hour=0, minute=0, second=0, microsecond=0)
    if forecast["utc_offset_seconds"] != 28800:
        raise ValueError("Forecast timezone is not UTC+8")
    if (forecast["hourly_units"].get("wind_speed_100m") != "m/s"
            or forecast["hourly_units"].get("wind_direction_100m") != "°"):
        raise ValueError("Unexpected forecast units")
    times = hourly["time"]
    if len(times) != 192:
        raise ValueError("Expected 192 hourly rows")
    days = []
    for d in range(1, 8):
        uv = []
        speed = []
        for i in range(24):
            k = 24 * d + i
            expected = (start + timedelta(hours=k)).strftime("%Y-%m-%dT%H:%M")
            if times[k] != expected:
                raise ValueError("Forecast timestamps are stale, unordered or misaligned")
            ws = hourly["wind_speed_100m"][k]
            direction = hourly["wind_direction_100m"][k]
            if ws is None or direction is None:
                raise ValueError("Missing wind value")
            angle = float(direction) * math.pi / 180.0
            uv.append((-float(ws) * math.sin(angle), -float(ws) * math.cos(angle)))
            speed.append(ws)
        curves = wind_inference.curves(model["day"] if d == 1 else model["medium"][d - 1], uv)
        days.append(dict(date=times[24 * d][:10], tree=curves["LightGBM"],
                         spline=curves["Spline"], speed=speed))
    return dict(received=received.strftime("%Y-%m-%d %H:%M:%S"), days=days)


def ultra_reference(bundle: dict, rows: list[tuple[datetime, float]]) -> dict:
    if len(rows) < 12:
        raise ValueError("Need at least 12 rows")
    issue = rows[-1][0]
    window = [value for _, value in rows[-12:]]
    trees = []
    for step in bundle["ultra"]:
        raw = sum(wind_inference._tree(tree, window) for tree in step)
        trees.append(round(max(0.0, min(raw, 52.16)), 3))
    times = [(issue + timedelta(minutes=10 * i)).strftime("%m-%d %H:%M") for i in range(1, 25)]
    return dict(issue=issue.strftime("%Y-%m-%d %H:%M:%S"), tree=trees,
                last=window[-1], times=times)


def read_scada_csv(path: Path) -> list[tuple[datetime, float]]:
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["time", "power_mw"]:
            raise ValueError("CSV header must be time,power_mw")
        for row in reader:
            if not row.get("time") or not row.get("power_mw"):
                raise ValueError("Incomplete CSV row")
            rows.append((datetime.strptime(row["time"].strip(), "%Y-%m-%d %H:%M"),
                         float(row["power_mw"])))
    return rows


def max_difference(expected, actual, path="") -> tuple[float, str]:
    if isinstance(expected, dict):
        if set(expected) != set(actual):
            raise AssertionError(f"Key mismatch at {path}: {sorted(expected)} != {sorted(actual)}")
        best, where = 0.0, path
        for key in expected:
            value, spot = max_difference(expected[key], actual[key], f"{path}.{key}")
            if value > best:
                best, where = value, spot
        return best, where
    if isinstance(expected, list):
        if len(expected) != len(actual):
            raise AssertionError(f"Length mismatch at {path}: {len(expected)} != {len(actual)}")
        best, where = 0.0, path
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            value, spot = max_difference(left, right, f"{path}[{index}]")
            if value > best:
                best, where = value, spot
        return best, where
    if isinstance(expected, str) or isinstance(actual, str):
        if expected != actual:
            raise AssertionError(f"Value mismatch at {path}: {expected!r} != {actual!r}")
        return 0.0, path
    diff = abs(float(expected) - float(actual))
    return diff, path


def run_binary(binary: Path, args: list[str]) -> dict:
    result = subprocess.run([str(binary), *args], check=True, text=True, capture_output=True)
    return json.loads(result.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--forecast", type=Path)
    parser.add_argument("--at", help="Beijing issue/receive time, YYYY-MM-DD HH:MM:SS")
    parser.add_argument("--ultra", type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    args = parser.parse_args()
    model_path = args.models or args.binary.parent / "models.json"
    bundle = json.loads(model_path.read_bytes())
    if not args.forecast and not args.ultra:
        parser.error("Supply --forecast and/or --ultra")
    reports = []
    if args.forecast:
        raw = json.loads(args.forecast.read_bytes())
        at = parse_stamp(args.at) if args.at else datetime.now()
        reference = week_reference(bundle, raw, at)
        # Use the binary's own receive stamp date unless --at pinned it.
        binary_args = ["--week", str(args.forecast)]
        if args.at:
            binary_args += ["--at", args.at]
        actual = run_binary(args.binary, binary_args)
        if not args.at:
            received = parse_stamp(actual["received"])
            reference = week_reference(bundle, raw, received)
        diff, where = max_difference(reference, actual)
        if diff > args.tolerance:
            raise AssertionError(f"Week output differs at {where}: {diff}")
        reports.append(f"week days=7 max_abs_diff={diff:.3g} ({where})")
    if args.ultra:
        rows = read_scada_csv(args.ultra)
        reference = ultra_reference(bundle, rows)
        binary_args = ["--ultra", str(args.ultra)]
        if args.at:
            binary_args += ["--at", args.at]
        actual = run_binary(args.binary, binary_args)
        diff, where = max_difference(reference, actual)
        if diff > args.tolerance:
            raise AssertionError(f"Ultra output differs at {where}: {diff}")
        reports.append(f"ultra steps=24 max_abs_diff={diff:.3g} ({where})")
    print("; ".join(reports))
    return 0


if __name__ == "__main__":
    sys.exit(main())

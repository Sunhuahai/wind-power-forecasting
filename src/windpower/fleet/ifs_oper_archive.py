"""Resumable D+1 archive of ECMWF Open Data operational 12Z/18Z 100 m wind.

Run with uv run --with eccodes --with "httpx[socks]" python -m windpower.fleet.ifs_oper_archive.
Only point-neighbourhood summaries and object provenance are persisted.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
import re
from time import sleep

import numpy as np

from windpower.fleet.data import DAY, GFS_CONTEXT_HOURS, day_times
from windpower.fleet.ifs_oper_store import canonical_bytes, publish_snapshot, read_snapshot

STORE = "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"
FALLBACK_STORE = "https://data.ecmwf.int/forecasts"
CACHE = Path("runs/ifs_oper_12z")
AIFS_CACHE = Path("runs/aifs_single_12z")
AIFS_18Z_CACHE = Path("runs/aifs_single_18z")
GRID = (24.75, 109.75)
# Target midnight is +28h. The two outer native hours bracket the 24 target hours.
LEADS = tuple(range(27, 52, 3))
AIFS_LEADS = tuple(range(24, 55, 6))
# 18Z D-2 run: f018/f024 sit before target midnight UTC D-1 16Z and f048 after UTC D 16Z.
AIFS_18Z_LEADS = (18, 24, 30, 36, 42, 48)
SOURCES = {"ifs": date(2024, 3, 7), "aifs-single": date(2025, 2, 27),
           "aifs-single-18z": date(2025, 2, 27)}
TRAIN_START = date(2023, 12, 11)
VALIDATION_STOP = date(2026, 4, 20)

# model key -> (S3 model directory, cycle, cache attribute, lead attribute)
MODEL_SPECS = {
    "ifs": ("ifs", 12, "CACHE", "LEADS"),
    "aifs-single": ("aifs-single", 12, "AIFS_CACHE", "AIFS_LEADS"),
    "aifs-single-18z": ("aifs-single", 18, "AIFS_18Z_CACHE", "AIFS_18Z_LEADS"),
}


class LateObjectError(ValueError):
    """S3 object Last-Modified passed the D-1 08:45 CST causal cutoff."""

    def __init__(self, message, modified):
        super().__init__(message)
        self.modified = modified


def _model_spec(model):
    try:
        return MODEL_SPECS[model]
    except KeyError as exc:
        raise ValueError("Unknown ECMWF operational model") from exc


def model_cycle(model):
    return _model_spec(model)[1]


def archive_settings(model):
    _, _, cache_name, leads_name = _model_spec(model)
    return globals()[cache_name], globals()[leads_name]


def object_key(target, lead, model="ifs"):
    s3_model, cycle, _, _ = _model_spec(model)
    issued, _, _ = day_times(target, cycle)
    stamp = issued.strftime("%Y%m%d")
    return f"{stamp}/{cycle:02d}z/{s3_model}/0p25/oper/{stamp}{cycle:02d}0000-{lead}h-oper-fc"


def wind_ranges(index, target, lead, model="ifs"):
    s3_model, cycle, _, _ = _model_spec(model)
    issued, _, _ = day_times(target, cycle)
    fields = {}
    for line in index.splitlines():
        row = json.loads(line)
        name = row["param"]
        if name not in ("100u", "100v"):
            continue
        if (row["date"] != issued.strftime("%Y%m%d") or row["time"] != f"{cycle:02d}00"
                or row["type"] != "fc" or row["stream"] != "oper" or row["levtype"] != "sfc"
                or row["class"] != ("od" if s3_model == "ifs" else "ai")
                or int(row["step"]) != lead or name in fields):
            raise ValueError("Mismatched or duplicate ECMWF operational field")
        start, size = row["_offset"], row["_length"]
        if start < 0 or not 0 < size <= 8_000_000:
            raise ValueError("Unexpected ECMWF range size")
        fields[name] = (start, start + size - 1)
    if not _valid_ranges(fields):
        raise ValueError("Missing or overlapping ECMWF 100 m wind")
    return fields


def decode_tile(message, target, lead, component, model="ifs"):
    import eccodes as ec

    cycle = model_cycle(model)
    issued, _, _ = day_times(target, cycle)
    handle = ec.codes_new_from_message(message)
    try:
        expected = dict(dataDate=int(issued.strftime("%Y%m%d")), dataTime=cycle * 100, step=lead,
                        typeOfLevel="heightAboveGround", level=100, Ni=1440, Nj=721, scanningMode=0,
                        latitudeOfFirstGridPointInDegrees=90., iDirectionIncrementInDegrees=.25,
                        jDirectionIncrementInDegrees=.25, totalLength=len(message))
        if (any(ec.codes_get(handle, k) != v for k, v in expected.items())
                or ec.codes_get(handle, "shortName") not in (component, component[-1])):
            raise ValueError("Unexpected GRIB time, component or grid")
        centre = ec.codes_grib_find_nearest(handle, *GRID)[0]
        if (centre["lat"], centre["lon"]) != GRID:
            raise ValueError("ECMWF grid differs from registered grid")
        indices = centre["index"] + np.arange(-1, 2)[:, None] * 1440 + np.arange(-1, 2)
        values = np.asarray(ec.codes_get_elements(handle, "values", indices.ravel().tolist()))
        if not np.isfinite(values).all() or np.max(abs(values)) > 150:
            raise ValueError("Missing or invalid ECMWF wind vector")
        return values.reshape(3, 3)
    finally:
        ec.codes_release(handle)


def _fetch_tile_from_store(client, store, target, lead, model):
    issued, _, cutoff = day_times(target, model_cycle(model))
    key = object_key(target, lead, model)
    index = client.get(f"{store}/{key}.index").raise_for_status()
    ranges = wind_ranges(index.content, target, lead, model)
    version = None
    tiles, digests = [], {}
    for name in ("100u", "100v"):
        start, end = ranges[name]
        headers = {"Range": f"bytes={start}-{end}"}
        with client.stream("GET", f"{store}/{key}.grib2", headers=headers) as response:
            response.raise_for_status()
            if response.status_code != 206 or not response.headers["Content-Range"].startswith(f"bytes {start}-{end}/"):
                raise ValueError("ECMWF object did not honour requested byte range")
            modified = parsedate_to_datetime(response.headers["Last-Modified"])
            etag = response.headers["ETag"]
            if modified > cutoff:
                raise LateObjectError(f"ECMWF object published after cutoff: {modified}", modified)
            if modified < issued:
                raise ValueError(f"ECMWF object outside publication window: {modified}")
            if version is not None and version != (etag, modified):
                raise ValueError("ECMWF object changed between ranges")
            version = (etag, modified)
            message = response.read()
        if len(message) != end - start + 1:
            raise ValueError("Truncated GRIB message")
        tiles.append(decode_tile(message, target, lead, name, model))
        digests[name] = hashlib.sha256(message).hexdigest()
    return {"key": key, "issued": issued.isoformat(), "modified": modified.isoformat(), "etag": etag,
            "ranges": ranges, "sha256": digests, "grid": GRID, "wind": np.stack(tiles, axis=-1).tolist()}


def fetch_tile(client, target, lead, model="ifs"):
    for store in (STORE, FALLBACK_STORE):
        try:
            return _fetch_tile_from_store(client, store, target, lead, model)
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if store == STORE and status in (429, 500, 502, 503, 504):
                continue
            raise


def tile_path(target, lead, model="ifs"):
    cache, _ = archive_settings(model)
    return cache / target.isoformat() / f"{lead:03d}.json"


def download(client, target, lead, model="ifs"):
    import httpx

    path = tile_path(target, lead, model)
    for attempt in range(4):
        try:
            row = fetch_tile(client, target, lead, model)
            break
        except httpx.HTTPError as exc:
            if attempt == 3 or (isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 404):
                raise
            sleep(3 * 2 ** attempt)
    path.parent.mkdir(parents=True, exist_ok=True)
    checked_wind(row, target, lead, model)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(row, allow_nan=False))
    tmp.replace(path)
    return row


def _valid_ranges(ranges):
    if not isinstance(ranges, dict) or set(ranges) != {"100u", "100v"}:
        return False
    for span in ranges.values():
        if (not isinstance(span, (list, tuple)) or len(span) != 2
                or any(type(offset) is not int for offset in span)
                or not 0 <= span[0] <= span[1] < span[0] + 8_000_000):
            return False
    first, second = sorted(ranges.values(), key=lambda span: span[0])
    return first[1] < second[0]


def checked_wind(row, target, lead, model="ifs"):
    cycle = model_cycle(model)
    issued, _, cutoff = day_times(target, cycle)
    _, leads = archive_settings(model)
    if (not TRAIN_START <= target or type(lead) is not int or lead not in leads
            or row["key"] != object_key(target, lead, model) or tuple(row["grid"]) != GRID
            or row["issued"] != issued.isoformat() or not row["etag"]
            or not issued <= datetime.fromisoformat(row["modified"]) <= cutoff
            or set(row["sha256"]) != {"100u", "100v"}
            or any(not re.fullmatch("[0-9a-f]{64}", v) for v in row["sha256"].values())
            or not _valid_ranges(row.get("ranges"))):
        raise ValueError(f"Invalid ECMWF {cycle}Z provenance for {target} f{lead:03d}")
    tile = np.asarray(row["wind"])
    if (tile.shape != (3, 3, 2) or tile.dtype.kind not in "fiu"
            or not np.isfinite(tile).all() or np.max(abs(tile.astype(float))) > 150):
        raise ValueError(f"Invalid ECMWF {cycle}Z tile")
    return tile


def _cached_tile(target, lead, model):
    path = tile_path(target, lead, model)
    try:
        row = json.loads(path.read_bytes())
        checked_wind(row, target, lead, model)
    except FileNotFoundError:
        return None
    except (ValueError, TypeError, KeyError, OverflowError, AttributeError) as exc:
        raise ValueError(f"Invalid ECMWF tile {path}: {exc}") from exc
    return row


def audit_cache(first, stop, model):
    """Read only completed files. Return newest-first gaps for resumable downloads."""
    if not TRAIN_START <= first < stop <= VALIDATION_STOP:
        raise ValueError("Invalid ECMWF archive period")
    _, leads = archive_settings(model)
    jobs, invalid = [], []
    complete = 0
    days = (stop - first).days
    for i in range(1, days + 1):
        target = stop - i * DAY
        before = len(jobs)
        for lead in leads:
            try:
                if _cached_tile(target, lead, model) is not None:
                    continue
            except ValueError as exc:
                invalid.append(str(exc))
            jobs.append((target, lead))
        complete += len(jobs) == before
    expected = days * len(leads)
    return jobs, {"model": model, "first": first.isoformat(), "stop": stop.isoformat(),
                  "expected_days": days, "complete_days": complete, "expected_tiles": expected,
                  "valid_tiles": expected - len(jobs), "missing_tiles": len(jobs) - len(invalid),
                  "invalid_tiles": len(invalid), "errors": invalid}


def freeze_archive(first, stop, model="ifs"):
    """Validate completed tiles and register their immutable snapshot in TimescaleDB."""
    if not TRAIN_START <= first < stop <= VALIDATION_STOP:
        raise ValueError("Invalid ECMWF archive period")
    _, leads = archive_settings(model)
    rows = []
    for i in range((stop - first).days):
        target = first + i * DAY
        for lead in leads:
            row = _cached_tile(target, lead, model)
            if row is not None:
                rows.append([target.isoformat(), lead, row])
    if not rows:
        raise ValueError("No ECMWF 12Z tiles to freeze")
    digest = hashlib.sha256(canonical_bytes(rows)).hexdigest()
    inserted = publish_snapshot(model, digest, rows)
    return {"snapshot": digest, "tiles": len(rows), "inserted": inserted}


def load_oper_context(snapshot, grid, first, stop, model="ifs", *, scalar_speed_interp=False,
                      spatial_mean_speed=False):
    """Return operational central U, V, speed. Missing leads never borrow another cycle."""
    if tuple(grid) != GRID or not TRAIN_START <= first < stop <= VALIDATION_STOP:
        raise ValueError("ECMWF operational only supports the registered validation grid and period")
    if spatial_mean_speed and model != "ifs":
        raise ValueError("ECMWF 12Z 3x3 spatial mean speed is registered only for IFS")
    _, leads = archive_settings(model)
    native = np.full(((stop - first).days, len(leads), 2), np.nan)
    scalar_speed = np.full(((stop - first).days, len(leads)), np.nan) \
        if scalar_speed_interp or spatial_mean_speed else None
    for stamp, lead, row in read_snapshot(model, snapshot):
        target = date.fromisoformat(stamp)
        if first <= target < stop:
            tile = checked_wind(row, target, lead, model)
            day, index = (target - first).days, leads.index(lead)
            native[day, index] = tile[1, 1]
            if spatial_mean_speed:
                speeds = np.hypot(tile[..., 0], tile[..., 1])
                finite = np.isfinite(speeds)
                if finite.any():
                    scalar_speed[day, index] = speeds[finite].mean()
            elif scalar_speed_interp:
                scalar_speed[day, index] = np.hypot(tile[1, 1, 0], tile[1, 1, 1])
    if not np.isfinite(native).any():
        raise ValueError("No overlapping ECMWF operational forecast data")
    # Local 00:00–23:00 starts at lead 40 - cycle (f028 for 12Z, f022 for 18Z).
    start_lead = 40 - model_cycle(model)
    step = leads[1] - leads[0]
    lower, part = np.divmod(np.arange(start_lead, start_lead + 24) - leads[0], step)
    before, after = native[:, lower], native[:, lower + (part > 0)]
    uv = before + (after - before) * (part[None, :, None] / step)
    out = np.full((len(native), len(GFS_CONTEXT_HOURS), 3), np.nan)
    out[:, 6:30, :2] = uv
    if scalar_speed is None:
        out[:, 6:30, 2] = np.hypot(uv[..., 0], uv[..., 1])
    else:
        speed_before, speed_after = scalar_speed[:, lower], scalar_speed[:, lower + (part > 0)]
        out[:, 6:30, 2] = speed_before + (speed_after - speed_before) * (part[None, :] / step)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=SOURCES, default="ifs")
    parser.add_argument("--first", type=date.fromisoformat)
    parser.add_argument("--stop", type=date.fromisoformat, default=VALIDATION_STOP)
    parser.add_argument("--workers", type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true", help="Report cache coverage without network or database")
    mode.add_argument("--freeze", action="store_true", help="Register cached tiles in local TimescaleDB")
    args = parser.parse_args()
    args.first = args.first or SOURCES[args.model]
    if not TRAIN_START <= args.first < args.stop <= VALIDATION_STOP or not 1 <= args.workers <= 12:
        parser.error("Require training/validation target days only and 1–12 workers")
    if args.freeze:
        print(json.dumps(freeze_archive(args.first, args.stop, args.model)))
        return
    jobs, report = audit_cache(args.first, args.stop, args.model)
    if args.audit:
        print(json.dumps(report))
        return
    for error in report["errors"]:
        print("Retrying", error, flush=True)
    print(f"Pending tiles: {len(jobs)}", flush=True)
    if not jobs:
        return
    import httpx

    failures = 0
    with httpx.Client(timeout=45) as client, ThreadPoolExecutor(args.workers) as pool:
        pending = {pool.submit(download, client, *job, args.model): job for job in jobs}
        for n, future in enumerate(as_completed(pending), 1):
            try:
                future.result()
            except Exception as exc:
                failures += 1
                print("Failed", *pending[future], repr(exc), flush=True)
            if n % 50 == 0 or n == len(jobs):
                print(f"Processed {n}/{len(jobs)}, failures {failures}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Copy fixed Open-Meteo IFS HRES runs to the private development database."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np

from scripts.import_fleet_gfs_d1 import (
    DAY, HOUR, add_target_window_arguments, confirmed_coordinates, day_times, local_database, target_window,
)
from scripts.run_fleet_scada_baseline import CONFIG

URI = "https://single-runs-api.open-meteo.com/v1/forecast"
VARIABLES = ("wind_speed_100m", "wind_direction_100m", "wind_speed_10m", "wind_direction_10m")
TABLE = "research_nwp.fleet_ifs_d1"
CREATE_TABLE = f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    target_day date PRIMARY KEY,
    issued_at timestamptz NOT NULL,
    valid_start timestamptz NOT NULL,
    response_sha256 text NOT NULL,
    hourly double precision[] NOT NULL,
    ingested_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    CHECK (cardinality(hourly) = 96 AND valid_start - issued_at = interval '28 hours')
)
"""


def archive_query(center, day):
    issued, valid, _ = day_times(day)
    query = urlencode(dict(latitude=center[0], longitude=center[1], models="ecmwf_ifs",
                           hourly=",".join(VARIABLES), run=issued.strftime("%Y-%m-%dT%H:%M"),
                           wind_speed_unit="ms", timezone="GMT", cell_selection="nearest", elevation="nan"))
    for attempt in range(4):
        try:
            with urlopen(URI + "?" + query, timeout=25) as response:
                body = response.read()
            break
        except (HTTPError, URLError, TimeoutError) as exc:
            if attempt == 3 or isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                if isinstance(exc, HTTPError):
                    raise ValueError(f"IFS archive HTTP {exc.code}: {exc.read().decode()[:300]}") from None
                raise
            time.sleep(2 ** attempt)
    source = json.loads(body)
    if source["utc_offset_seconds"] != 0:
        raise ValueError("IFS valid time axis must use UTC")
    hourly = source["hourly"]
    expected_first = issued.strftime("%Y-%m-%dT%H:%M")
    times = [(valid + i * HOUR).strftime("%Y-%m-%dT%H:%M") for i in range(24)]
    if hourly["time"][0] != expected_first or hourly["time"][28:52] != times:
        raise ValueError("IFS archive run or target-hour axis differs")
    units = source["hourly_units"]
    if [units[name] for name in VARIABLES] != ["m/s", "°", "m/s", "°"]:
        raise ValueError("Unexpected archived IFS wind units")
    values = np.column_stack(
        [np.array(hourly[name][28:52], dtype=float) for name in VARIABLES],
    )
    if values.shape != (24, 4) or not np.isfinite(values).all():
        raise ValueError("Missing IFS target wind value")
    if (values[:, ::2] < 0).any() or ((values[:, 1::2] < 0) | (values[:, 1::2] > 360)).any():
        raise ValueError("Unphysical IFS wind value")
    return day, issued, valid, hashlib.sha256(body).hexdigest(), values.ravel().tolist()


def load_ifs(first, end, *, allow_missing=False):
    start_day, end_day = first.date(), end.date()
    with local_database().connect() as connection, connection.connection.cursor() as cursor:
        rows = cursor.execute(f"""
            SELECT target_day, issued_at, valid_start, response_sha256, hourly FROM {TABLE}
            WHERE target_day >= %s AND target_day < %s ORDER BY target_day
        """, (start_day, end_day)).fetchall()
    expected = [start_day + i * DAY for i in range((end_day - start_day).days)]
    if not allow_missing and [row[0] for row in rows] != expected:
        raise ValueError(f"Incomplete IFS archive: {len(rows)}/{len(expected)} target days")
    if any((issued, valid) != day_times(day)[:2] for day, issued, valid, _, _ in rows):
        raise ValueError("IFS archive timestamps differ from registration")
    digest = hashlib.sha256(json.dumps(rows, default=str, separators=(",", ":")).encode()).hexdigest()
    weather = np.full((len(expected), 24, 4), np.nan)
    for day, _, _, _, hourly in rows:
        weather[(day - start_day).days] = np.array(hourly).reshape(24, 4)
    return weather.reshape(-1, 4), digest


def main(args):
    cfg = json.loads(CONFIG.read_text())
    coords = list(confirmed_coordinates(args.archive, cfg).values())
    center = tuple(float(x) for x in np.round(np.mean(coords, axis=0) * 20) / 20)
    first, end = target_window(args, cfg)
    if args.sample and not first <= args.sample < end:
        raise ValueError("Sample must lie in the registered windows")
    days = [args.sample] if args.sample else [first + i * DAY for i in range((end - first).days)]
    db = local_database()
    with db.begin() as connection:
        connection.exec_driver_sql("CREATE SCHEMA IF NOT EXISTS research_nwp")
        connection.exec_driver_sql(CREATE_TABLE)
    with db.connect() as connection, connection.connection.cursor() as cursor:
        existing = {row[0] for row in cursor.execute(
            f"SELECT target_day FROM {TABLE} WHERE target_day >= %s AND target_day <= %s",
            (days[0], days[-1]),
        )}
        if not args.sample and not existing:
            raise ValueError("Import and verify one IFS sample before requesting the full window")
        pending = [day for day in days if day not in existing]
        print(f"IFS archive: {len(existing)} stored days, {len(pending)} pending", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            batch = {pool.submit(archive_query, center, day): day for day in pending}
            failures = []
            for index, future in enumerate(as_completed(batch), 1):
                day = batch[future]
                try:
                    row = future.result()
                except (ValueError, OSError) as exc:
                    failures.append(day)
                    print(f"{day}: {exc}", flush=True)
                    continue
                cursor.execute(f"""
                    INSERT INTO {TABLE} (target_day, issued_at, valid_start, response_sha256, hourly)
                    VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING
                """, row)
                saved = cursor.execute(f"""
                    SELECT target_day, issued_at, valid_start, response_sha256, hourly
                    FROM {TABLE} WHERE target_day=%s
                """, (day,)).fetchone()
                if saved != row:
                    raise RuntimeError("Private IFS archive readback differs")
                connection.connection.commit()
                if index % 50 == 0 or index == len(pending):
                    print(f"IFS processed {index}/{len(pending)} days; {len(failures)} failures", flush=True)
    if failures:
        raise RuntimeError(f"IFS incomplete: {len(failures)} days failed")
    data, _ = load_ifs(datetime.combine(days[0], datetime.min.time()),
                       datetime.combine(days[-1] + DAY, datetime.min.time()))
    print(f"Verified {len(days)} IFS target days and {len(data)} hours", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_target_window_arguments(parser)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sample", type=date.fromisoformat)
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args())

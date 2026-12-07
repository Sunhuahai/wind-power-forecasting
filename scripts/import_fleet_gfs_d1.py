"""Load the registered ten-turbine D+1 public GFS replay into the local research DB."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, time as clock, timedelta
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener, urlopen
from xml.etree import ElementTree
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import numpy as np

from scripts.run_fleet_scada_baseline import CONFIG
from windpower.data.scada_f01 import sha256_of
from windpower.db.core import engine

SITE_TZ = ZoneInfo("Asia/Shanghai")
HOUR = timedelta(hours=1)
DAY = timedelta(days=1)
LEADS = tuple(range(28, 52))
BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
STORE = "https://dynamical-noaa-gfs.s3.us-west-2.amazonaws.com/noaa-gfs-forecast/v0.2.7.icechunk"
POINT_API = "https://api.dynamical.org/v1/forecasts"
VARIABLES = ("wind_u_100m", "wind_v_100m")
TABLE = "research_nwp.fleet_gfs_d1"
NOAA_OPENER = build_opener(ProxyHandler({}))
COLUMNS = "snapshot, grid_lat, grid_lon, issued_at, valid_at, public_at, grib_key, grib_etag, u100, v100"
CREATE_TABLE = f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    snapshot text NOT NULL,
    grid_lat double precision NOT NULL,
    grid_lon double precision NOT NULL,
    issued_at timestamptz NOT NULL,
    valid_at timestamptz NOT NULL,
    public_at timestamptz NOT NULL,
    grib_key text NOT NULL,
    grib_etag text NOT NULL,
    u100 double precision NOT NULL,
    v100 double precision NOT NULL,
    ingested_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (snapshot, grid_lat, grid_lon, valid_at),
    CHECK (valid_at > issued_at AND public_at >= issued_at)
)
"""


def confirmed_coordinates(delivery, cfg):
    if sha256_of(delivery) != cfg["archive_sha256"]:
        raise ValueError("Private delivery checksum differs from the registered archive")
    with tarfile.open(delivery) as archive:
        workbook, = [m for m in archive.getmembers()
                     if m.isfile() and PurePosixPath(m.name).name == "机组坐标.xlsx"]
        weather, = [m for m in archive.getmembers()
                    if m.isfile() and PurePosixPath(m.name).name == "ALL_10_TURBINES_WEATHER.csv"]
        with ZipFile(io.BytesIO(archive.extractfile(workbook).read())) as xlsx:
            strings = ElementTree.fromstring(xlsx.read("xl/sharedStrings.xml"))
            string_values = ["".join(t.text or "" for t in item.findall(".//{*}t"))
                             for item in strings]
            sheet = ElementTree.fromstring(xlsx.read("xl/worksheets/sheet1.xml"))
            cells = []
            for row in sheet.findall(".//{*}row"):
                values = {}
                for cell in row.findall("{*}c"):
                    column = cell.attrib["r"].rstrip("0123456789")
                    value = cell.findtext("{*}v")
                    values[column] = string_values[int(value)] if cell.get("t") == "s" else value
                cells.append(values)
        if [cells[0][name] for name in ("A", "B", "C")] != ["机组号", "经度", "纬度"]:
            raise ValueError("Unexpected site workbook columns")
        coords = {row["A"]: (float(row["C"]), float(row["B"])) for row in cells[1:]}
        if len(coords) != len(cells) - 1 or set(coords) != set(cfg["turbines"]):
            raise ValueError("Workbook needs one coordinate per registered turbine")
        with io.TextIOWrapper(archive.extractfile(weather), encoding="utf-8-sig") as stream:
            seen = set()
            for row in csv.DictReader(stream):
                turbine = row["turbine_id"]
                seen.add(turbine)
                weather_coord = (float(row["latitude"]), float(row["longitude"]))
                if not np.allclose(coords[turbine], weather_coord, rtol=0, atol=1e-5):
                    raise ValueError("Weather and workbook coordinates differ")
            if seen != coords.keys():
                raise ValueError("Coordinate coverage differs from workbook")
    return coords


def confirmed_grid(delivery, cfg):
    coords = confirmed_coordinates(delivery, cfg)
    grids = {(round(4 * lat) / 4, round(4 * lon) / 4) for lat, lon in coords.values()}
    if len(grids) != 1:
        raise ValueError("The registered experiment requires a single shared nearest grid cell")
    return grids.pop()


def fetch(url, headers=None, *, range_bytes=None, data=None):
    open_request = urlopen if data is not None else NOAA_OPENER.open
    for attempt in range(5):
        try:
            with open_request(Request(url, data=data, headers=headers or {}), timeout=45) as response:
                if range_bytes is not None:
                    if response.status != 206:
                        raise ValueError("NOAA GRIB response did not honor the byte range")
                    return response.read(range_bytes + 1), response.headers
                return response.read(), response.headers
        except (HTTPError, URLError, TimeoutError) as exc:
            if attempt == 4 or isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                raise
            retry = exc.headers.get("Retry-After", "") if isinstance(exc, HTTPError) else ""
            delay = 10 if isinstance(exc, HTTPError) and exc.code == 429 else 0
            time.sleep(max(2**attempt, delay, int(retry) if retry.isdigit() else 0))


def forecast_leads(cycle):
    return tuple(range(40 - cycle, 64 - cycle))


def snapshot_key(snapshot, cycle):
    return snapshot if cycle == 12 else f"{snapshot}:{cycle:02d}Z"


def day_times(day, cycle=12):
    valid_start = datetime.combine(day, clock(), SITE_TZ).astimezone(UTC)
    issued_at = valid_start - (40 - cycle) * HOUR
    cutoff = datetime.combine(day - DAY, clock(8, 45), SITE_TZ).astimezone(UTC)
    return issued_at, valid_start, cutoff


def grib_prefix(issued_at):
    return f"gfs.{issued_at:%Y%m%d}/{issued_at:%H}/atmos/gfs.t{issued_at:%H}z.pgrb2.0p25.f0"


def public_objects(issued_at, cutoff, *, allow_late=False):
    prefix = grib_prefix(issued_at)
    query = urlencode({"list-type": "2", "prefix": prefix, "max-keys": 250})
    root = ElementTree.fromstring(fetch(BUCKET + "/?" + query)[0])
    if root.findtext("{*}IsTruncated") != "false":
        raise ValueError("Unexpected truncated NOAA object listing")
    listed = {item.findtext("{*}Key"): item for item in root.findall("{*}Contents")}
    metadata = []
    for lead in forecast_leads(issued_at.hour):
        key = prefix[:-1] + f"{lead:03d}"
        if key not in listed:
            raise ValueError(f"Missing public NOAA object at lead {lead}")
        item = listed[key]
        published = datetime.fromisoformat(item.findtext("{*}LastModified"))
        if published < issued_at or (published > cutoff and not allow_late):
            raise ValueError(f"NOAA archive timestamp outside replay boundary at lead {lead}")
        metadata.append((published, key, item.findtext("{*}ETag").strip('"')))
    return metadata


def download_day(dataset, snapshot, grid, day, cycle=12):
    issued, _, cutoff = day_times(day, cycle)
    expected_leads = np.array(forecast_leads(cycle), dtype="timedelta64[h]")
    selected = dataset[list(VARIABLES)].sel(
        init_time=np.datetime64(issued.replace(tzinfo=None), "s"),
        lead_time=expected_leads, latitude=grid[0], longitude=grid[1],
    )
    for attempt in range(3):
        try:
            values = np.column_stack([selected[name].values for name in VARIABLES])
            break
        except (OSError, RuntimeError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    return assemble_rows(snapshot, grid, day, values, public_objects(issued, cutoff), cycle)


def assemble_rows(snapshot, grid, day, values, objects, cycle=12):
    issued, valid_start, _ = day_times(day, cycle)
    if values.shape != (len(LEADS), 2) or not np.isfinite(values).all():
        raise ValueError(f"Incomplete GFS wind values on {day}")
    return [(snapshot_key(snapshot, cycle), *grid, issued, valid_start + hour * HOUR, *metadata, float(u), float(v))
            for hour, (metadata, (u, v)) in enumerate(zip(objects, values, strict=True))]


def download_points(snapshot, grid, days, cycle=12, *, allow_late=False):
    queries = []
    for day in days:
        issued, valid_start, _ = day_times(day, cycle)
        queries.append({
            "queryId": str(day), "dataProductId": "noaa-gfs-forecast",
            "location": dict(latitude=grid[0], longitude=grid[1]),
            "variables": list(VARIABLES), "initTime": issued.isoformat(),
            "validTimeStart": valid_start.isoformat(),
            "validTimeEnd": (valid_start + DAY).isoformat(),
        })
    response, _ = fetch(POINT_API, {"Content-Type": "application/json"},
                        data=json.dumps({"queries": queries}).encode())
    results = json.loads(response)["results"]
    downloaded = {}
    for day, result in zip(days, results, strict=True):
        issued, valid_start, cutoff = day_times(day, cycle)
        point = result["point"]["selected"]
        forecast, = result["forecasts"]
        if not (
            result["queryId"] == str(day) and result["snapshotId"] == snapshot
            and result["dataProduct"]["version"] == "0.2.7"
            and (point["latitude"], point["longitude"]) == grid
            and all(result["variables"][name]["unit"] == "m s-1" for name in VARIABLES)
            and datetime.fromisoformat(forecast["initTime"]) == issued
            and tuple(forecast["leadTimeHours"]) == forecast_leads(cycle)
            and [datetime.fromisoformat(value) for value in forecast["validTimes"]]
            == [valid_start + hour * HOUR for hour in range(len(LEADS))]
        ):
            raise ValueError(f"Point service returned a different validation snapshot or axes for {day}")
        values = np.column_stack([forecast["data"][name] for name in VARIABLES]).astype(float)
        objects = public_objects(issued, cutoff, allow_late=allow_late)
        downloaded[day] = assemble_rows(snapshot, grid, day, values, objects, cycle)
    return downloaded


def verify_grib(rows):
    """Independently check the first and last sample hour against raw NOAA GRIB."""
    from eccodes import (codes_get, codes_grib_find_nearest, codes_new_from_message,
                         codes_release)

    differences = []
    for row in (rows[0], rows[-1]):
        _, lat, lon, issued, valid, _, key, etag, u100, v100 = row
        url = BUCKET + "/" + key
        lines = fetch(url + ".idx")[0].decode().splitlines()
        for component, expected in (("UGRD", u100), ("VGRD", v100)):
            index, = [i for i, line in enumerate(lines)
                      if f":{component}:100 m above ground:" in line]
            start = int(lines[index].split(":")[1])
            end = int(lines[index + 1].split(":")[1]) - 1
            byte_count = end - start + 1
            message, headers = fetch(url, {"Range": f"bytes={start}-{end}", "If-Match": f'"{etag}"'},
                                     range_bytes=byte_count)
            if len(message) != byte_count or headers.get("ETag", "").strip('"') != etag:
                raise ValueError("Raw NOAA GRIB range or ETag differs from the registered object")
            grib = codes_new_from_message(message)
            try:
                nearest, = codes_grib_find_nearest(grib, lat, lon)
                if not (
                    codes_get(grib, "dataDate") == int(issued.strftime("%Y%m%d"))
                    and codes_get(grib, "dataTime") == issued.hour * 100
                    and codes_get(grib, "step") == (valid - issued) // HOUR
                    and math.isclose(nearest["lat"], lat)
                    and math.isclose(nearest["lon"] % 360, lon % 360)
                ):
                    raise ValueError("Raw GRIB grid or forecast timestamp differs")
                difference = abs(nearest["value"] - expected)
                if difference > 0.05:
                    raise ValueError(f"Raw and processed 100 m GRIB winds differ by {difference:.4f} m/s")
                differences.append(difference)
            finally:
                codes_release(grib)
    return max(differences)


def local_database():
    db = engine()
    if (db.url.host, db.url.port, db.url.database) != ("127.0.0.1", 55432, "windpower"):
        raise ValueError("Expected the local windpower development database")
    return db


def read_rows(cursor, snapshot, grid, left, right):
    return cursor.execute(
        f"SELECT {COLUMNS} FROM {TABLE} "
        "WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s AND valid_at >= %s AND valid_at < %s "
        "ORDER BY valid_at",
        (snapshot, *grid, left, right),
    ).fetchall()


def insert_day(cursor, rows, snapshot, grid, day):
    _, left, _ = day_times(day)
    placeholders = ", ".join(["%s"] * len(rows[0]))
    cursor.executemany(
        f"INSERT INTO {TABLE} ({COLUMNS}) VALUES ({placeholders}) ON CONFLICT DO NOTHING", rows,
    )
    if read_rows(cursor, snapshot, grid, left, left + DAY) != rows:
        raise RuntimeError(f"Readback differs from validated source for {day}")


def main(args):
    if args.allow_late and (not args.point_api or args.sample):
        raise ValueError("Use --allow-late for bulk point imports")
    cfg = json.loads(CONFIG.read_text())
    grid = confirmed_grid(args.archive, cfg)
    first, end = target_window(args, cfg)
    if args.sample and not first <= args.sample < end:
        raise ValueError("Sample falls outside the registered windows")
    if not args.sample and not args.snapshot:
        raise ValueError("Bulk import requires the verified sample snapshot")
    days = [args.sample] if args.sample else [first + i * DAY for i in range((end - first).days)]
    if args.sample or not args.point_api:
        import icechunk
        import xarray as xr

        repository = icechunk.Repository.open(icechunk.http_storage(STORE))
        session = (repository.readonly_session(snapshot_id=args.snapshot)
                   if args.snapshot else repository.readonly_session("main"))
        snapshot = session.snapshot_id
        dataset = xr.open_zarr(session.store, chunks=None)
        if any(dataset[name].attrs.get("units") != "m s-1" for name in VARIABLES):
            raise ValueError("Expected native GFS wind components in m/s")
    else:
        snapshot = args.snapshot
    key = snapshot_key(snapshot, args.cycle)
    db = local_database()
    if args.sample:
        rows = download_day(dataset, snapshot, grid, args.sample, args.cycle)
        if args.point_api and download_points(snapshot, grid, days, args.cycle)[args.sample] != rows:
            raise ValueError("The point service and the direct archive sample differ")
        discrepancy = verify_grib(rows)
        print(f"Sample raw NOAA verification: max component difference {discrepancy:.6f} m/s", flush=True)
    print(f"Source snapshot {key}, {len(days)} target days, 10 turbines on 1 grid cell", flush=True)
    with db.begin() as conn:
        conn.exec_driver_sql("CREATE SCHEMA IF NOT EXISTS research_nwp")
        conn.exec_driver_sql(CREATE_TABLE)
    failures = {}
    with db.connect() as handle, handle.connection.cursor() as cursor:
        connection = handle.connection
        if args.sample:
            insert_day(cursor, rows, key, grid, args.sample)
            connection.commit()
            print("Verified in PostgreSQL: 24 sample hours", flush=True)
            return
        left = day_times(first)[1]
        right = day_times(end)[1]
        existing = read_rows(cursor, key, grid, left, right)
        loaded_days = {row[4].astimezone(SITE_TZ).date() for row in existing}
        if len(existing) != len(loaded_days) * 24:
            raise RuntimeError("Existing snapshot has a partial day")
        remaining = [day for day in days if day not in loaded_days]
        print(f"{len(loaded_days)} verified days already stored; {len(remaining)} to download", flush=True)
        if args.point_api:
            if loaded_days:
                sample = min(loaded_days)
                _, sample_start, _ = day_times(sample)
                if download_points(snapshot, grid, [sample], args.cycle, allow_late=args.allow_late)[sample] != read_rows(
                    cursor, key, grid, sample_start, sample_start + DAY
                ):
                    raise ValueError("The point service and the stored archive sample differ")
            chunks = [remaining[i:i + 8] for i in range(0, len(remaining), 8)]
        else:
            chunks = [[day] for day in remaining]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            if args.point_api:
                futures = {pool.submit(download_points, snapshot, grid, group, args.cycle,
                                       allow_late=args.allow_late): group for group in chunks}
            else:
                futures = {pool.submit(download_day, dataset, snapshot, grid, group[0], args.cycle): group
                           for group in chunks}
            processed = 0
            for future in as_completed(futures):
                group = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    failures.update(dict.fromkeys(group, str(exc)))
                    print(f"{group[0]} through {group[-1]} download failed: {exc}", flush=True)
                else:
                    days_to_insert = result if args.point_api else {group[0]: result}
                    for day, rows in days_to_insert.items():
                        insert_day(cursor, rows, key, grid, day)
                    connection.commit()
                if processed // 25 != (processed + len(group)) // 25 or processed + len(group) == len(remaining):
                    print(f"Processed {processed + len(group)}/{len(remaining)} days; {len(failures)} failures",
                          flush=True)
                processed += len(group)
        loaded = read_rows(cursor, key, grid, left, right)
        expected = [left + i * HOUR for i in range(len(days) * 24)]
        if [row[4] for row in loaded] != expected:
            raise RuntimeError(f"Incomplete import: {len(loaded)}/{len(expected)} hours; {len(failures)} failed days")
        print(f"Verified in PostgreSQL: {len(loaded)} hours, {len(days)} complete days", flush=True)


def target_window(args, cfg):
    first = args.start or datetime.fromisoformat(cfg["train_start"]).date()
    end = args.end_exclusive or datetime.fromisoformat(cfg["validation_end"]).date()
    if first >= end:
        raise ValueError("The target date range must be nonempty")
    return first, end


def add_target_window_arguments(parser):
    parser.add_argument("--start", type=date.fromisoformat, help="First target date in Beijing time")
    parser.add_argument("--end-exclusive", type=date.fromisoformat, help="Exclusive target date in Beijing time")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sample", type=date.fromisoformat)
    parser.add_argument("--snapshot")
    parser.add_argument("--cycle", type=int, choices=(12, 18), default=12)
    parser.add_argument("--point-api", action="store_true", help="Fetch daily batches from the same archive snapshot")
    parser.add_argument("--allow-late", action="store_true", help="Preserve late archive rows and their timestamps")
    parser.add_argument("--workers", type=int, default=8)
    add_target_window_arguments(parser)
    main(parser.parse_args())

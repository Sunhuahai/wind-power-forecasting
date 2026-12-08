"""Download, export, or import the site's seven-day GFS forecasts."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from datetime import date, datetime
from os.path import commonprefix
from pathlib import Path
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree
from windpower.fleet.data import (
    DAY, GFS_D1_COLUMNS as D1_COLUMNS, GFS_D1_TABLE as D1_TABLE, HOUR, confirmed_grid, day_times,
    local_database,
)
from windpower.fleet.gfs_import import BUCKET, CREATE_TABLE as CREATE_D1, STORE, fetch, grib_prefix


SOURCE = "noaa-gfs-forecast"
API = "https://api.dynamical.org/v1/data"
VERSION = "0.2.7"
SNAPSHOT = "1FHQ2G46NVB9HG3TYFJ0"
TABLE = "research_nwp.fleet_gfs_7d"
CYCLES = (12, 18)
FIRST, STOP = date(2023, 12, 11), date(2026, 10, 20)
VARIABLES = {
    "wind_u_100m": "m s-1", "wind_v_100m": "m s-1",
    "wind_u_10m": "m s-1", "wind_v_10m": "m s-1",
    "temperature_2m": "degree_Celsius", "relative_humidity_2m": "percent",
    "pressure_surface": "Pa", "precipitation_surface": "kg m-2 s-1",
    "total_cloud_cover_atmosphere": "percent",
    "downward_short_wave_radiation_flux_surface": "W m-2",
}
KEY = "snapshot, grid_lat, grid_lon, issued_at, lead_hour"
WIND_80_VARIABLES = {"wind_u_80m": "m s-1", "wind_v_80m": "m s-1"}
GUST = "wind_gust_surface"
WIND_FIELDS = (*WIND_80_VARIABLES, GUST)
BASE_COLUMNS = ("snapshot, grid_lat, grid_lon, target_day, cycle, issued_at, lead_hour, valid_at, public_at, "
           "d1_cutoff_at, public_before_d1_cutoff, grib_key, grib_etag, precip_mean_hours, cloud_radiation_mean_hours, "
           + ", ".join(VARIABLES))
COLUMNS = BASE_COLUMNS + ", " + ", ".join(WIND_FIELDS)
CREATE = f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    snapshot text NOT NULL,
    grid_lat double precision NOT NULL,
    grid_lon double precision NOT NULL,
    target_day date NOT NULL,
    cycle smallint NOT NULL CHECK (cycle IN (12, 18)),
    issued_at timestamptz NOT NULL,
    lead_hour smallint NOT NULL,
    valid_at timestamptz NOT NULL,
    public_at timestamptz NOT NULL,
    d1_cutoff_at timestamptz NOT NULL,
    public_before_d1_cutoff boolean NOT NULL,
    grib_key text NOT NULL,
    grib_etag text NOT NULL,
    precip_mean_hours smallint NOT NULL,
    cloud_radiation_mean_hours smallint NOT NULL,
    {', '.join(name + ' double precision' for name in VARIABLES)},
    PRIMARY KEY ({KEY}),
    CHECK (issued_at = (target_day::timestamp - interval '2 days' + cycle * interval '1 hour') AT TIME ZONE 'UTC'),
    CHECK (valid_at = issued_at + lead_hour * interval '1 hour' AND public_at >= issued_at),
    CHECK (lead_hour >= 40 - cycle AND lead_hour < 208 - cycle AND (lead_hour <= 120 OR lead_hour % 3 = 0)),
    CHECK (d1_cutoff_at = ((target_day - 1) + time '08:45') AT TIME ZONE 'Asia/Shanghai'),
    CHECK (public_before_d1_cutoff = (public_at <= d1_cutoff_at)),
    CHECK (precip_mean_hours = CASE WHEN lead_hour <= 120 THEN 1 ELSE 3 END),
    CHECK (cloud_radiation_mean_hours = ((lead_hour - 1) % 6) + 1)
)
"""


def seven_day_leads(cycle):
    first = 40 - cycle
    return tuple(lead for lead in range(first, first + 7 * 24) if lead <= 120 or lead % 3 == 0)


class PointClient:
    def __init__(self, variables=VARIABLES):
        self.variables = variables
        self.lock = Lock()
        self.next_start = 0.0
        self.quota_message = None

    def get(self, url):
        for attempt in range(5):
            with self.lock:
                if self.quota_message:
                    raise PointQuotaExceeded(self.quota_message)
                time.sleep(max(0, self.next_start - time.monotonic()))
                self.next_start = time.monotonic() + 0.25  # Provider canonical route allows 400/minute.
            try:
                with urlopen(url, timeout=55) as response:
                    return json.load(response)
            except (HTTPError, URLError, TimeoutError) as error:
                retry = (error.headers.get("Retry-After") or "") if isinstance(error, HTTPError) else ""
                delay = int(retry) if retry.isdigit() else 0
                if isinstance(error, HTTPError) and error.code == 429 and delay >= 60:
                    with self.lock:
                        self.quota_message = f"Point API quota reached. Retry after {delay}s or use --direct-archive."
                    raise PointQuotaExceeded(self.quota_message) from error
                if attempt == 4 or isinstance(error, HTTPError) and error.code not in (429, 500, 502, 503, 504):
                    raise
                time.sleep(max(2**attempt, delay) + random.random())

    def fields(self, grid, issued, valid_start, leads, *, valid_end=None):
        lat, lon = grid
        indices = f"{round((90-lat)*4)},{round((180+lon)*4)}"
        query = urlencode(dict(variables=",".join(self.variables), initTime=issued.isoformat(),
                               validTimeStart=valid_start.isoformat(),
                               validTimeEnd=(valid_end or valid_start + 7 * DAY).isoformat()))
        result = self.get(f"{API}/{SOURCE}/{SNAPSHOT}/points/{indices}?{query}")
        point = result["point"]["selected"]
        run, = result["forecasts"]
        if (result["snapshotId"] != SNAPSHOT or result["dataProduct"]["version"] != VERSION
                or (point["latitude"], point["longitude"]) != grid
                or datetime.fromisoformat(run["initTime"]) != issued
                or tuple(run["leadTimeHours"]) != leads
                or [datetime.fromisoformat(t) for t in run["validTimes"]] != [issued + HOUR * lead for lead in leads]
                or any(result["variables"][name]["unit"] != unit for name, unit in self.variables.items())):
            raise ValueError("Pinned forecast returned unexpected grid, time axis, snapshot or units")
        return tuple(run["data"][name] for name in self.variables)


class PointQuotaExceeded(RuntimeError):
    pass


class DirectArchive:
    def __init__(self, grid, variables=VARIABLES):
        import icechunk
        import zarr

        self.repository = icechunk.Repository.open(icechunk.http_storage(STORE))
        self.session = self.repository.readonly_session(snapshot_id=SNAPSHOT)
        group = zarr.open_group(self.session.store, mode="r", use_consolidated=False)
        if (group["init_time"].attrs["units"] != "seconds since 1970-01-01"
                or group["lead_time"].attrs["units"] != "seconds"):
            raise ValueError("Unexpected archive time units")
        self.inits = {value: i for i, value in enumerate(group["init_time"][:])}
        self.leads = {value: i for i, value in enumerate(group["lead_time"][:])}
        latitude, longitude = grid
        i, = (group["latitude"][:] == latitude).nonzero()[0]
        j, = (group["longitude"][:] == longitude).nonzero()[0]
        self.grid = grid
        self.indices = int(i), int(j)
        self.arrays = tuple(group[name] for name in variables)
        if any(array.metadata.dimension_names != ("init_time", "lead_time", "latitude", "longitude")
               or array.attrs.get("units") != unit for array, unit in zip(self.arrays, variables.values(), strict=True)):
            raise ValueError("Unexpected archive variable dimensions or units")

    def __enter__(self):
        self.pool = ThreadPoolExecutor(max_workers=20)
        return self

    def __exit__(self, *_):
        self.pool.shutdown()

    def fields(self, grid, issued, valid_start, leads):
        if grid != self.grid:
            raise ValueError("Unexpected archive grid")
        if int(issued.timestamp()) not in self.inits:
            raise ValueError(f"Forecast start {issued.isoformat()} is outside the pinned archive")
        init = self.inits[int(issued.timestamp())]
        lead_indices = [self.leads[lead * 3600] for lead in leads]
        if lead_indices != list(range(lead_indices[0], lead_indices[-1] + 1)):
            raise ValueError("Requested leads are not contiguous on the archive time axis")
        selection = init, slice(lead_indices[0], lead_indices[-1] + 1), *self.indices

        def read(array):
            return [None if math.isnan(value) else float(value) for value in array[selection]]

        return list(self.pool.map(read, self.arrays))

def public_objects(issued, leads):
    prefix = grib_prefix(issued)[:-1]
    requested = [prefix + f"{lead:03d}" for lead in leads]
    query = urlencode({"list-type": 2, "prefix": commonprefix(requested), "max-keys": 1000})
    root = ElementTree.fromstring(fetch(BUCKET + "/?" + query)[0])
    if root.findtext("{*}IsTruncated") != "false":
        raise ValueError("Unexpected truncated NOAA object listing")
    objects = {item.findtext("{*}Key"): item for item in root.findall("{*}Contents")}
    rows = []
    for lead, key in zip(leads, requested, strict=True):
        if key not in objects:
            raise ValueError(f"Missing NOAA GRIB archive object at f{lead:03d}")
        item = objects[key]
        public = datetime.fromisoformat(item.findtext("{*}LastModified"))
        tag = item.findtext("{*}ETag").strip('"')
        if public < issued or not tag:
            raise ValueError(f"Invalid NOAA metadata at f{lead:03d}")
        rows.append((public, key, tag))
    return rows


def fetch_run(client, grid, day, cycle):
    issued, valid_start, cutoff = day_times(day, cycle)
    leads = seven_day_leads(cycle)
    lat, lon = grid
    validity = [issued + HOUR * lead for lead in leads]
    values = zip(*client.fields(grid, issued, valid_start, leads), strict=True)
    rows = []
    for lead, valid, (public, key, tag), fields in zip(leads, validity, public_objects(issued, leads), values, strict=True):
        if any(value is not None and not math.isfinite(value) for value in fields):
            raise ValueError("Forecast field contains an invalid numeric value")
        rows.append((SNAPSHOT, lat, lon, day, cycle, issued, lead, valid, public, cutoff, public <= cutoff, key, tag,
                     1 if lead <= 120 else 3, (lead - 1) % 6 + 1, *fields))
    return rows


def ensure_table(cursor):
    cursor.execute("CREATE SCHEMA IF NOT EXISTS research_nwp")
    cursor.execute(CREATE)
    additions = ", ".join(f"ADD COLUMN IF NOT EXISTS {name} double precision" for name in WIND_FIELDS)
    cursor.execute(f"ALTER TABLE {TABLE} {additions}")


def registered_grid(archive):
    config = json.loads(Path("configs/fleet_scada_validation.json").read_text())
    return confirmed_grid(archive, config)


def read_grid_file(path):
    payload = json.loads(path.read_text())
    grid = float(payload["grid_lat"]), float(payload["grid_lon"])
    if not (-90 <= grid[0] <= 90 and -180 <= grid[1] < 180) or any(value * 4 != round(value * 4) for value in grid):
        raise ValueError("Expected a longitude and latitude on the native 0.25 degree GFS grid")
    return grid


def read_coverage(cursor, grid, first, stop):
    records = cursor.execute(f"""
        SELECT target_day, cycle, count(*) FROM {TABLE}
        WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s AND target_day >= %s AND target_day < %s
        GROUP BY target_day, cycle
    """, (SNAPSHOT, *grid, first, stop))
    return {(day, cycle): n for day, cycle, n in records}


def download(grid, first, stop, workers, direct_archive=False):
    jobs = [(first + DAY * i, cycle) for i in range((stop-first).days) for cycle in CYCLES]
    with local_database().connect() as handle:
        connection = handle.connection.driver_connection
        with connection.cursor() as cursor:
            ensure_table(cursor)
            existing = read_coverage(cursor, grid, first, stop)
            connection.commit()
        pending = [(day, cycle) for day, cycle in jobs if existing.get((day, cycle)) != len(seven_day_leads(cycle))]
        print(f"Snapshot {SNAPSHOT}: {len(jobs)-len(pending)}/{len(jobs)} runs already complete", flush=True)
        failures = []
        started = time.monotonic()
        source = DirectArchive(grid) if direct_archive and pending else nullcontext(PointClient())
        placeholders = ", ".join(["%s"] * len(BASE_COLUMNS.split(",")))
        with source as client, ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(fetch_run, client, grid, day, cycle): (day, cycle) for day, cycle in pending}
            try:
                for i, future in enumerate(as_completed(futures), 1):
                    day, cycle = futures[future]
                    try:
                        rows = future.result()
                        with connection.transaction(), connection.cursor() as cursor:
                            cursor.executemany(
                                f"INSERT INTO {TABLE} ({BASE_COLUMNS}) VALUES ({placeholders}) ON CONFLICT DO NOTHING", rows
                            )
                            db = cursor.execute(f"""
                                SELECT {BASE_COLUMNS} FROM {TABLE} WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s
                                AND issued_at=%s ORDER BY lead_hour
                            """, (SNAPSHOT, *grid, rows[0][5])).fetchall()
                            if db != rows:
                                raise ValueError("database readback differs from downloaded run")
                    except (HTTPError, URLError, TimeoutError, ValueError) as error:
                        failures.append((day, cycle))
                        print(f"{day} {cycle}Z: {error}", flush=True)
                    if i % 25 == 0 or i == len(pending):
                        print(f"{i}/{len(pending)} runs processed, {len(failures)} failed, {time.monotonic()-started:.0f}s", flush=True)
            except (KeyboardInterrupt, PointQuotaExceeded):
                for future in futures:
                    future.cancel()
                raise
        with connection.cursor() as cursor:
            coverage = read_coverage(cursor, grid, first, stop)
            missing = [job for job in jobs if coverage.get(job) != len(seven_day_leads(job[1]))]
        if missing:
            raise ValueError(f"{len(missing)} runs incomplete; issue the same command to resume. First: {missing[:5]}")
        print(f"Verified in PostgreSQL: {sum(coverage.values()):,} rows, {len(coverage):,} complete runs.", flush=True)


def copy_export(cursor, outfile, query, args):
    with outfile.open("wb") as stream, cursor.copy(f"COPY ({query}) TO STDOUT WITH (FORMAT CSV, HEADER)", args) as copy:
        for block in copy:
            stream.write(block)


def export(grid, first, stop, output, include_w49_input=False, base_only=False):
    columns = BASE_COLUMNS if base_only else COLUMNS
    output.mkdir(parents=True, exist_ok=True)
    with local_database().connect() as handle, handle.connection.driver_connection.cursor() as cursor:
        cursor.execute("SET TRANSACTION READ ONLY")
        cursor.execute("SET LOCAL TIME ZONE 'UTC'")
        coverage = read_coverage(cursor, grid, first, stop)
        for cycle in CYCLES:
            args = (SNAPSHOT, *grid, cycle, first, stop)
            count = sum(n for (day, c), n in coverage.items() if c == cycle)
            if count != (stop-first).days * len(seven_day_leads(cycle)):
                raise ValueError(f"Cannot export incomplete {cycle}Z archive: {count} rows")
            if not base_only:
                missing, = cursor.execute(f"""
                    SELECT count(*) FROM {TABLE}
                    WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s AND cycle=%s
                      AND target_day >= %s AND target_day < %s
                      AND (wind_u_80m IS NULL OR wind_v_80m IS NULL OR wind_gust_surface IS NULL)
                """, args).fetchone()
                if missing:
                    raise ValueError(f"Cannot export {cycle}Z: {missing} rows still need the additional wind data")
            copy_export(cursor, output / f"gfs_{cycle}z_7d.csv", f"""
                SELECT {columns} FROM {TABLE} WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s
                AND cycle=%s AND target_day >= %s AND target_day < %s ORDER BY issued_at, lead_hour
            """, args)
        if include_w49_input:
            # Preserve the earlier model input, including its historical archive metadata.
            args = (SNAPSHOT + ":18Z", *grid, day_times(first)[1], day_times(stop)[1])
            condition = "snapshot=%s AND grid_lat=%s AND grid_lon=%s AND valid_at >= %s AND valid_at < %s"
            count, = cursor.execute(f"SELECT count(*) FROM {D1_TABLE} WHERE {condition}", args).fetchone()
            if count != (stop-first).days * 24:
                raise ValueError(f"Cannot export incomplete W49 model input: {count} rows")
            copy_export(cursor, output / "gfs_18z_w49_model_input.csv",
                        f"SELECT {D1_COLUMNS} FROM {D1_TABLE} WHERE {condition} ORDER BY valid_at", args)


def import_csv(path, day_ahead):
    key = "snapshot, grid_lat, grid_lon, valid_at" if day_ahead else KEY
    with path.open(newline="", encoding="utf-8") as stream:
        header = ", ".join(next(csv.reader(stream), ()))
    if header not in ((D1_COLUMNS,) if day_ahead else (BASE_COLUMNS, COLUMNS)):
        raise ValueError(f"Unexpected forecast CSV header in {path.name}")
    table = D1_TABLE if day_ahead else TABLE
    columns = header
    extended = not day_ahead and columns == COLUMNS
    with local_database().begin() as handle, handle.connection.driver_connection.cursor() as cursor:
        if day_ahead:
            cursor.execute("CREATE SCHEMA IF NOT EXISTS research_nwp")
            cursor.execute(CREATE_D1)
        else:
            ensure_table(cursor)
        cursor.execute(f"""
            CREATE TEMP TABLE weather_incoming
            (LIKE {table} INCLUDING CONSTRAINTS INCLUDING DEFAULTS INCLUDING INDEXES) ON COMMIT DROP
        """)
        with path.open("rb") as stream, cursor.copy(
                f"COPY weather_incoming ({columns}) FROM STDIN WITH (FORMAT CSV, HEADER MATCH)") as copy:
            while chunk := stream.read(1 << 20):
                copy.write(chunk)
        on_conflict = "ON CONFLICT DO NOTHING"
        if extended:
            assignment = ", ".join(f"{name} = COALESCE(d.{name}, EXCLUDED.{name})" for name in WIND_FIELDS)
            fill_missing = " OR ".join(f"(d.{name} IS NULL AND EXCLUDED.{name} IS NOT NULL)" for name in WIND_FIELDS)
            on_conflict = f"ON CONFLICT ({key}) DO UPDATE SET {assignment} WHERE {fill_missing}"
        cursor.execute(f"INSERT INTO {table} AS d ({columns}) SELECT {columns} FROM weather_incoming {on_conflict}")
        left = ", ".join("d." + name for name in columns.split(", "))
        right = ", ".join("s." + name for name in columns.split(", "))
        matches, = cursor.execute(f"""
            SELECT count(*) FROM weather_incoming s LEFT JOIN {table} d USING ({key})
            WHERE ROW({left}) IS DISTINCT FROM ROW({right})
        """).fetchone()
        if matches:
            raise ValueError(f"{matches} database rows conflict with {path.name}")
        count, = cursor.execute("SELECT count(*) FROM weather_incoming").fetchone()
    print(f"Verified {count:,} rows from {path.name} in {table}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="operation", required=True)
    for name in ("download", "download-wind", "export"):
        mode = modes.add_parser(name)
        mode.add_argument("archive", type=Path, nargs="?", help="Original registered turbine archive")
        mode.add_argument("--grid-file", type=Path, help="JSON with grid_lat and grid_lon")
        mode.add_argument("--start", type=date.fromisoformat, default=FIRST)
        mode.add_argument("--end-exclusive", type=date.fromisoformat, default=STOP)
        if name in ("download", "download-wind"):
            mode.add_argument("--workers", type=int, default=12)
            mode.add_argument("--direct-archive", action="store_true", help="Read the pinned public Icechunk Zarr store")
            if name == "download-wind":
                mode.add_argument("--field", choices=("80m", "gust", "all"), default="all")
        else:
            mode.add_argument("--output", type=Path, required=True)
            mode.add_argument("--include-w49-input", action="store_true")
            mode.add_argument("--base-only", action="store_true", help="Export the original 10 weather fields")
    mode = modes.add_parser("import")
    mode.add_argument("files", nargs="+", type=Path)
    mode.add_argument("--day-ahead", action="store_true", help="Load the registered W49 model input CSV")
    args = parser.parse_args()
    if args.operation == "import":
        for file in args.files:
            import_csv(file, args.day_ahead)
        return
    if args.start >= args.end_exclusive:
        parser.error("Expected a non-empty target-day range")
    if (args.archive is None) == (args.grid_file is None):
        parser.error("Provide exactly one of the original archive or --grid-file")
    grid = read_grid_file(args.grid_file) if args.grid_file else registered_grid(args.archive)
    if args.operation in ("download", "download-wind"):
        if args.workers < 1:
            parser.error("Expected at least one download worker")
        if args.operation == "download":
            try:
                download(grid, args.start, args.end_exclusive, args.workers, args.direct_archive)
            except PointQuotaExceeded as error:
                parser.exit(1, str(error) + "\n")
        else:
            from windpower.fleet.gfs_wind import PointQuotaExceeded as WindPointQuotaExceeded, backfill_wind

            try:
                backfill_wind(grid, args.start, args.end_exclusive, args.workers, args.direct_archive, args.field)
            except WindPointQuotaExceeded as error:
                parser.exit(1, str(error) + "\n")
    else:
        export(grid, args.start, args.end_exclusive, args.output, args.include_w49_input, args.base_only)

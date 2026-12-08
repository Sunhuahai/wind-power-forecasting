"""Complete the additional wind fields on the registered seven-day GFS rows."""
import math
import random
import struct
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from contextlib import nullcontext
from http.client import HTTPException, HTTPSConnection
from itertools import islice
from threading import local
from urllib.parse import urlsplit

import numpy as np
from windpower.fleet.data import DAY
from windpower.fleet.gfs_import import BUCKET
from windpower.fleet.gfs_seven_days import (
    CYCLES, DirectArchive, PointClient, PointQuotaExceeded, SNAPSHOT, TABLE, WIND_80_VARIABLES,
    WIND_FIELDS, day_times, ensure_table, local_database, read_coverage, seven_day_leads,
)


def download_eighty_metre_wind(connection, grid, first, stop, workers, direct_archive):
    with connection.transaction(), connection.cursor() as cursor:
        jobs = cursor.execute(f"""
            SELECT DISTINCT target_day, cycle FROM {TABLE}
            WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s
              AND target_day >= %s AND target_day < %s
              AND (wind_u_80m IS NULL OR wind_v_80m IS NULL)
            ORDER BY target_day, cycle
        """, (SNAPSHOT, *grid, first, stop)).fetchall()
    if not jobs:
        return
    source = DirectArchive(grid, WIND_80_VARIABLES) if direct_archive else nullcontext(PointClient(WIND_80_VARIABLES))
    with source as client, ThreadPoolExecutor(max_workers=workers) as pool:
        def fetch(job):
            day, cycle = job
            issued, start, _ = day_times(day, cycle)
            leads = seven_day_leads(cycle)
            u, v = client.fields(grid, issued, start, leads)
            return [(x, y, issued, lead) for x, y, lead in zip(u, v, leads, strict=True)]

        futures = [pool.submit(fetch, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), 1):
            try:
                rows = future.result()
                if any(x is None or y is None or not (math.isfinite(x) and math.isfinite(y)) for x, y, *_ in rows):
                    raise ValueError(f"Incomplete 80 m wind in {rows[0][2].isoformat()}")
                with connection.transaction(), connection.cursor() as cursor:
                    cursor.executemany(f"""
                        UPDATE {TABLE} SET wind_u_80m=COALESCE(wind_u_80m,%s), wind_v_80m=COALESCE(wind_v_80m,%s)
                        WHERE issued_at=%s AND lead_hour=%s AND snapshot=%s AND grid_lat=%s AND grid_lon=%s
                          AND (wind_u_80m IS NULL OR wind_v_80m IS NULL)
                    """, ((*row, SNAPSHOT, *grid) for row in rows))
            except (PointQuotaExceeded, KeyboardInterrupt):
                for pending in futures:
                    pending.cancel()
                raise
            if index % 25 == 0 or index == len(jobs):
                print(f"80 m wind: {index}/{len(jobs)} forecast runs", flush=True)


class NOAAArchive:
    def __init__(self):
        self.threads = local()

    def get(self, key, headers=None, expected_status=200):
        for attempt in range(5):
            if not hasattr(self.threads, "connection"):
                self.threads.connection = HTTPSConnection(urlsplit(BUCKET).netloc, timeout=30)
            connection = self.threads.connection
            delay = 0
            try:
                connection.request("GET", "/" + key, headers=headers or {})
                with connection.getresponse() as response:
                    status = response.status
                    if status == expected_status:
                        return response.read(), response.headers
                    if status not in (429, 500, 502, 503, 504):
                        raise ValueError(f"NOAA archive HTTP {status}: {key}")
                    retry = response.headers.get("Retry-After", "")
                    delay = int(retry) if retry.isdigit() else 0
            except (OSError, HTTPException):
                if attempt == 4:
                    raise
            connection.close()
            if attempt < 4:
                time.sleep(max(2 ** attempt, delay) + random.random())
        raise ValueError(f"NOAA archive retries exhausted: {key}")


def gust_range(index):
    lines = index.decode().splitlines()
    matches = [i for i, line in enumerate(lines) if ":GUST:surface:" in line]
    if len(matches) != 1 or matches[0] + 1 >= len(lines):
        raise ValueError("Expected a single indexed NOAA surface gust message")
    i = matches[0]
    left = int(lines[i].split(":")[1])
    right = int(lines[i + 1].split(":")[1]) - 1
    if not 0 <= left <= right:
        raise ValueError("Invalid NOAA gust message byte range")
    return left, right


def unpack_groups(payload, offset, bits, count):
    size = (bits * count + 7) // 8
    if offset + size > len(payload):
        raise ValueError("Incomplete bit-packed group metadata")
    if not bits:
        return np.zeros(count, dtype=np.int64), offset
    data = np.frombuffer(payload, dtype=np.uint8, count=size, offset=offset)
    unpacked = np.unpackbits(data, count=bits * count).reshape(count, bits)
    return unpacked @ (1 << np.arange(bits - 1, -1, -1)), offset + size


def gust_payload_prefix(payload, point_index):
    """Return the bytes needed to decode a north-to-south grid prefix in GRIB template 7.3."""
    offset = 16
    sections = {}
    while offset + 5 <= len(payload):
        length, section = struct.unpack_from(">IB", payload, offset)
        if section == 7:
            break
        if length < 5 or offset + length > len(payload):
            raise ValueError("Incomplete GRIB section metadata")
        sections[section] = payload[offset:offset + length]
        offset += length
    else:
        raise ValueError("GRIB data section unavailable")

    meta = sections.get(5, b"")
    bitmap = sections.get(6, b"")
    if len(meta) != 49 or meta[9:11] != b"\x00\x03" or meta[22] != 0 or bitmap[5:] != b"\xff":
        raise ValueError("Only spatial differencing with every point present supports prefix decoding")
    count = int.from_bytes(meta[31:35], "big")
    if not 0 < count <= 100_000 or meta[47] not in (1, 2):
        raise ValueError("Unexpected GRIB group count or differencing order")

    descriptor_bytes = (1 + meta[47]) * meta[48]
    reference_bytes = (count * meta[19] + 7) // 8
    widths, at = unpack_groups(payload, offset + 5 + descriptor_bytes + reference_bytes, meta[36], count)
    widths += meta[35]
    lengths, at = unpack_groups(payload, at, meta[46], count)
    lengths *= meta[41]
    lengths += int.from_bytes(meta[37:41], "big")
    lengths[-1] = int.from_bytes(meta[42:46], "big")
    ends = np.cumsum(lengths)
    if ends[-1] != 1440 * 721:
        raise ValueError("Unexpected 0.25-degree GRIB field size")
    group = int(np.searchsorted(ends, point_index, side="right"))
    previous = 0 if group == 0 else int(ends[group - 1])
    needed = int(np.dot(widths[:group], lengths[:group]) + (point_index - previous + 1) * widths[group])
    return at + (needed + 7) // 8


def read_gust_range(archive, key, etag, left, right):
    payload, headers = archive.get(
        key, {"Range": f"bytes={left}-{right}", "If-Match": f'"{etag}"'}, expected_status=206,
    )
    if (len(payload) != right - left + 1 or headers.get("ETag", "").strip('"') != etag
            or headers.get("Content-Range", "").split("/")[0] != f"bytes {left}-{right}"):
        raise ValueError(f"NOAA GRIB range or ETag differs for {key}")
    return payload


def gust_message(archive, grid, key, etag, left, right):
    from eccodes import codes_get, codes_new_from_message, codes_release

    lat, lon = grid
    point_index = round((90 - lat) * 4) * 1440 + round((lon % 360) * 4)
    size = right - left + 1
    fraction = min(1.0, 0.08 + 1.2 * point_index / (1440 * 721))
    prefix_size = math.ceil(size * fraction)
    data = read_gust_range(archive, key, etag, left, left + prefix_size - 1)
    if prefix_size == size:
        return codes_new_from_message(data)
    try:
        needed = gust_payload_prefix(data, point_index)
    except ValueError:
        needed = size
    if (needed <= min(len(data), size - 4) and data[:4] == b"GRIB"
            and int.from_bytes(data[8:16], "big") == size):
        # Recurrence 7.3 only depends on this point and predecessors. The decoder still
        # requires the full message length, so pad the unused suffix in memory.
        message = codes_new_from_message(data[:needed] + bytes(size - needed - 4) + b"7777")
        flags = tuple(codes_get(message, key) for key in (
            "iScansNegatively", "jScansPositively", "jPointsAreConsecutive", "alternativeRowScanning",
            "Ni", "Nj", "latitudeOfFirstGridPointInDegrees", "longitudeOfFirstGridPointInDegrees",
            "iDirectionIncrementInDegrees", "jDirectionIncrementInDegrees",
        ))
        if flags == (0, 0, 0, 0, 1440, 721, 90, 0, 0.25, 0.25):
            return message
        codes_release(message)
    tail = read_gust_range(archive, key, etag, left + prefix_size, right)
    return codes_new_from_message(data + tail)


def download_gust(archive, grid, row):
    from eccodes import codes_get, codes_grib_find_nearest, codes_release

    issued, lead, key, etag = row
    left, right = gust_range(archive.get(key + ".idx")[0])
    message = gust_message(archive, grid, key, etag, left, right)
    try:
        point, = codes_grib_find_nearest(message, *grid)
        value = float(point["value"])
        if (codes_get(message, "dataDate") != int(issued.strftime("%Y%m%d"))
                or codes_get(message, "dataTime") != issued.hour * 100
                or codes_get(message, "step") != lead or codes_get(message, "stepType") != "instant"
                or codes_get(message, "shortName") != "gust" or codes_get(message, "typeOfLevel") != "surface"
                or not math.isclose(point["lat"], grid[0])
                or not math.isclose((point["lon"] + 180) % 360 - 180, grid[1])
                or not 0 <= value < 200):
            raise ValueError(f"Unexpected NOAA gust metadata or value: {key}")
    finally:
        codes_release(message)
    return value, issued, lead, key, etag


def backfill_gust(connection, grid, first, stop, workers):
    with connection.transaction(), connection.cursor() as cursor:
        rows = cursor.execute(f"""
            SELECT issued_at, lead_hour, grib_key, grib_etag FROM {TABLE}
            WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s
              AND target_day >= %s AND target_day < %s AND wind_gust_surface IS NULL
            ORDER BY issued_at, lead_hour
        """, (SNAPSHOT, *grid, first, stop)).fetchall()
    archive = NOAAArchive()
    failures = 0
    completed = 0
    started = time.monotonic()
    print(f"Surface gust: {len(rows):,} forecast hours pending", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows_iter = iter(rows)
        pending = {pool.submit(download_gust, archive, grid, row) for row in islice(rows_iter, 2 * workers)}
        values = []
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            pending.update(pool.submit(download_gust, archive, grid, row) for row in islice(rows_iter, len(finished)))
            for future in finished:
                try:
                    values.append(future.result())
                except (OSError, HTTPException, ValueError) as error:
                    failures += 1
                    print(error, flush=True)
            if len(values) < 512 and pending:
                continue
            with connection.transaction(), connection.cursor() as cursor:
                cursor.executemany(f"""
                    UPDATE {TABLE} SET wind_gust_surface=%s
                    WHERE issued_at=%s AND lead_hour=%s AND grib_key=%s AND grib_etag=%s
                      AND snapshot=%s AND grid_lat=%s AND grid_lon=%s AND wind_gust_surface IS NULL
                """, ((*row, SNAPSHOT, *grid) for row in values))
            completed += len(values)
            values.clear()
            print(f"Surface gust: {completed:,}/{len(rows):,} saved, {failures:,} failed, "
                  f"{time.monotonic()-started:.0f}s", flush=True)
    if failures:
        raise ValueError(f"{failures:,} gust hours need a retry")


def backfill_wind(grid, first, stop, workers, direct_archive, field):
    with local_database().connect() as handle:
        connection = handle.connection.driver_connection
        with connection.transaction(), connection.cursor() as cursor:
            ensure_table(cursor)
            coverage = read_coverage(cursor, grid, first, stop)
        expected_runs = ((first + DAY * index, cycle) for index in range((stop - first).days) for cycle in CYCLES)
        missing_runs = [key for key in expected_runs if coverage.get(key) != len(seven_day_leads(key[1]))]
        if missing_runs:
            raise ValueError(f"{len(missing_runs)} base forecast runs missing. Run download first.")
        if field in ("80m", "all"):
            download_eighty_metre_wind(connection, grid, first, stop, workers, direct_archive)
        if field in ("gust", "all"):
            backfill_gust(connection, grid, first, stop, workers)
        columns = {"80m": tuple(WIND_80_VARIABLES), "gust": WIND_FIELDS[-1:], "all": WIND_FIELDS}[field]
        missing = " OR ".join(f"{column} IS NULL" for column in columns)
        with connection.cursor() as cursor:
            count, = cursor.execute(f"""
                SELECT count(*) FROM {TABLE} WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s
                AND target_day >= %s AND target_day < %s AND ({missing})
            """, (SNAPSHOT, *grid, first, stop)).fetchone()
        if count:
            raise ValueError(f"{count:,} rows still missing {field} wind fields. Rerun download-wind to resume.")
        print(f"Verified {field} wind fields on {sum(coverage.values()):,} PostgreSQL rows", flush=True)

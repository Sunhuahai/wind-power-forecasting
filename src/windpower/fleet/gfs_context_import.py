"""Register the real 12Z f022–f027 wind context and NOAA publication metadata."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from datetime import date

from windpower.fleet.data import DAY, GFS_12Z_CONTEXT_TABLE, HOUR, day_times, local_database
from windpower.fleet.gfs_seven_days import DirectArchive, PointClient, SNAPSHOT, WIND_80_VARIABLES, public_objects

LEADS = tuple(range(22, 28))
FIELDS = {"wind_u_100m": "m s-1", "wind_v_100m": "m s-1", **WIND_80_VARIABLES}


def download_context(first: date, stop: date, workers: int, *, direct_archive=False) -> None:
    with local_database().connect() as connection, connection.connection.cursor() as cursor:
        (grid,) = cursor.execute("""
            SELECT DISTINCT grid_lat, grid_lon FROM research_nwp.fleet_gfs_7d
            WHERE snapshot=%s AND target_day >= %s AND target_day < %s
        """, (SNAPSHOT, first, stop)).fetchall()
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS {GFS_12Z_CONTEXT_TABLE} (
                snapshot text NOT NULL, grid_lat double precision NOT NULL, grid_lon double precision NOT NULL,
                target_day date NOT NULL, issued_at timestamptz NOT NULL, valid_at timestamptz NOT NULL,
                public_at timestamptz NOT NULL, lead_hour smallint NOT NULL CHECK (lead_hour BETWEEN 22 AND 27),
                grib_key text NOT NULL, grib_etag text NOT NULL,
                wind_u_100m double precision, wind_v_100m double precision,
                wind_u_80m double precision, wind_v_80m double precision, wind_gust_surface double precision,
                PRIMARY KEY (snapshot, grid_lat, grid_lon, issued_at, lead_hour),
                CHECK (valid_at = issued_at + lead_hour * interval '1 hour' AND public_at >= issued_at)
            )
        """)
        complete = {row[0] for row in cursor.execute(f"""
            SELECT target_day FROM {GFS_12Z_CONTEXT_TABLE} WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s
            AND target_day >= %s AND target_day < %s GROUP BY target_day HAVING count(*)=6
        """, (SNAPSHOT, *grid, first, stop))}
        connection.connection.commit()
        pending = [first + day * DAY for day in range((stop - first).days) if first + day * DAY not in complete]
        if not pending:
            print("12Z context already registered")
            return

        source = DirectArchive(grid, FIELDS) if direct_archive else nullcontext(PointClient(FIELDS))
        with source as archive, ThreadPoolExecutor(max_workers=workers) as pool:
            def fetch_day(day):
                issued, midnight, _ = day_times(day, 12)
                options = {} if direct_archive else {"valid_end": midnight}
                fields = archive.fields(grid, issued, midnight - 6 * HOUR, LEADS, **options)
                releases = public_objects(issued, LEADS)
                return [(SNAPSHOT, *grid, day, issued, issued + lead * HOUR, released, lead, key, tag, *values)
                        for lead, (released, key, tag), values in zip(LEADS, releases, zip(*fields, strict=True), strict=True)]

            jobs = {pool.submit(fetch_day, day): day for day in pending}
            failures = []
            count = 0
            for job in as_completed(jobs):
                try:
                    rows = job.result()
                except Exception as exc:
                    failures.append((jobs[job], str(exc)))
                    continue
                cursor.executemany(f"""
                    INSERT INTO {GFS_12Z_CONTEXT_TABLE}
                    (snapshot, grid_lat, grid_lon, target_day, issued_at, valid_at, public_at, lead_hour,
                     grib_key, grib_etag, wind_u_100m, wind_v_100m, wind_u_80m, wind_v_80m)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT DO NOTHING
                """, rows)
                connection.connection.commit()
                count += 1
                if count % 50 == 0 or count == len(pending):
                    print(f"12Z wind context registered for {count}/{len(pending)} additional days", flush=True)
            if failures:
                day, cause = failures[0]
                raise RuntimeError(f"12Z context failed on {len(failures)} days; first failure {day}: {cause}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=date.fromisoformat)
    parser.add_argument("stop_exclusive", type=date.fromisoformat)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--direct-archive", action="store_true")
    args = parser.parse_args()
    download_context(args.start, args.stop_exclusive, args.workers, direct_archive=args.direct_archive)

"""Register short-range center wind or 3×3 forecast tiles from a pinned GFS snapshot."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, time
from time import sleep

import numpy as np

from windpower.fleet.data import GFS_WIND_TILES_TABLE, HOUR, local_database
from windpower.fleet.gfs_seven_days import DirectArchive, SNAPSHOT, public_objects

WIND = {"wind_u_100m": "m s-1", "wind_v_100m": "m s-1"}


def native_lead_hours(first, last):
    return tuple(lead for lead in range(first, last + 1) if lead <= 120 or lead % 3 == 0)


def download_wind_tiles(first, stop, hours, cycles, radius, *, batch_size=64):
    """Import exchangeable time slabs, checking each NOAA object's release metadata."""
    import zarr

    with local_database().connect() as db, db.connection.cursor() as cursor:
        (grid,) = cursor.execute("""
            SELECT DISTINCT grid_lat, grid_lon FROM research_nwp.fleet_gfs_7d WHERE snapshot=%s
        """, (SNAPSHOT,)).fetchall()
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS {GFS_WIND_TILES_TABLE} (
                snapshot text NOT NULL, grid_lat double precision NOT NULL, grid_lon double precision NOT NULL,
                radius smallint NOT NULL CHECK (radius IN (0,1)), issued_at timestamptz NOT NULL,
                lead_hour smallint NOT NULL, public_at timestamptz NOT NULL, grib_key text NOT NULL,
                grib_etag text NOT NULL, wind double precision[] NOT NULL,
                PRIMARY KEY (snapshot,grid_lat,grid_lon,radius,issued_at,lead_hour),
                CHECK (public_at >= issued_at AND array_length(wind,1) = 2*(2*radius+1)^2)
            )
        """)
        complete = {row[0] for row in cursor.execute(f"""
            SELECT issued_at FROM {GFS_WIND_TILES_TABLE}
            WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s AND radius=%s
                AND issued_at >= %s AND issued_at < %s AND lead_hour >= %s AND lead_hour <= %s
            GROUP BY issued_at HAVING count(*) = %s
        """, (SNAPSHOT, *grid, radius, first, stop, hours[0], hours[-1], len(hours)))}
        center_releases = {}
        if radius == 1:
            for issue, lead, public, key, etag in cursor.execute(f"""
                SELECT issued_at, lead_hour, public_at, grib_key, grib_etag FROM {GFS_WIND_TILES_TABLE}
                WHERE snapshot=%s AND grid_lat=%s AND grid_lon=%s AND radius=0
                  AND issued_at >= %s AND issued_at < %s AND lead_hour = ANY(%s)
            """, (SNAPSHOT, *grid, first, stop, list(hours))):
                center_releases.setdefault(issue, {})[lead] = (public, key, etag)
        db.connection.commit()

        issued = [first + index * HOUR for index in range(0, int((stop-first)/HOUR), 6)
                  if (first + index * HOUR).hour in cycles and first + index * HOUR not in complete]
        if not issued:
            print(f"Radius {radius} wind tiles already registered")
            return
        archive = DirectArchive(grid, WIND)
        lat, lon = archive.indices
        bounds = slice(lat - radius, lat + radius + 1), slice(lon - radius, lon + radius + 1)
        lead_ids = [archive.leads[lead * 3600] for lead in hours]
        if lead_ids != list(range(lead_ids[0], lead_ids[-1] + 1)):
            raise ValueError("Requested hours are not contiguous")
        hslice = slice(lead_ids[0], lead_ids[-1] + 1)

        def releases(issue):
            # Both radii come from the same archived GRIB object at each issue and lead.
            known = center_releases.get(issue, {})
            if all(lead in known for lead in hours):
                return [known[lead] for lead in hours]
            try:
                return public_objects(issue, hours)
            except OSError:
                return public_objects(issue, hours)

        def read(array, indices):
            for retry in range(3):
                try:
                    return array.oindex[indices, hslice, *bounds]
                except (OSError, RuntimeError):
                    if retry == 2:
                        raise
                    sleep(2**retry)

        with zarr.config.set({"async.concurrency": batch_size}), ThreadPoolExecutor(max_workers=12) as pool:
            for start in range(0, len(issued), batch_size):
                stamps = issued[start:start + batch_size]
                metadata = [pool.submit(releases, issue) for issue in stamps]
                indices = np.array([archive.inits[int(issue.timestamp())] for issue in stamps])
                fields = [pool.submit(read, array, indices) for array in archive.arrays]
                wind = np.stack([field.result() for field in fields], axis=-1)
                rows = []
                for issue, tile, request in zip(stamps, wind, metadata, strict=True):
                    for lead, values, (public, key, etag) in zip(hours, tile, request.result(), strict=True):
                        values = [float(value) if np.isfinite(value) else None for value in values.ravel()]
                        rows.append((SNAPSHOT, *grid, radius, issue, lead, public, key, etag, values))
                cursor.executemany(f"""
                    INSERT INTO {GFS_WIND_TILES_TABLE}
                    (snapshot, grid_lat, grid_lon, radius, issued_at, lead_hour, public_at, grib_key, grib_etag, wind)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING
                """, rows)
                db.connection.commit()
                if start % (5 * batch_size) == 0 or start + batch_size >= len(issued):
                    print(f"radius {radius}: {min(start + batch_size, len(issued))}/{len(issued)} runs committed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=date.fromisoformat, help="inclusive UTC initiation date")
    parser.add_argument("stop", type=date.fromisoformat, help="exclusive UTC initiation date")
    parser.add_argument("--radius", type=int, choices=(0, 1), required=True)
    parser.add_argument("--cycles", type=int, nargs="+", choices=(0, 6, 12, 18))
    parser.add_argument("--first-lead", type=int, required=True)
    parser.add_argument("--last-lead", type=int, required=True)
    args = parser.parse_args()
    if not args.first < args.stop or not 0 <= args.first_lead <= args.last_lead <= 384:
        parser.error("Expected an increasing date window and an inclusive lead interval in 0–384")
    hours = native_lead_hours(args.first_lead, args.last_lead)
    if not hours:
        parser.error("No native GFS lead hours in the requested interval")
    first, stop = (datetime.combine(value, time.min, UTC) for value in (args.first, args.stop))
    cycles = tuple(args.cycles) if args.cycles is not None else ((0, 6, 12, 18) if args.radius == 0 else (18,))
    download_wind_tiles(first, stop, hours, cycles, args.radius)


if __name__ == "__main__":
    main()

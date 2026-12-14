"""Import and align NOAA GEFS statistics from the pinned dynamical.org archive."""
import argparse
import json

import numpy as np

from windpower.fleet.data import local_database
from windpower.fleet.ensemble_archive import (
    FIRST_ISSUE, NATIVE_LEADS, STOP_ISSUE, complete_issues, create_point_table, ensemble_statistics,
    import_batches, insert_point_rows, issue_times, load_point_context, open_wind_archive, point_rows,
    registered_grid, wind_points,
)


STORE = ("https://dynamical-noaa-gefs.s3.us-west-2.amazonaws.com/"
         "noaa-gefs-forecast-35-day/v0.2.0.icechunk")
TABLE = "research_nwp.fleet_gefs_ens_stats"
MEMBERS = 31
EARLY_LEADS = np.arange(0, 31, 3)


def load_gefs_context(snapshot, grid, first, stop, lead_day):
    return load_point_context(TABLE, MEMBERS, snapshot, grid, first, stop, lead_day)


def import_archive(snapshot, gfs_snapshot, *, workers=12, hours=NATIVE_LEADS):
    db = local_database()
    with db.begin() as handle, handle.connection.cursor() as cursor:
        grid = registered_grid(cursor, gfs_snapshot)
        create_point_table(cursor, TABLE, MEMBERS)
        complete = complete_issues(cursor, TABLE, snapshot, grid, hours)
    arrays, inits, leads, (lat, lon), _ = open_wind_archive(STORE, snapshot, grid, MEMBERS)
    lead_indices = [leads[int(hour)] for hour in hours]
    latitudes = np.full(len(hours), lat)
    longitudes = np.full(len(hours), lon)
    requested = issue_times(FIRST_ISSUE, STOP_ISSUE)
    available = [issued for issued in requested if int(issued.timestamp()) in inits]
    pending = [issued for issued in available if issued not in complete]
    print(json.dumps({"snapshot": snapshot, "grid": grid, "grid_indices": [lat, lon], "requested_issues": len(requested),
                      "pending_issues": len(pending), "missing_source_issues": [issued.date().isoformat()
                      for issued in requested if int(issued.timestamp()) not in inits]}), flush=True)

    def read(issued):
        u, v = wind_points(arrays, inits[int(issued.timestamp())], lead_indices, latitudes, longitudes, MEMBERS)
        stats, counts = ensemble_statistics(u, v, MEMBERS)
        return point_rows(snapshot, grid, issued, hours, stats, counts)

    def write(batch):
        rows = [row for point in batch for row in point]
        with db.begin() as handle, handle.connection.cursor() as cursor:
            insert_point_rows(cursor, TABLE, rows)
        return {"point_rows": len(rows)}

    import_batches(pending, read, write, workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot")
    parser.add_argument("--gfs-snapshot", required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--early-leads", action="store_true",
                        help="Archive f000-f030 step-3 leads for ultra-short rolling inputs instead of NATIVE_LEADS")
    args = parser.parse_args()
    import_archive(args.snapshot, args.gfs_snapshot, workers=args.workers,
                   hours=EARLY_LEADS if args.early_leads else NATIVE_LEADS)

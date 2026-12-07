"""Import the delivered hourly weather into the local research database."""
from __future__ import annotations

import argparse
import csv
import io
import json
import tarfile
from datetime import datetime
from pathlib import Path, PurePosixPath

from psycopg.types.json import Jsonb

from scripts.import_fleet_gfs_d1 import local_database
from scripts.run_fleet_scada_baseline import CONFIG
from windpower.data.quality_scada import parse_number
from windpower.data.scada_f01 import sha256_of

TABLE = "research_nwp.fleet_field_hourly"
WINDS = ("wind_speed_100m", "wind_direction_100m", "wind_speed_10m", "wind_direction_10m")


def field_rows(archive, digest, turbines):
    with tarfile.open(archive) as tar:
        member, = [entry for entry in tar.getmembers() if entry.isfile()
                   and PurePosixPath(entry.name).name == "ALL_10_TURBINES_WEATHER.csv"]
        with io.TextIOWrapper(tar.extractfile(member), encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                turbine = row.pop("turbine_id")
                valid = datetime.strptime(row.pop("time"), "%Y/%m/%d %H:%M")
                if turbine not in turbines or valid.minute:
                    raise ValueError("Unexpected turbine or hourly timestamp in delivered weather")
                winds = [parse_number(row[name])[0] for name in WINDS]
                winds = [v if v is not None and v >= 0 and (i % 2 == 0 or v <= 360) else None
                         for i, v in enumerate(winds)]
                for coordinate in ("latitude", "longitude"):
                    row.pop(coordinate)
                yield digest, turbine, valid, winds, Jsonb(row)


def run(archive):
    cfg = json.loads(CONFIG.read_text())
    digest = sha256_of(archive)
    if digest != cfg["archive_sha256"]:
        raise ValueError("Expected the registered SCADA and weather delivery")
    with local_database().begin() as connection, connection.connection.driver_connection.cursor() as cursor:
        cursor.execute("SELECT pg_advisory_xact_lock(hashtext('research_nwp.fleet_field_hourly'))")
        cursor.execute("CREATE SCHEMA IF NOT EXISTS research_nwp")
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS {TABLE} (
                archive_sha256 text NOT NULL,
                turbine text NOT NULL,
                valid_at timestamp NOT NULL,
                winds double precision[] NOT NULL CHECK (cardinality(winds) = 4),
                source_fields jsonb NOT NULL,
                issued_at timestamptz,
                received_at timestamptz,
                PRIMARY KEY (archive_sha256, turbine, valid_at)
            )
        """)
        existing = cursor.execute(f"SELECT 1 FROM {TABLE} WHERE archive_sha256=%s LIMIT 1",
                                  (digest,)).fetchone()
        if not existing:
            with cursor.copy(f"COPY {TABLE} (archive_sha256,turbine,valid_at,winds,source_fields) FROM STDIN") as copy:
                for row in field_rows(archive, digest, set(cfg["turbines"])):
                    copy.write_row(row)
        groups = cursor.execute(f"""
            SELECT turbine, count(*), min(valid_at), max(valid_at),
                   count(*) FILTER (WHERE winds[1] IS NOT NULL AND winds[2] IS NOT NULL)
            FROM {TABLE} WHERE archive_sha256=%s GROUP BY turbine ORDER BY turbine
        """, (digest,)).fetchall()
        if {row[0] for row in groups} != set(cfg["turbines"]):
            raise ValueError("Delivered weather must cover all registered turbines")
    return dict(rows=sum(r[1] for r in groups), first=min(r[2] for r in groups),
                last=max(r[3] for r in groups), usable_hub_wind=sum(r[4] for r in groups),
                reused=bool(existing), historical_receipt_verified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(run(parser.parse_args().archive), ensure_ascii=False, indent=2, default=str))

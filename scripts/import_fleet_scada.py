"""Import the registered ten-turbine research delivery into local PostgreSQL."""
from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import tarfile
from datetime import datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryFile
from zipfile import ZipFile

from scripts.import_fleet_gfs_d1 import confirmed_grid, local_database
from scripts.run_fleet_d1_accuracy80 import STATE_FIELDS
from scripts.run_fleet_scada_baseline import CONFIG, ROW_FIELDS
from windpower.data.quality_scada import FIELD_MAP, parse_number
from windpower.data.scada_f01 import sha256_of
from windpower.data.scada_grid import STEP_MINUTES

SCADA_COLUMNS = tuple(FIELD_MAP[field] for field in (ROW_FIELDS[2], *STATE_FIELDS))
SCHEMA = """
CREATE SCHEMA IF NOT EXISTS research_scada;
CREATE TABLE IF NOT EXISTS research_scada.fleet_deliveries (
    archive_sha256 text PRIMARY KEY,
    grid_lat double precision NOT NULL,
    grid_lon double precision NOT NULL,
    ingested_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE IF NOT EXISTS research_scada.fleet_files (
    file_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    archive_sha256 text NOT NULL REFERENCES research_scada.fleet_deliveries,
    partition_name text NOT NULL,
    turbine text NOT NULL,
    source_member text NOT NULL,
    row_count integer NOT NULL DEFAULT 0,
    UNIQUE (archive_sha256, partition_name, turbine)
);
CREATE TABLE IF NOT EXISTS research_scada.fleet_scada_10m (
    file_id bigint NOT NULL REFERENCES research_scada.fleet_files,
    observed_at timestamp NOT NULL,
    grid_active_power_kw double precision,
    nacelle_wind_speed_ms double precision,
    fault_h double precision,
    maintenance_h double precision,
    generating_h double precision,
    PRIMARY KEY (file_id, observed_at)
);
"""


def read_member(zipped, member, turbine):
    with io.TextIOWrapper(zipped.open(member), encoding="gb18030", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        time_col, turbine_col, *value_cols = (
            header.index(field) for field in (*ROW_FIELDS, *STATE_FIELDS)
        )
        for row in rows:
            if len(row) == len(header) + 1 and row[-1] == "":
                row = row[:-1]
            if len(row) != len(header) or row[turbine_col] != turbine:
                raise ValueError(f"Invalid turbine or row width in {member}:{rows.line_num}")
            timestamp = datetime.fromisoformat(row[time_col].replace("/", "-"))
            if (timestamp.tzinfo is not None or timestamp.minute % STEP_MINUTES
                    or timestamp.second or timestamp.microsecond):
                raise ValueError(f"Invalid source timestamp in {member}:{rows.line_num}")
            yield timestamp, *(parse_number(row[column])[0] for column in value_cols)


def copy_delivery(cursor, archive, digest, turbines):
    suffix = "号风机十分钟数据.csv"
    with tarfile.open(archive) as outer, TemporaryFile() as stage:
        inner, = [entry for entry in outer.getmembers() if entry.isfile() and entry.name.endswith(".zip")]
        with outer.extractfile(inner) as source:
            shutil.copyfileobj(source, stage)
        stage.seek(0)
        with ZipFile(stage, metadata_encoding="gb18030") as zipped:
            members = [PurePosixPath(name) for name in zipped.namelist() if name.endswith(suffix)]
            partitions = {member.parent.name for member in members}
            expected = {(partition, turbine) for partition in partitions for turbine in turbines}
            observed = {(member.parent.name, member.name.removesuffix(suffix)) for member in members}
            if not expected or observed != expected or len(members) != len(expected):
                raise ValueError("Expected one CSV per turbine in every source partition")
            for member in sorted(members):
                turbine = member.name.removesuffix(suffix)
                file_id, = cursor.execute(
                    "INSERT INTO research_scada.fleet_files "
                    "(archive_sha256, partition_name, turbine, source_member) VALUES (%s, %s, %s, %s) "
                    "RETURNING file_id",
                    (digest, member.parent.name, turbine, str(member)),
                ).fetchone()
                count = 0
                with cursor.copy(
                    "COPY research_scada.fleet_scada_10m (file_id, observed_at, "
                    + ", ".join(SCADA_COLUMNS) + ") FROM STDIN"
                ) as copy:
                    for row in read_member(zipped, str(member), turbine):
                        copy.write_row((file_id, *row))
                        count += 1
                if not count:
                    raise ValueError(f"Empty SCADA file: {member}")
                cursor.execute(
                    "UPDATE research_scada.fleet_files SET row_count = %s WHERE file_id = %s",
                    (count, file_id),
                )


def verify_delivery(cursor, digest, turbines):
    rows = cursor.execute(
        """
        SELECT f.partition_name, f.turbine, f.row_count, count(s.file_id),
               min(s.observed_at), max(s.observed_at), count(s.grid_active_power_kw),
               count(*) FILTER (WHERE s.grid_active_power_kw < 0)
        FROM research_scada.fleet_files f
        LEFT JOIN research_scada.fleet_scada_10m s USING (file_id)
        WHERE f.archive_sha256 = %s
        GROUP BY f.file_id
        """, (digest,),
    ).fetchall()
    if not rows or any(declared != saved or saved == 0 for _, _, declared, saved, *_ in rows):
        raise ValueError("SCADA readback differs from the source file counts")
    groups = {}
    for partition, turbine, *_ in rows:
        groups.setdefault(partition, set()).add(turbine)
    if any(group != set(turbines) for group in groups.values()):
        raise ValueError("Database partitions differ from the registered fleet")
    return dict(
        files=len(rows), partitions=len(groups), turbines=len(turbines), rows=sum(row[3] for row in rows),
        first=min(row[4] for row in rows), last=max(row[5] for row in rows),
        power_values=sum(row[6] for row in rows), negative_power_values=sum(row[7] for row in rows),
    )


def run(archive):
    cfg = json.loads(CONFIG.read_text())
    digest = sha256_of(archive)
    if digest != cfg["archive_sha256"]:
        raise ValueError("SCADA archive differs from the registered delivery")
    with local_database().begin() as conn, conn.connection.driver_connection.cursor() as cursor:
        cursor.execute("SELECT pg_advisory_xact_lock(hashtext('research_scada.fleet_import'))")
        cursor.execute(SCHEMA)
        existing = cursor.execute(
            "SELECT 1 FROM research_scada.fleet_deliveries WHERE archive_sha256 = %s", (digest,),
        ).fetchone()
        if not existing:
            cursor.execute("INSERT INTO research_scada.fleet_deliveries "
                           "(archive_sha256, grid_lat, grid_lon) VALUES (%s, %s, %s)",
                           (digest, *confirmed_grid(archive, cfg)))
            copy_delivery(cursor, archive, digest, cfg["turbines"])
        report = verify_delivery(cursor, digest, cfg["turbines"])
    return dict(archive_sha256=digest, reused=bool(existing), **report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), ensure_ascii=False, indent=2, default=str))

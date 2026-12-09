"""Backfill rolling pitch and rotor observations through a registered validation cutoff."""
from __future__ import annotations

import argparse
import csv
import io
import tarfile
from datetime import datetime, time
from pathlib import Path
from zipfile import ZipFile

from windpower.data.quality_scada import FIELD_MAP, parse_number
from windpower.data.scada_f01 import sha256_of
from windpower.fleet.data import SCADA_MECHANICAL_COLUMNS, local_database
from windpower.fleet.experiment_config import parse_experiment_config


def mechanical_rows(stream, turbine, start, stop):
    original_names = {value: name for name, value in FIELD_MAP.items()}
    fields = [original_names[column] for column in SCADA_MECHANICAL_COLUMNS]
    rows = csv.DictReader(stream)
    if missing := set(("统计时间", "设备名称", *fields)) - set(rows.fieldnames or ()):
        raise ValueError(f"Mechanical SCADA member for {turbine} lacks fields: {', '.join(sorted(missing))}")
    last = None
    for row in rows:
        observed = datetime.fromisoformat(row["统计时间"].replace("/", "-"))
        if observed >= stop:
            break
        if (last is not None and observed <= last) or row["设备名称"] != turbine:
            raise ValueError("Unexpected turbine or timestamp order in mechanical SCADA")
        last = observed
        if observed >= start:
            yield observed, *(parse_number(row[name])[0] for name in fields)


def import_mechanical(archive, config):
    data = config.document["data"]
    digest = data["scada"]["archive_sha256"]
    if sha256_of(archive) != digest:
        raise ValueError("Mechanical SCADA archive differs from the registered delivery")
    start, stop = (datetime.combine(day, time.min) for day in (
        config.windows.train_start, config.windows.validation_end_exclusive,
    ))
    with local_database().begin() as conn, conn.connection.driver_connection.cursor() as cursor:
        cursor.execute("SELECT pg_advisory_xact_lock(hashtext('research_scada.fleet_mechanics_10m'))")
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS research_scada.fleet_mechanics_10m (
                file_id bigint NOT NULL,
                observed_at timestamp NOT NULL,
                pitch1_deg double precision, pitch2_deg double precision, pitch3_deg double precision,
                rotor_rpm double precision,
                PRIMARY KEY (file_id, observed_at),
                FOREIGN KEY (file_id, observed_at) REFERENCES research_scada.fleet_scada_10m (file_id, observed_at)
            )
        """)
        members = cursor.execute("""
            SELECT f.file_id, f.turbine, f.source_member, count(*), count(m.file_id)
            FROM research_scada.fleet_files f
            JOIN research_scada.fleet_scada_10m s USING (file_id)
            LEFT JOIN research_scada.fleet_mechanics_10m m USING (file_id, observed_at)
            WHERE f.archive_sha256=%s AND f.turbine=ANY(%s) AND s.observed_at >= %s AND s.observed_at < %s
            GROUP BY f.file_id ORDER BY f.file_id
        """, (digest, data["turbines"], start, stop)).fetchall()
        if {row[1] for row in members} != set(data["turbines"]):
            raise ValueError("Import the registered SCADA power archive before backfilling mechanics")
        with tarfile.open(archive) as source:
            inner, = [member for member in source.getmembers() if member.isfile() and member.name.endswith(".zip")]
            with ZipFile(source.extractfile(inner), metadata_encoding="gb18030") as zipped:
                for file_id, turbine, member, expected, present in members:
                    if present == expected:
                        continue
                    if present:
                        raise ValueError(f"Partial mechanical SCADA coverage for registered file {file_id}")
                    with io.TextIOWrapper(zipped.open(member), encoding="gb18030", newline="") as stream, cursor.copy(
                        "COPY research_scada.fleet_mechanics_10m FROM STDIN"
                    ) as copy:
                        seen = 0
                        for row in mechanical_rows(stream, turbine, start, stop):
                            copy.write_row((file_id, *row))
                            seen += 1
                        if seen != expected:
                            raise ValueError(f"Mechanical SCADA row count differs for {turbine}: {seen} vs {expected}")
    return sum(row[3] for row in members)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    print(import_mechanical(args.archive, parse_experiment_config(args.config.read_bytes())))

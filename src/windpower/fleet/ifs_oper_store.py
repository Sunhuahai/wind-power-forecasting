"""Immutable ECMWF 12Z/18Z snapshots in the local TimescaleDB research schema."""
from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import json

from psycopg.types.json import Jsonb

from windpower.fleet.data import DAY, local_database

TILES = "research_nwp.fleet_ecmwf_12z_tiles"
MEMBERS = "research_nwp.fleet_ecmwf_12z_members"


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def verify_snapshot(payload, snapshot):
    if hashlib.sha256(payload).hexdigest() != snapshot:
        raise ValueError("ECMWF 12Z snapshot checksum mismatch")


def _ensure_tables(cursor):
    if not cursor.execute("SELECT 1 FROM pg_extension WHERE extname='timescaledb'").fetchone():
        raise RuntimeError("ECMWF 12Z storage requires TimescaleDB on the local windpower database")
    # Serialize the first-time DDL when two sources are published concurrently.
    cursor.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (TILES,))
    cursor.execute("CREATE SCHEMA IF NOT EXISTS research_nwp")
    cursor.execute(f"""
        CREATE TABLE IF NOT EXISTS {TILES} (
            model text NOT NULL CONSTRAINT fleet_ecmwf_12z_tiles_model_check
                CHECK (model IN ('ifs', 'aifs-single', 'aifs-single-18z')),
            issued_at timestamptz NOT NULL,
            lead_hour smallint NOT NULL,
            tile_sha256 text NOT NULL CHECK (length(tile_sha256) = 64),
            wind double precision[] NOT NULL CHECK (array_dims(wind) = '[1:3][1:3][1:2]'),
            provenance jsonb NOT NULL,
            PRIMARY KEY (model, issued_at, lead_hour, tile_sha256)
        )
    """)
    cursor.execute(f"""
        SELECT create_hypertable('{TILES}', 'issued_at', chunk_time_interval => INTERVAL '90 days',
                                 if_not_exists => TRUE, create_default_indexes => FALSE)
    """)
    # Existing databases predate the AIFS 18Z snapshot source; widen the model check in place.
    definition = cursor.execute("""
        SELECT pg_get_constraintdef(oid) FROM pg_constraint
        WHERE conrelid = to_regclass(%s) AND conname = 'fleet_ecmwf_12z_tiles_model_check'
    """, (TILES,)).fetchone()
    if definition is None or "'aifs-single-18z'" not in definition[0]:
        cursor.execute(f"ALTER TABLE {TILES} DROP CONSTRAINT IF EXISTS fleet_ecmwf_12z_tiles_model_check")
        cursor.execute(f"""
            ALTER TABLE {TILES} ADD CONSTRAINT fleet_ecmwf_12z_tiles_model_check
            CHECK (model IN ('ifs', 'aifs-single', 'aifs-single-18z'))
        """)
    cursor.execute(f"""
        CREATE TABLE IF NOT EXISTS {MEMBERS} (
            snapshot text NOT NULL CHECK (length(snapshot) = 64),
            model text NOT NULL,
            issued_at timestamptz NOT NULL,
            lead_hour smallint NOT NULL,
            tile_sha256 text NOT NULL,
            PRIMARY KEY (snapshot, model, issued_at, lead_hour)
        )
    """)


def _read(cursor, model, snapshot):
    # Verify the *entire* pinned manifest, even when a run requests just one day.
    records = cursor.execute(f"""
        SELECT t.issued_at, t.lead_hour, t.wind, t.provenance
        FROM {MEMBERS} m JOIN {TILES} t USING (model, issued_at, lead_hour, tile_sha256)
        WHERE m.snapshot = %s AND m.model = %s ORDER BY t.issued_at, t.lead_hour
    """, (snapshot, model))
    rows = []
    for issued, lead, wind, provenance in records:
        issued = issued.astimezone(UTC)
        if issued.isoformat() != provenance["issued"]:
            raise ValueError("ECMWF 12Z issuance mismatch")
        target = issued.date() + 2 * DAY
        rows.append([target.isoformat(), lead, provenance | {"wind": wind}])
    if not rows:
        raise ValueError(f"No registered {model} 12Z snapshot {snapshot}")
    verify_snapshot(canonical_bytes(rows), snapshot)
    return rows


def read_snapshot(model, snapshot):
    with local_database().connect() as conn, conn.connection.cursor() as cursor:
        return _read(cursor, model, snapshot)


def _publish(cursor, model, snapshot, rows):
    _ensure_tables(cursor)
    tiles, members = [], []
    for _, lead, row in rows:
        digest = hashlib.sha256(canonical_bytes(row)).hexdigest()
        key = model, datetime.fromisoformat(row["issued"]), lead, digest
        provenance = {k: v for k, v in row.items() if k != "wind"}
        tiles.append((*key, row["wind"], Jsonb(provenance)))
        members.append((snapshot, *key))
    cursor.executemany(f"""
        INSERT INTO {TILES} (model, issued_at, lead_hour, tile_sha256, wind, provenance)
        VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING
    """, tiles)
    inserted = cursor.rowcount
    cursor.executemany(f"""
        INSERT INTO {MEMBERS} (snapshot, model, issued_at, lead_hour, tile_sha256)
        VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING
    """, members)
    # A conflicting or truncated reconstruction must roll back both writes.
    _read(cursor, model, snapshot)
    return inserted


def publish_snapshot(model, snapshot, rows):
    with local_database().begin() as conn, conn.connection.cursor() as cursor:
        return _publish(cursor, model, snapshot, rows)

"""Timescale integration test. All synthetic writes (including DDL) are rolled back."""
import hashlib
import os
from datetime import date

import numpy as np
import pytest

from windpower.fleet import ifs_oper_store as store
from windpower.fleet.data import day_times, local_database
from windpower.fleet.ifs_oper_archive import GRID, object_key


def _entry(lead, speed):
    target = date(2025, 11, 1)
    issued, _, cutoff = day_times(target, 12)
    return [target.isoformat(), lead, {
        "key": object_key(target, lead), "grid": list(GRID),
        "issued": issued.isoformat(), "modified": cutoff.isoformat(),
        "etag": "synthetic", "ranges": {"100u": [0, 9], "100v": [10, 19]},
        "sha256": {"100u": "a"*64, "100v": "b"*64},
        "wind": np.tile([speed, -1.25], (3, 3, 1)).tolist(),
    }]


def _digest(rows):
    return hashlib.sha256(store.canonical_bytes(rows)).hexdigest()


@pytest.mark.skipif(os.getenv("WINDPOWER_TEST_DB") != "1", reason="Requires local TimescaleDB")
def test_versioned_tiles_deduplicate_and_rollback():
    first = [_entry(27, 0.5), _entry(30, 1.0)]
    updated = [first[0], _entry(30, 2.0), _entry(33, 3.0)]
    with local_database().connect() as conn, conn.connection.cursor() as cursor:
        # Use an explicit SQLAlchemy transaction so close always rolls the DDL back.
        transaction = conn.begin()
        try:
            assert store._publish(cursor, "ifs", _digest(first), first) == 2
            assert store._publish(cursor, "ifs", _digest(first), first) == 0
            assert store._publish(cursor, "ifs", _digest(updated), updated) == 2
            assert store._read(cursor, "ifs", _digest(first)) == first
            assert store._read(cursor, "ifs", _digest(updated)) == updated
            with pytest.raises(ValueError, match="No registered"):
                store._read(cursor, "aifs-single", _digest(first))
            with pytest.raises(ValueError, match="checksum"), conn.begin_nested():
                store._publish(cursor, "ifs", "0"*64, [_entry(36, 1.0)])
            with pytest.raises(ValueError, match="No registered"):
                store._read(cursor, "ifs", "0"*64)
        finally:
            transaction.rollback()


@pytest.mark.skipif(os.getenv("WINDPOWER_TEST_DB") != "1", reason="Requires local TimescaleDB")
def test_aifs_18z_snapshot_is_isolated_from_12z_model():
    target = date(2025, 11, 1)
    issued, _, cutoff = day_times(target, 18)
    row = [target.isoformat(), 18, {
        "key": object_key(target, 18, "aifs-single-18z"), "grid": list(GRID),
        "issued": issued.isoformat(), "modified": cutoff.isoformat(),
        "etag": "synthetic", "ranges": {"100u": [0, 9], "100v": [10, 19]},
        "sha256": {"100u": "c" * 64, "100v": "d" * 64},
        "wind": np.ones((3, 3, 2)).tolist(),
    }]
    digest = _digest([row])
    with local_database().connect() as conn, conn.connection.cursor() as cursor:
        transaction = conn.begin()
        try:
            assert store._publish(cursor, "aifs-single-18z", digest, [row]) == 1
            assert store._read(cursor, "aifs-single-18z", digest) == [row]
            with pytest.raises(ValueError, match="No registered"):
                store._read(cursor, "aifs-single", digest)
            with pytest.raises(ValueError, match="No registered"):
                store._read(cursor, "ifs", digest)
        finally:
            transaction.rollback()

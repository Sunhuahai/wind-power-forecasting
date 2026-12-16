from contextlib import nullcontext
from datetime import UTC, date, datetime, timedelta
import json

import numpy as np
import pytest
from typer.testing import CliRunner

from windpower.cli import app
from windpower.fleet import ifs_oper_archive as oper
from windpower.fleet import nwp_extended as ext
from windpower.fleet import nwp_sync
from windpower.fleet.data import day_times

TARGET = date(2025, 10, 20)
LIVE_TARGET = date(2026, 12, 17)


def _row(target, lead, model="ifs", modified=None):
    issued, _, cutoff = day_times(target, oper.model_cycle(model))
    return {
        "key": oper.object_key(target, lead, model),
        "grid": oper.GRID,
        "issued": issued.isoformat(),
        "modified": (modified or cutoff).isoformat(),
        "ranges": {"100u": [0, 19], "100v": [20, 39]},
        "etag": "etag",
        "sha256": {"100u": "a" * 64, "100v": "b" * 64},
        "wind": np.tile([1.0, 2.0], (3, 3, 1)).tolist(),
    }


def _write_tile(target, lead, model, modified=None):
    path = oper.tile_path(target, lead, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = _row(target, lead, model, modified)
    path.write_text(json.dumps(row))
    return row


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(oper, "CACHE", tmp_path / "ifs_oper_12z")
    monkeypatch.setattr(oper, "AIFS_CACHE", tmp_path / "aifs_single_12z")
    monkeypatch.setattr(oper, "AIFS_18Z_CACHE", tmp_path / "aifs_single_18z")
    monkeypatch.setattr(ext, "GFS_18Z_CACHE", tmp_path / "gfs_18z_sync")
    monkeypatch.setattr(ext, "GEFS_18Z_CACHE", tmp_path / "gefs_18z_sync")
    monkeypatch.setattr(ext, "IFS_ENS_00Z_CACHE", tmp_path / "ifs_ens_00z_sync")
    monkeypatch.setattr(ext, "AIFS_ENS_12Z_CACHE", tmp_path / "aifs_ens_12z_sync")
    monkeypatch.setattr(ext, "AIGFS_12Z_CACHE", tmp_path / "aigfs_12z_sync")
    monkeypatch.setattr(nwp_sync, "SYNC_DIR", tmp_path / "nwp_sync")
    return tmp_path


def test_aifs_18z_uses_exact_six_leads_and_separate_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(oper, "AIFS_18Z_CACHE", tmp_path / "aifs_single_18z")
    assert oper.AIFS_18Z_LEADS == (18, 24, 30, 36, 42, 48)
    cache, leads = oper.archive_settings("aifs-single-18z")
    assert cache == tmp_path / "aifs_single_18z" and leads == oper.AIFS_18Z_LEADS
    assert oper.object_key(TARGET, 18, "aifs-single-18z") == (
        "20251018/18z/aifs-single/0p25/oper/20251018180000-18h-oper-fc")
    assert oper.tile_path(TARGET, 18, "aifs-single-18z") == (
        tmp_path / "aifs_single_18z" / "2025-10-20" / "018.json")
    issued, _, cutoff = day_times(TARGET, 18)
    assert issued == datetime(2025, 10, 18, 18, tzinfo=UTC)
    assert cutoff == datetime(2025, 10, 19, 0, 45, tzinfo=UTC)


def test_aifs_18z_causality_rejects_late_and_out_of_lead_tiles():
    issued, _, cutoff = day_times(TARGET, 18)
    row = _row(TARGET, 18, "aifs-single-18z", modified=cutoff)
    assert oper.checked_wind(row, TARGET, 18, "aifs-single-18z").shape == (3, 3, 2)
    for bad_lead in (12, 27, 54):
        with pytest.raises(ValueError):
            oper.checked_wind(row, TARGET, bad_lead, "aifs-single-18z")
    for bad_modified in (cutoff + timedelta(seconds=1),
                         issued - timedelta(seconds=1)):
        with pytest.raises(ValueError, match="provenance"):
            oper.checked_wind(row | {"modified": bad_modified.isoformat()},
                              TARGET, 18, "aifs-single-18z")


def test_aifs_18z_index_requires_same_1800_ai_cycle_and_unique_ranges():
    target = date(2025, 10, 20)
    fields = [dict({"class": "ai"}, param=c, date="20251018", time="1800", stream="oper",
                   type="fc", step="18", levtype="sfc", _offset=i * 20, _length=20)
              for i, c in enumerate(("100u", "100v"))]
    text = "\n".join(map(json.dumps, fields))
    assert oper.wind_ranges(text, target, 18, "aifs-single-18z") == {"100u": (0, 19), "100v": (20, 39)}
    for bad in (fields[:1], [fields[0] | {"time": "1200"}, fields[1]],
                [fields[0] | {"class": "od"}, fields[1]],
                [fields[0] | {"step": "24"}, fields[1]], fields * 2):
        with pytest.raises(ValueError):
            oper.wind_ranges("\n".join(map(json.dumps, bad)), target, 18, "aifs-single-18z")


def test_fetch_tile_marks_late_publication_and_download_does_not_cache(monkeypatch, tmp_path):
    from email.utils import format_datetime
    from types import SimpleNamespace

    monkeypatch.setattr(oper, "AIFS_18Z_CACHE", tmp_path)
    issued, _, cutoff = day_times(LIVE_TARGET, 18)
    late = cutoff + timedelta(seconds=1)

    def stream(method, url, headers):
        response_headers = {"Last-Modified": format_datetime(late), "ETag": "v1",
                            "Content-Range": "bytes 0-0/2"}
        return nullcontext(SimpleNamespace(status_code=206, headers=response_headers,
                                           raise_for_status=lambda: None, read=lambda: b"x"))

    monkeypatch.setattr(oper, "wind_ranges", lambda *args: {"100u": (0, 0), "100v": (1, 1)})
    index = SimpleNamespace(raise_for_status=lambda: SimpleNamespace(content=b""))
    client = SimpleNamespace(get=lambda url: index, stream=stream)
    with pytest.raises(oper.LateObjectError) as exc:
        oper.fetch_tile(client, LIVE_TARGET, 18, "aifs-single-18z")
    assert exc.value.modified == late
    with pytest.raises(oper.LateObjectError):
        oper.download(client, LIVE_TARGET, 18, "aifs-single-18z")
    assert not oper.tile_path(LIVE_TARGET, 18, "aifs-single-18z").exists()


def test_dry_run_plan_has_no_network_or_disk_writes(isolated):
    result = CliRunner().invoke(app, ["sync-nwp", "--dry-run", "--today", "2026-12-16",
                                      "--sources", "aifs18"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["mode"] == "dry-run"
    assert report["sources"] == ["aifs_single_18z"]
    assert report["targets"] == ["2026-12-15", "2026-12-16", "2026-12-17"]
    assert len(report["plan"]) == 3
    primary = [row for row in report["plan"] if row["target_day"] == "2026-12-17"][0]
    assert primary["leads"] == [18, 24, 30, 36, 42, 48]
    assert primary["cutoff_at"] == "2026-12-16T00:45:00+00:00"
    assert not (isolated / "nwp_sync").exists()
    assert not (isolated / "aifs_single_18z").exists()


def test_backfill_dry_run_accepts_aifs18_alias_and_date_window(isolated):
    result = CliRunner().invoke(app, [
        "sync-nwp", "--dry-run", "--sources", "aifs18", "--start", "2026-12-16",
        "--stop-exclusive", "2026-12-18", "--workers", "3",
    ])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["requested_mode"] == "backfill"
    assert report["targets"] == ["2026-12-16", "2026-12-17"]
    assert {row["source"] for row in report["plan"]} == {"aifs_single_18z"}


def test_download_then_repeat_is_idempotent_and_writes_ledger(isolated):
    downloaded = []

    def fake_download(client, target, lead, model):
        downloaded.append((target, lead, model))
        return _write_tile(target, lead, model)

    first = nwp_sync.sync_window(
        [LIVE_TARGET], ["aifs_single_18z"], mode="incremental", today=date(2026, 12, 16),
        primary_target=LIVE_TARGET, client_factory=lambda: nullcontext(object()), downloader=fake_download,
        now_fn=lambda: datetime(2026, 12, 16, 0, 20, tzinfo=UTC),
    )
    assert len(downloaded) == 6
    assert first["counts"]["downloaded"] == 6 and first["counts"]["cached"] == 0
    assert first["counts"]["ok"] == 6 and first["primary_complete"] is True

    def fail_download(*args, **kwargs):
        raise AssertionError("compliant cache must be skipped without network")

    second = nwp_sync.sync_window(
        [LIVE_TARGET], ["aifs_single_18z"], mode="incremental", today=date(2026, 12, 16),
        primary_target=LIVE_TARGET, client_factory=lambda: (_ for _ in ()).throw(
            AssertionError("client must not be created")),
        downloader=fail_download,
        now_fn=lambda: datetime(2026, 12, 16, 0, 25, tzinfo=UTC),
    )
    assert second["counts"]["downloaded"] == 0
    assert second["counts"]["ok"] == 6 and second["counts"]["cached"] == 6
    assert second["primary_complete"] is True
    latest = json.loads((isolated / "nwp_sync" / "latest.json").read_text())
    assert latest["counts"]["downloaded"] == 0
    assert latest["slots"][0]["received_at"] is not None
    assert len(latest["slots"]) == 6
    lines = (isolated / "nwp_sync" / "status.jsonl").read_text().strip().splitlines()
    assert len(lines) == 12
    record = json.loads(lines[0])
    for key in ("source", "target_day", "lead", "status", "received_at",
                "last_modified_max", "cutoff_at"):
        assert key in record


def test_sync_classifies_ok_late_missing_and_error_slots(isolated):
    target = LIVE_TARGET
    issued, _, cutoff = day_times(target, 18)

    class Missing(Exception):
        response = type("Response", (), {"status_code": 404})()

    def fake_download(client, target_day, lead, model):
        if lead == 18:
            raise oper.LateObjectError("late", cutoff + timedelta(seconds=5))
        if lead == 24:
            raise Missing("not found")
        if lead == 30:
            raise RuntimeError("network broke")
        return _write_tile(target_day, lead, model)

    summary = nwp_sync.sync_window(
        [target], ["aifs_single_18z"], mode="incremental", today=date(2026, 12, 16),
        primary_target=target, client_factory=lambda: nullcontext(object()),
        downloader=fake_download,
        now_fn=lambda: datetime(2026, 12, 16, 0, 20, tzinfo=UTC),
    )
    by_lead = {slot["lead"]: slot for slot in summary["slots"]}
    assert by_lead[18]["status"] == "late"
    assert by_lead[18]["last_modified_max"] == (cutoff + timedelta(seconds=5)).isoformat()
    assert not oper.tile_path(target, 18, "aifs-single-18z").exists()
    assert by_lead[24]["status"] == "missing"
    assert by_lead[30]["status"] == "error"
    assert by_lead[36]["status"] == "ok" and by_lead[36]["action"] == "downloaded"
    assert summary["counts"]["late"] == 1 and summary["counts"]["missing"] == 1
    assert summary["counts"]["error"] == 1 and summary["counts"]["ok"] == 3
    assert summary["primary_complete"] is False


def test_health_requires_all_p0_sources_and_compliant_cutoff(isolated):
    for model in ("ifs", "aifs-single", "aifs-single-18z"):
        for lead in oper.archive_settings(model)[1]:
            _write_tile(LIVE_TARGET, lead, model)
    ok = CliRunner().invoke(app, ["sync-nwp", "--health", "--today", "2026-12-16"])
    assert ok.exit_code == 0, ok.output
    report = json.loads(ok.output)
    assert report["healthy"] is True
    assert report["target_day"] == "2026-12-17"
    assert report["cutoff_at"] == "2026-12-16T00:45:00+00:00"
    assert report["complete_slots"] == report["expected_slots"] == 21

    oper.tile_path(LIVE_TARGET, 18, "aifs-single-18z").unlink()
    bad = CliRunner().invoke(app, ["sync-nwp", "--health", "--today", "2026-12-16"])
    assert bad.exit_code == 1
    report = json.loads(bad.output)
    assert report["healthy"] is False
    aifs18 = [row for row in report["sources"] if row["source"] == "aifs_single_18z"][0]
    assert aifs18["missing_leads"] == [18] and aifs18["complete"] is False


def test_publish_db_keeps_aifs_18z_in_its_own_model(monkeypatch):
    from windpower.fleet import ifs_oper_store as store

    published = []

    def publish(model, digest, rows):
        published.append((model, len(rows)))
        return len(rows)

    monkeypatch.setattr(store, "publish_snapshot", publish)
    rows = [(TARGET.isoformat(), lead, _row(TARGET, lead, "aifs-single-18z"))
            for lead in oper.AIFS_18Z_LEADS]
    out = nwp_sync._publish_db({"aifs_single_18z": rows})
    assert out["aifs_single_18z"]["model"] == "aifs-single-18z"
    assert published == [("aifs-single-18z", 6)]

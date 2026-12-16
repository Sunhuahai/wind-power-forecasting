from contextlib import nullcontext
from datetime import UTC, date, datetime, timedelta
from email.utils import format_datetime
import json

import numpy as np
import pytest
from typer.testing import CliRunner

from windpower.cli import app
from windpower.fleet import ifs_oper_archive as oper
from windpower.fleet import nwp_extended as ext
from windpower.fleet import nwp_sync
from windpower.fleet.ensemble_archive import STATISTICS
from windpower.fleet.data import day_times

TARGET = date(2026, 12, 17)
TODAY = date(2026, 12, 16)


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
    monkeypatch.setattr(ext, "sleep", lambda *_: None)
    return tmp_path


def _oper_row(target, lead, model):
    issued, _, cutoff = day_times(target, oper.model_cycle(model))
    return {
        "key": oper.object_key(target, lead, model),
        "grid": oper.GRID,
        "issued": issued.isoformat(),
        "modified": cutoff.isoformat(),
        "ranges": {"100u": [0, 19], "100v": [20, 39]},
        "etag": "etag",
        "sha256": {"100u": "a" * 64, "100v": "b" * 64},
        "wind": np.tile([1.0, 2.0], (3, 3, 1)).tolist(),
    }


def _write_oper_tile(target, lead, model):
    path = oper.tile_path(target, lead, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = _oper_row(target, lead, model)
    path.write_text(json.dumps(row))
    return row


def _ext_key(model, target, lead):
    if model == "gfs-18z":
        return ext.gfs_object_key(target, lead, model)
    if model == "gefs-18z":
        return ext.gefs_object_key(target, lead, "wind100_control", model)
    if model == "aifs-ens-12z":
        return ext.aifs_ens_object_key(target, lead, model)
    raise ValueError(model)


def _ext_row(target, lead, model, *, modified=None, etag="etag"):
    issued, _, cutoff = day_times(target, ext.model_cycle(model))
    stamp = (modified or cutoff).isoformat()
    key = _ext_key(model, target, lead)
    obj = {
        "key": key,
        "modified": stamp,
        "etag": etag,
        "ranges": {"u": [0, 19], "v": [20, 39]},
        "sha256": {"u": "a" * 64, "v": "b" * 64},
    }
    return {
        "source": {"gfs-18z": "gfs_18z", "gefs-18z": "gefs_18z",
                   "aifs-ens-12z": "aifs_ens_12z"}[model],
        "model": model,
        "target_day": target.isoformat(),
        "lead": lead,
        "key": key,
        "grid": list(ext.GRID),
        "issued": issued.isoformat(),
        "modified": stamp,
        "etag": etag,
        "ranges": {"u": [0, 19], "v": [20, 39]},
        "sha256": {"u": "a" * 64, "v": "b" * 64},
        "objects": {"wind100": obj},
        "wind": np.tile([1.0, 2.0], (3, 3, 1)).tolist(),
        "extra": {},
    }


def _write_ext_tile(target, lead, model, **kwargs):
    path = ext.tile_path(target, lead, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = _ifs_ens_row(target, lead) if model == "ifs-ens-00z" else _ext_row(target, lead, model, **kwargs)
    ext.checked_wind(row, target, lead, model)
    path.write_text(json.dumps(row))
    return row


def _ifs_ens_row(target, lead, *, modified=None):
    issued, _, _ = day_times(target, 0)
    stamp = (modified or issued + ext.IFS_ENS_PUBLICATION_LAG).isoformat()
    return {
        "source": "ifs_ens_00z",
        "model": "ifs-ens-00z",
        "target_day": target.isoformat(),
        "lead": lead,
        "key": ext.ifs_ens_point_key(target, lead),
        "grid": list(ext.GRID),
        "issued": issued.isoformat(),
        "modified": stamp,
        "etag": "snapshot-etag",
        "ranges": {},
        "sha256": {"response": "a" * 64},
        "snapshot": "snapshot",
        "member_count": 51,
        "stats": {name: 1.0 for name in STATISTICS},
        "publication_basis": "issued_plus_9h_conservative",
    }


def _noaa_index(target, lead, model="gfs-18z"):
    issued, _ = ext._issued_cutoff(target, model)
    stamp = f"d={issued:%Y%m%d%H}"
    rows = [
        ("TMP", "2 m above ground", 0),
        ("UGRD", "80 m above ground", 10),
        ("VGRD", "80 m above ground", 20),
        ("UGRD", "100 m above ground", 30),
        ("VGRD", "100 m above ground", 40),
        ("END", "surface", 50),
    ]
    return "\n".join(
        f"{i + 1}:{offset}:{stamp}:{var}:{level}:{lead} hour fcst:"
        for i, (var, level, offset) in enumerate(rows)
    )


class _HTTPResponse:
    def __init__(self, *, status=200, content=b"", headers=None, payload=None):
        self.status_code = status
        self.content = content
        self.headers = headers or {}
        self._payload = payload
        self.raise_for_status = self._raise

    def _raise(self):
        if self.status_code >= 300:
            exc = RuntimeError(f"HTTP {self.status_code}")
            exc.response = self
            raise exc

    def json(self):
        return self._payload


class _StreamResponse:
    def __init__(self, *, status=206, headers=None, length=0, etag_override=None):
        self.status_code = status
        self.headers = headers or {}
        if etag_override is not None:
            self.headers["ETag"] = etag_override
        self._length = length
        self.raise_for_status = self._raise

    def _raise(self):
        if self.status_code >= 300:
            exc = RuntimeError(f"HTTP {self.status_code}")
            exc.response = self
            raise exc

    def read(self):
        return b"x" * self._length


class _FakeClient:
    def __init__(self, *, index_text="", modified=None, etag="etag", etag_sequence=None):
        self.index_text = index_text
        self.modified = modified
        self.etag = etag
        self.etag_sequence = list(etag_sequence or [])
        self.post_calls = []

    def get(self, url):
        return _HTTPResponse(status=200, content=self.index_text.encode())

    def stream(self, method, url, headers):
        assert method == "GET"
        start, end = (int(part) for part in headers["Range"].split("=")[1].split("-"))
        etag = self.etag_sequence.pop(0) if self.etag_sequence else self.etag
        response_headers = {
            "Last-Modified": format_datetime(self.modified),
            "ETag": etag,
            "Content-Range": f"bytes {start}-{end}/999",
        }
        return nullcontext(_StreamResponse(headers=response_headers, length=end - start + 1))

    def post(self, url, json=None):
        self.post_calls.append((url, json))
        raise AssertionError("Unexpected POST")


# ---------------------------------------------------------------------------
# Registry, groups, aliases and dry-run


def test_registry_groups_and_default_select_all_stable_sources():
    assert nwp_sync.P0_SOURCES == ("ifs_oper_12z", "aifs_single_12z", "aifs_single_18z")
    assert nwp_sync.P1_SOURCES == ("gfs_18z", "gefs_18z", "ifs_ens_00z")
    assert nwp_sync.P2_SOURCES == ("aifs_ens_12z",)
    assert nwp_sync.parse_sources(None) == list(nwp_sync.ALL_SOURCES)
    assert nwp_sync.parse_group("p0") == list(nwp_sync.P0_SOURCES)
    assert nwp_sync.parse_group("p1") == list(nwp_sync.P1_SOURCES)
    assert nwp_sync.parse_group("p2") == list(nwp_sync.P2_SOURCES)
    assert nwp_sync.parse_group("all") == list(nwp_sync.ALL_SOURCES)
    assert "aigfs_12z" not in nwp_sync.ALL_SOURCES
    assert nwp_sync.parse_sources("gfs18,gefs18,ifsens,aifsens,aigfs") == [
        "gfs_18z", "gefs_18z", "ifs_ens_00z", "aifs_ens_12z", "aigfs_12z"]
    with pytest.raises(ValueError):
        nwp_sync.parse_group("unknown")
    with pytest.raises(ValueError):
        nwp_sync.parse_sources("no-such-source")


def test_new_source_leads_and_dedicated_caches():
    assert ext.GFS_18Z_LEADS == tuple(range(22, 46))
    assert ext.GEFS_18Z_LEADS == (21, 24, 27, 30, 33, 36, 39, 42, 45, 48)
    assert ext.AIFS_ENS_12Z_LEADS == (24, 30, 36, 42, 48, 54)
    assert ext.IFS_ENS_00Z_LEADS == tuple(range(33, 70, 3))
    for source in ("gfs_18z", "gefs_18z", "ifs_ens_00z", "aifs_ens_12z"):
        spec = nwp_sync.SOURCE_REGISTRY[source]
        assert spec.backend == "extended" and spec.required is False
        assert spec.cache.name.endswith("_sync")


def test_dry_run_groups_sources_and_skipped_aigfs(isolated):
    runner = CliRunner()
    p0 = runner.invoke(app, ["sync-nwp", "--dry-run", "--today", "2026-12-16",
                             "--group", "p0"])
    assert p0.exit_code == 0, p0.output
    report = json.loads(p0.output)
    assert report["sources"] == list(nwp_sync.P0_SOURCES)
    assert len(report["plan"]) == 9

    every = runner.invoke(app, ["sync-nwp", "--dry-run", "--today", "2026-12-16",
                                "--group", "all"])
    assert every.exit_code == 0, every.output
    report = json.loads(every.output)
    assert report["sources"] == list(nwp_sync.ALL_SOURCES)
    gfs = [row for row in report["plan"]
           if row["source"] == "gfs_18z" and row["target_day"] == "2026-12-17"][0]
    assert gfs["leads"] == list(ext.GFS_18Z_LEADS)
    assert gfs["cache"].endswith("gfs_18z_sync")
    assert gfs["cutoff_at"] == "2026-12-16T00:45:00+00:00"
    assert gfs["issued_at"] == "2026-12-15T18:00:00+00:00"

    skipped = runner.invoke(app, ["sync-nwp", "--dry-run", "--today", "2026-12-16",
                                  "--sources", "aigfs12"])
    assert skipped.exit_code == 0, skipped.output
    report = json.loads(skipped.output)
    assert report["sources"] == ["aigfs_12z"]
    assert report["plan"] == []
    assert report["skipped_sources"][0]["status"] == "experimental/skipped"
    assert "100 m" in report["skipped_sources"][0]["reason"]
    assert not (isolated / "aigfs_12z_sync").exists()
    assert not (isolated / "nwp_sync").exists()

    conflict = runner.invoke(app, ["sync-nwp", "--dry-run", "--today", "2026-12-16",
                                   "--group", "p0", "--sources", "gfs18"])
    assert conflict.exit_code != 0


# ---------------------------------------------------------------------------
# .idx / byte-range parsing, fetch and causal checks


def test_noaa_idx_parser_ranges_and_rejects_bad_fields():
    target = TARGET
    text = _noaa_index(target, 22)
    assert ext.noaa_wind_ranges(text, target, 22, 100, "gfs-18z") == {
        "100u": (30, 39), "100v": (40, 49)}
    assert ext.noaa_wind_ranges(text, target, 22, 80, "gfs-18z") == {
        "80u": (10, 19), "80v": (20, 29)}
    lines = text.splitlines()
    bad_cases = [
        "\n".join(line for line in lines if "VGRD" not in line),
        "\n".join(lines + [lines[3]]),
        text.replace("UGRD:100 m above ground:22 hour fcst", "UGRD:100 m above ground:24 hour fcst"),
        text.replace("d=" + datetime(2026, 12, 15, 18, tzinfo=UTC).strftime("%Y%m%d%H"),
                     "d=2026121400"),
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            ext.noaa_wind_ranges(bad, target, 22, 100, "gfs-18z")


def test_noaa_wind_ranges_rejects_last_entry_and_overlap():
    target = TARGET
    issued, _ = ext._issued_cutoff(target, "gfs-18z")
    stamp = f"d={issued:%Y%m%d%H}"
    last_only = "\n".join([
        f"1:0:{stamp}:UGRD:100 m above ground:22 hour fcst:",
        f"2:10:{stamp}:VGRD:100 m above ground:22 hour fcst:",
    ])
    with pytest.raises(ValueError):
        ext.noaa_wind_ranges(last_only, target, 22, 100, "gfs-18z")
    overlap = "\n".join([
        f"1:0:{stamp}:UGRD:100 m above ground:22 hour fcst:",
        f"2:10:{stamp}:VGRD:100 m above ground:22 hour fcst:",
        f"3:10:{stamp}:END:surface:22 hour fcst:",
    ])
    with pytest.raises(ValueError):
        ext.noaa_wind_ranges(overlap, target, 22, 100, "gfs-18z")


def test_ecmwf_index_parser_and_fetch_with_mock_stream(monkeypatch):
    issued, _ = ext._issued_cutoff(TARGET, "aifs-ens-12z")
    base = {"domain": "g", "date": issued.strftime("%Y%m%d"), "time": issued.strftime("%H00"),
            "expver": "0001", "class": "ai", "type": "cf", "stream": "enfo", "step": "24",
            "levtype": "sfc", "model": "aifs-ens"}
    rows = [
        base | {"param": "t", "levelist": "700", "levtype": "pl", "_offset": 0, "_length": 5},
        base | {"param": "100u", "_offset": 10, "_length": 10},
        base | {"param": "100v", "_offset": 20, "_length": 10},
    ]
    text = "\n".join(json.dumps(row) for row in rows)
    assert ext.ecmwf_ensemble_ranges(text, TARGET, 24, "aifs-ens-12z") == {
        "100u": (10, 19), "100v": (20, 29)}
    for bad in (
        "\n".join(json.dumps(row) for row in rows[:2]),
        "\n".join(json.dumps(row) for row in rows + [rows[1]]),
        text.replace('"type": "cf"', '"type": "pf"'),
        text.replace('"step": "24"', '"step": "30"'),
        text.replace('"time": "1200"', '"time": "0000"'),
    ):
        with pytest.raises(ValueError):
            ext.ecmwf_ensemble_ranges(bad, TARGET, 24, "aifs-ens-12z")

    late = issued + timedelta(hours=20)
    client = _FakeClient(index_text=text, modified=issued + timedelta(hours=1))
    monkeypatch.setattr(ext, "decode_ecmwf_ensemble_tile",
                        lambda message, target, lead, component, model: np.zeros((3, 3)))
    row = ext.fetch_aifs_ens_tile(client, TARGET, 24)
    assert row["model"] == "aifs-ens-12z" and row["issued"] == issued.isoformat()
    assert row["modified"] == (issued + timedelta(hours=1)).isoformat()
    assert np.asarray(row["wind"]).shape == (3, 3, 2)
    assert ext.checked_wind(row, TARGET, 24, "aifs-ens-12z").shape == (3, 3, 2)

    late_client = _FakeClient(index_text=text, modified=late)
    with pytest.raises(ext.LateObjectError) as exc:
        ext.fetch_aifs_ens_tile(late_client, TARGET, 24)
    assert exc.value.modified == late

    changed = _FakeClient(index_text=text, modified=issued + timedelta(hours=1),
                          etag_sequence=["v1", "v2"])
    with pytest.raises(ValueError, match="changed between ranges"):
        ext.fetch_aifs_ens_tile(changed, TARGET, 24)


def test_gfs_fetch_index_ranges_causality_and_download_idempotency(monkeypatch, tmp_path):
    monkeypatch.setattr(ext, "GFS_18Z_CACHE", tmp_path)
    monkeypatch.setattr(ext, "sleep", lambda *_: None)
    issued, _ = ext._issued_cutoff(TARGET, "gfs-18z")
    modified = issued + timedelta(hours=1)
    client = _FakeClient(index_text=_noaa_index(TARGET, 22), modified=modified)
    monkeypatch.setattr(ext, "decode_noaa_tile",
                        lambda message, target, lead, component, level, model:
                        np.full((3, 3), float(level)))
    row = ext.fetch_gfs_tile(client, TARGET, 22)
    assert row["model"] == "gfs-18z"
    assert row["modified"] == modified.isoformat()
    assert set(row["objects"]) == {"wind100", "wind80"}
    assert np.allclose(row["wind"], 100.0)
    assert np.allclose(row["extra"]["wind80"], 80.0)
    ext.checked_wind(row, TARGET, 22, "gfs-18z")

    assert set(row["objects"]["wind100"]["ranges"]) == {"100u", "100v"}
    assert set(row["objects"]["wind80"]["ranges"]) == {"80u", "80v"}
    ext.download(client, TARGET, 22, "gfs-18z")
    assert ext.tile_path(TARGET, 22, "gfs-18z").exists()
    assert json.loads(ext.tile_path(TARGET, 22, "gfs-18z").read_text())["modified"] == modified.isoformat()


def test_extended_checked_wind_rejects_late_and_out_of_lead_tiles(isolated):
    for model, leads in (("gfs-18z", ext.GFS_18Z_LEADS),
                         ("gefs-18z", ext.GEFS_18Z_LEADS),
                         ("aifs-ens-12z", ext.AIFS_ENS_12Z_LEADS)):
        lead = leads[0]
        issued, _, cutoff = day_times(TARGET, ext.model_cycle(model))
        row = _ext_row(TARGET, lead, model, modified=cutoff)
        assert ext.checked_wind(row, TARGET, lead, model).shape == (3, 3, 2)
        for bad in ({"modified": (cutoff + timedelta(seconds=1)).isoformat()},
                    {"modified": (issued - timedelta(seconds=1)).isoformat()},
                    {"wind": [1.0, 2.0]},
                    {"key": "wrong"},
                    {"source": "wrong"}):
            with pytest.raises(ValueError):
                ext.checked_wind(row | bad, TARGET, lead, model)
        bad_lead = 999
        with pytest.raises(ValueError):
            ext.checked_wind(row, TARGET, bad_lead, model)

    row = _ifs_ens_row(TARGET, 33)
    assert ext.checked_wind(row, TARGET, 33, "ifs-ens-00z")["u_mean"] == 1.0
    for bad in ({"modified": (datetime.fromisoformat(row["modified"]) + timedelta(seconds=1)).isoformat()},
                {"member_count": 0}, {"publication_basis": "now"},
                {"stats": {"u_mean": 1.0}}):
        with pytest.raises(ValueError):
            ext.checked_wind(row | bad, TARGET, 33, "ifs-ens-00z")


def test_ifs_ens_api_response_parser_and_fetch():
    issued, _ = ext._issued_cutoff(TARGET, "ifs-ens-00z")
    lead = 33
    valid = issued + timedelta(hours=lead)
    members = [
        {"member": i, "data": {"wind_u_100m": [float(i)], "wind_v_100m": [float(i + 1)]}}
        for i in range(51)
    ]
    payload = {"results": [{
        "dataProduct": {"id": ext.IFS_ENS_PRODUCT, "version": "0.1.0"},
        "point": {"selected": {"latitude": 24.75, "longitude": 109.75}},
        "forecasts": [{
            "initTime": issued.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "validTimes": [valid.strftime("%Y-%m-%dT%H:%M:%SZ")],
            "leadTimeHours": [float(lead)],
            "ensembleMembers": members,
        }],
        "variables": {"wind_u_100m": {"unit": "m s-1"}, "wind_v_100m": {"unit": "m s-1"}},
        "snapshotId": "SNAP123",
    }]}
    response = _HTTPResponse(status=200, content=json.dumps(payload).encode(),
                             headers={"ETag": '"etag"'}, payload=payload)
    row = ext.parse_ifs_ens_response(response, TARGET, lead)
    assert row["member_count"] == 51
    assert row["stats"]["u_mean"] == pytest.approx(25.0)
    assert row["stats"]["v_mean"] == pytest.approx(26.0)
    assert row["modified"] == (issued + ext.IFS_ENS_PUBLICATION_LAG).isoformat()
    assert row["snapshot"] == "SNAP123"
    assert ext.checked_wind(row, TARGET, lead, "ifs-ens-00z")["speed_mean"] == pytest.approx(
        np.mean(np.hypot(np.arange(51.0), np.arange(51.0) + 1)))

    class FakePostClient:
        def __init__(self):
            self.calls = []

        def post(self, url, json=None):
            self.calls.append((url, json))
            return response

    client = FakePostClient()
    fetched = ext.fetch_ifs_ens_tile(client, TARGET, lead)
    assert fetched["key"] == row["key"]
    query = client.calls[0][1]["queries"][0]
    assert query["initTime"] == "2026-12-15T00:00:00Z"
    assert query["validTimeStart"] == "2026-12-16T09:00:00Z"
    assert query["validTimeEnd"] == "2026-12-16T12:00:00Z"

    bad_payload = json.loads(json.dumps(payload))
    bad_payload["results"][0]["forecasts"][0]["initTime"] = "2026-12-14T00:00:00Z"
    bad = _HTTPResponse(status=200, content=b"{}", headers={"ETag": '"etag"'},
                         payload=bad_payload)
    with pytest.raises(ValueError):
        ext.parse_ifs_ens_response(bad, TARGET, lead)


# ---------------------------------------------------------------------------
# Sync engine, skipped source, health independence and idempotency


def test_extended_sync_is_idempotent_and_keeps_p0_primary_complete(isolated):
    downloaded = []

    def fake_download(client, target, lead, model):
        downloaded.append((model, lead))
        if model == "aifs-single-18z":
            return _write_oper_tile(target, lead, model)
        return _write_ext_tile(target, lead, model)

    first = nwp_sync.sync_window(
        [TARGET], ["aifs_single_18z", "gfs_18z"], mode="incremental", today=TODAY,
        primary_target=TARGET, client_factory=lambda: nullcontext(object()),
        downloader=fake_download,
        now_fn=lambda: datetime(2026, 12, 16, 0, 20, tzinfo=UTC),
    )
    assert len(downloaded) == len(oper.AIFS_18Z_LEADS) + len(ext.GFS_18Z_LEADS)
    assert first["counts"]["downloaded"] == len(downloaded)
    assert first["counts"]["ok"] == len(downloaded)
    assert first["primary_complete"] is True

    def fail_download(*args, **kwargs):
        raise AssertionError("compliant cache must be skipped without network")

    second = nwp_sync.sync_window(
        [TARGET], ["aifs_single_18z", "gfs_18z"], mode="incremental", today=TODAY,
        primary_target=TARGET,
        client_factory=lambda: (_ for _ in ()).throw(AssertionError("client must not be created")),
        downloader=fail_download,
        now_fn=lambda: datetime(2026, 12, 16, 0, 25, tzinfo=UTC),
    )
    assert second["counts"]["downloaded"] == 0
    assert second["counts"]["cached"] == len(downloaded)
    assert second["counts"]["ok"] == len(downloaded)
    assert second["primary_complete"] is True


def test_aigfs_is_reported_skipped_without_network(isolated):
    summary = nwp_sync.sync_window(
        [TARGET], ["aigfs_12z"], mode="incremental", today=TODAY,
        primary_target=TARGET,
        client_factory=lambda: (_ for _ in ()).throw(AssertionError("client must not be created")),
        downloader=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no download")),
    )
    assert summary["counts"]["ok"] == 0 and summary["slots"] == []
    assert summary["skipped_sources"][0]["source"] == "aigfs_12z"
    assert summary["skipped_sources"][0]["status"] == "experimental/skipped"
    assert not (isolated / "aigfs_12z_sync").exists()


def test_p1_download_error_does_not_change_p0_slots_or_primary_complete(isolated):
    def fake_download(client, target, lead, model):
        if model == "aifs-single-18z":
            return _write_oper_tile(target, lead, model)
        if model == "gfs-18z":
            raise RuntimeError("upstream outage")
        if model == "gefs-18z":
            raise oper.LateObjectError("late", day_times(target, 18)[2] + timedelta(seconds=1))
        return _write_ext_tile(target, lead, model)

    summary = nwp_sync.sync_window(
        [TARGET], ["aifs_single_18z", "gfs_18z", "gefs_18z", "ifs_ens_00z", "aifs_ens_12z"],
        mode="incremental", today=TODAY, primary_target=TARGET,
        client_factory=lambda: nullcontext(object()), downloader=fake_download,
        now_fn=lambda: datetime(2026, 12, 16, 0, 20, tzinfo=UTC),
    )
    by_source = {}
    for slot in summary["slots"]:
        by_source.setdefault(slot["source"], []).append(slot["status"])
    assert set(by_source["aifs_single_18z"]) == {"ok"}
    assert set(by_source["gfs_18z"]) == {"error"}
    assert set(by_source["gefs_18z"]) == {"late"}
    assert set(by_source["ifs_ens_00z"]) == {"ok"}
    assert set(by_source["aifs_ens_12z"]) == {"ok"}
    assert summary["primary_complete"] is True
    assert summary["counts"]["error"] == len(ext.GFS_18Z_LEADS)
    assert summary["counts"]["late"] == len(ext.GEFS_18Z_LEADS)


def test_cli_exit_code_ignores_extended_failure_only_when_p0_selected(monkeypatch):
    base = {
        "mode": "incremental", "today_cst": "2026-12-16", "primary_target": "2026-12-17",
        "primary_complete": True, "sources": list(nwp_sync.ALL_SOURCES),
        "skipped_sources": [], "targets": ["2026-12-17"], "workers": 3,
        "counts": {"ok": 3, "late": 0, "missing": 0, "error": 1, "downloaded": 4, "cached": 0},
        "slots": [
            {"source": "ifs_oper_12z", "status": "ok", "action": "downloaded",
             "target_day": "2026-12-17", "lead": 27, "error": None},
            {"source": "gfs_18z", "status": "error", "action": "none",
             "target_day": "2026-12-17", "lead": 22, "error": "downstream"},
        ],
    }
    monkeypatch.setattr(nwp_sync, "sync_window", lambda *args, **kwargs: base)
    runner = CliRunner()
    default = runner.invoke(app, ["sync-nwp", "--today", "2026-12-16"])
    assert default.exit_code == 0, default.output

    explicit_p1 = runner.invoke(app, ["sync-nwp", "--today", "2026-12-16", "--sources", "gfs18"])
    assert explicit_p1.exit_code == 1

    p0_failure = dict(base, slots=[base["slots"][0] | {"status": "error"}])
    monkeypatch.setattr(nwp_sync, "sync_window", lambda *args, **kwargs: p0_failure)
    assert runner.invoke(app, ["sync-nwp", "--today", "2026-12-16", "--group", "p0"]).exit_code == 1


def test_p1_p2_failure_or_late_does_not_block_p0_health_or_exit_code(isolated):
    for model in ("ifs", "aifs-single", "aifs-single-18z"):
        for lead in oper.archive_settings(model)[1]:
            _write_oper_tile(TARGET, lead, model)
    # A late extended tile must be reported in extended_summary only.
    _, _, late_cutoff = day_times(TARGET, 18)
    _write_ext_tile(TARGET, ext.GFS_18Z_LEADS[0], "gfs-18z")
    path = ext.tile_path(TARGET, ext.GFS_18Z_LEADS[0], "gfs-18z")
    row = json.loads(path.read_text())
    row["modified"] = (late_cutoff + timedelta(seconds=1)).isoformat()
    path.write_text(json.dumps(row))

    runner = CliRunner()
    ok = runner.invoke(app, ["sync-nwp", "--health", "--today", "2026-12-16"])
    assert ok.exit_code == 0, ok.output
    report = json.loads(ok.output)
    assert report["healthy"] is True and report["p0_healthy"] is True
    assert report["complete_slots"] == report["expected_slots"] == 21
    gfs = [source for source in report["extended_summary"]["sources"]
           if source["source"] == "gfs_18z"][0]
    assert gfs["late_leads"] == [ext.GFS_18Z_LEADS[0]] and gfs["complete"] is False
    skipped = [source for source in report["extended_summary"]["skipped_sources"]
               if source["source"] == "aigfs_12z"][0]
    assert skipped["status"] == "experimental/skipped"

    oper.tile_path(TARGET, 18, "aifs-single-18z").unlink()
    bad = runner.invoke(app, ["sync-nwp", "--health", "--today", "2026-12-16"])
    assert bad.exit_code == 1
    bad_report = json.loads(bad.output)
    assert bad_report["p0_healthy"] is False

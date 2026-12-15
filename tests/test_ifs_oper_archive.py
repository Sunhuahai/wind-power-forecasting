from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
import pytest

from windpower.fleet import ifs_oper_archive as oper
from windpower.fleet.data import day_times
from windpower.fleet.experiment_config import parse_experiment_config

TARGET = date(2025, 10, 20)
STOP = TARGET + timedelta(days=1)


def _row(lead):
    issued, _, cutoff = day_times(TARGET, 12)
    return {"key": oper.object_key(TARGET, lead), "grid": oper.GRID,
            "issued": issued.isoformat(), "modified": cutoff.isoformat(),
            "ranges": {"100u": [0, 19], "100v": [20, 39]},
            "etag": "etag", "sha256": {"100u": "a"*64, "100v": "b"*64},
            "wind": np.tile([float(lead), 0.], (3, 3, 1)).tolist()}


def _cache(lead):
    path = oper.tile_path(TARGET, lead)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_row(lead)))


def test_index_requires_exact_oper_cycle_and_unique_ranges():
    fields = [dict({"class": "od"}, param=c, date="20251018", time="1200", stream="oper", type="fc",
                   step="27", levtype="sfc", _offset=i*20, _length=20) for i, c in enumerate(("100u", "100v"))]
    def parse(rows):
        return oper.wind_ranges("\n".join(map(json.dumps, rows)), TARGET, 27)
    assert parse(fields) == {"100u": (0, 19), "100v": (20, 39)}
    for bad in (fields[:1], fields * 2, [fields[0] | {"time": "0000"}, fields[1]],
                [fields[0] | {"step": "30"}, fields[1]]):
        with pytest.raises(ValueError):
            parse(bad)


def test_ifs_oper_rejects_wrong_grid_issue_and_late_objects():
    issued, _, cutoff = day_times(TARGET, 12)
    row = _row(30)
    assert oper.checked_wind(row, TARGET, 30).shape == (3, 3, 2)
    for bad in ({"grid": (0., 0.)}, {"modified": (cutoff + timedelta(seconds=1)).isoformat()},
                {"modified": (issued - timedelta(seconds=1)).isoformat()}, {"key": oper.object_key(TARGET, 27)},
                {"wind": [1., 2.]}):
        with pytest.raises(ValueError):
            oper.checked_wind(row | bad, TARGET, 30)


@pytest.fixture
def snapshots(monkeypatch):
    saved = {}

    def publish(model, digest, rows):
        saved[model, digest] = rows
        return len(rows)

    monkeypatch.setattr(oper, "publish_snapshot", publish)
    monkeypatch.setattr(oper, "read_snapshot", lambda model, digest: saved[model, digest])
    return saved


def test_ifs_oper_interpolation_respects_missing_leads_and_snapshot(monkeypatch, tmp_path, snapshots):
    monkeypatch.setattr(oper, "CACHE", tmp_path)
    for lead in (27, 30, 36, 51):
        _cache(lead)
    frozen = oper.freeze_archive(TARGET, STOP)
    digest = frozen["snapshot"]
    assert frozen["tiles"] == 4
    _cache(33)
    data = oper.load_oper_context(digest, oper.GRID, TARGET, STOP)
    assert data.shape == (1, 36, 3)
    np.testing.assert_equal(data[0, 6:9, 2], [28., 29., 30.])
    assert np.isnan(data[0, 9:14]).all()
    assert data[0, 14, 2] == 36. and data[0, 29, 2] == 51.
    assert np.isnan(data[0, :6]).all() and np.isnan(data[0, 30:]).all()
    frozen = oper.freeze_archive(TARGET, STOP)
    latest = frozen["snapshot"]
    assert latest != digest and frozen["tiles"] == 5
    updated = oper.load_oper_context(latest, oper.GRID, TARGET, STOP)
    np.testing.assert_equal(updated[0, 9:14, 0], np.arange(31., 36.))
    np.testing.assert_equal(oper.load_oper_context(digest, oper.GRID, TARGET, STOP), data)
    with pytest.raises(ValueError, match="period"):
        oper.freeze_archive(TARGET, oper.VALIDATION_STOP + timedelta(days=1))


def test_ifs_oper_config_is_d1_only():
    path = Path("configs/experiments")
    for name in ("v6_d1_01_ifs_ens_spatial_3x3", "v6_med_02_d4_gefs_ens"):
        cfg = json.loads((path / f"{name}.json").read_text())
        cfg["data"]["ifs_oper_12z_snapshot"] = "a" * 64
        if cfg["task"] == "day_ahead":
            parse_experiment_config(json.dumps(cfg).encode())
            del cfg["data"]["ifs_ens"]
        with pytest.raises(ValueError, match="Operational"):
            parse_experiment_config(json.dumps(cfg).encode())


def test_fetch_rejects_changed_object_between_u_and_v(monkeypatch):
    from contextlib import nullcontext
    from email.utils import format_datetime
    from types import SimpleNamespace

    _, _, cutoff = day_times(TARGET, 12)
    versions = iter(["v1", "v2"])

    def stream(method, url, headers):
        assert method == "GET" and url.endswith("-27h-oper-fc.grib2")
        version = next(versions)
        start = 0 if version == "v1" else 1
        assert headers == {"Range": f"bytes={start}-{start}"}
        response_headers = {"Last-Modified": format_datetime(cutoff), "ETag": version,
                            "Content-Range": f"bytes {start}-{start}/2"}
        return nullcontext(SimpleNamespace(status_code=206, headers=response_headers,
                                           raise_for_status=lambda: None, read=lambda: b"x"))

    monkeypatch.setattr(oper, "wind_ranges", lambda *args: {"100u": (0, 0), "100v": (1, 1)})
    monkeypatch.setattr(oper, "decode_tile", lambda *args: np.zeros((3, 3)))
    index = SimpleNamespace(raise_for_status=lambda: SimpleNamespace(content=b""))
    client = SimpleNamespace(get=lambda url: index, stream=stream)
    with pytest.raises(ValueError, match="changed between ranges"):
        oper.fetch_tile(client, TARGET, 27)


def test_oper_context_disables_only_unavailable_target_hours(monkeypatch, tmp_path, snapshots):
    from datetime import datetime
    from windpower.fleet import experiment

    monkeypatch.setattr(oper, "CACHE", tmp_path)
    for lead in oper.LEADS:
        _cache(lead)
    digest = oper.freeze_archive(TARGET, STOP)["snapshot"]
    source = Path("configs/experiments/v6_d1_01_ifs_ens_spatial_3x3.json")
    data = json.loads(source.read_text())["data"] | {"ifs_oper_12z_snapshot": digest}
    existing = np.ones((2, 36, 12))
    monkeypatch.setattr(experiment, "_load_power", lambda *args: (None, oper.GRID, None))
    monkeypatch.setattr(experiment, "load_gfs", lambda *args, **kw: (None, "gfs"))
    monkeypatch.setattr(experiment, "_transformer_context", lambda *args: (None, "gfs"))
    monkeypatch.setattr(experiment, "_ensemble_context", lambda *args, **kw: (existing, "base", {}))
    output = experiment._load_day_ahead(data, datetime(2025, 10, 19), datetime(2025, 10, 21))
    np.testing.assert_equal(output[6][..., :12], existing)
    assert output[2] != "base" and np.isnan(output[6][0, :, 12:]).all()
    assert output[7]["ifs_oper_12z_coverage"] == {
        "expected_days": 2, "complete_days": 1, "expected_target_hours": 48, "covered_target_hours": 24,
    }
    assert output[7]["ifs_oper_12z_coverage_by_split"] == {"validation": {
        "expected_days": 1, "complete_days": 1, "expected_target_hours": 24, "covered_target_hours": 24,
    }}


def test_aifs_uses_six_hour_vectors_and_separate_provenance(tmp_path, monkeypatch, snapshots):
    monkeypatch.setattr(oper, "AIFS_CACHE", tmp_path)
    for lead in oper.AIFS_LEADS:
        row = _row(lead)
        with pytest.raises(ValueError, match="provenance"):
            oper.checked_wind(row, TARGET, lead, "aifs-single")
        row["key"] = oper.object_key(TARGET, lead, "aifs-single")
        path = oper.tile_path(TARGET, lead, "aifs-single")
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(row))
    frozen = oper.freeze_archive(TARGET, STOP, "aifs-single")
    digest = frozen["snapshot"]
    assert frozen["tiles"] == 6
    data = oper.load_oper_context(digest, oper.GRID, TARGET, STOP, "aifs-single")
    np.testing.assert_allclose(data[0, 6:30, 2], np.arange(28., 52.))


def test_resume_rechecks_completed_tiles_and_ignores_partial_files(tmp_path, monkeypatch):
    monkeypatch.setattr(oper, "CACHE", tmp_path)
    for lead in oper.LEADS:
        _cache(lead)
    path = oper.tile_path(TARGET, 27)
    path.rename(path.with_suffix(".part"))
    oper.tile_path(TARGET, 30).write_bytes(b"{")
    bad = _row(33) | {"sha256": {"100u": "", "100v": "v"}}
    oper.tile_path(TARGET, 33).write_text(json.dumps(bad))
    jobs, report = oper.audit_cache(TARGET, STOP, "ifs")
    assert jobs == [(TARGET, 27), (TARGET, 30), (TARGET, 33)]
    assert report["complete_days"] == 0 and report["valid_tiles"] == 6
    assert report["missing_tiles"] == 1 and report["invalid_tiles"] == 2
    with pytest.raises(ValueError, match="030.json"):
        oper.freeze_archive(TARGET, STOP)
    for target, lead in jobs:
        _cache(lead)
    jobs, report = oper.audit_cache(TARGET, STOP, "ifs")
    assert not jobs and report["complete_days"] == 1


@pytest.mark.parametrize("ranges", [None, {}, {"100u": [1, 2], "100v": [2, 3]},
                                    {"100u": [-1, 2], "100v": [3, 4]},
                                    {"100u": [0, 8_000_000], "100v": [9_000_000, 9_000_001]}])
def test_bad_provenance_ranges_are_not_accepted(ranges):
    with pytest.raises(ValueError, match="provenance"):
        oper.checked_wind(_row(27) | {"ranges": ranges}, TARGET, 27)


def test_12z_reads_only_registered_snapshots(monkeypatch, tmp_path):
    monkeypatch.setattr(oper, "CACHE", tmp_path)
    _cache(30)

    def missing(model, snapshot):
        assert model == "ifs" and snapshot == "a" * 64
        raise ValueError("No registered snapshot")

    monkeypatch.setattr(oper, "read_snapshot", missing)
    with pytest.raises(ValueError, match="No registered"):
        oper.load_oper_context("a" * 64, oper.GRID, TARGET, STOP)
    with pytest.raises(ValueError, match="period"):
        oper.audit_cache(TARGET, oper.VALIDATION_STOP + timedelta(days=1), "ifs")


def test_bounded_oper_delta_is_bounded_missing_safe_and_fallback_scaled():
    from windpower.fleet.experiment import _bounded_oper_delta

    ensemble = np.zeros((2, 36, 12))
    ensemble[..., :3] = [2., 1., 3.]
    ensemble[..., 3] = 0.4
    ensemble[..., 4] = 2.0
    ensemble[..., 5] = 3.0
    oper = np.full((2, 36, 3), 20.)
    oper[0, 6] = np.nan
    oper[1, 7, 0] = np.nan
    bounded = _bounded_oper_delta(oper, ensemble)
    assert bounded.shape == oper.shape
    delta = bounded - ensemble[..., :3]
    assert np.isfinite(bounded).all()
    assert np.max(np.abs(delta)) <= 0.4 + 1e-12
    assert np.max(np.abs(delta)) < 0.4 + 1e-12  # tanh is strictly below the bound
    np.testing.assert_allclose(bounded[0, 6], ensemble[0, 6, :3])
    np.testing.assert_allclose(bounded[1, 7, 0], ensemble[1, 7, 0])

    fallback = ensemble.copy()
    fallback[..., 3] = np.where(np.arange(36)[None, :] % 2 == 0, 0., np.nan)
    fallback[..., 4] = 1.0
    fallback[..., 5] = 1.0 + 2.5631 * 0.75
    wide = np.full((2, 36, 3), 50.)
    result = _bounded_oper_delta(wide, fallback)
    np.testing.assert_allclose(result - fallback[..., :3], 0.75, atol=1e-12)
    missing_scale = fallback.copy()
    missing_scale[..., 4:] = np.nan
    result = _bounded_oper_delta(wide, missing_scale)
    np.testing.assert_allclose(result, missing_scale[..., :3] + 1e-3, atol=1e-12)
    no_ens = fallback.copy()
    no_ens[..., :3] = np.nan
    assert np.isnan(_bounded_oper_delta(wide, no_ens)).all()


def test_bounded_oper_delta_loads_same_channels_and_default_off_is_unchanged(monkeypatch):
    from datetime import datetime
    from windpower.fleet import experiment

    source = Path("configs/experiments/v6_d1_01_ifs_ens_spatial_3x3.json")
    data = json.loads(source.read_text())["data"] | {"ifs_oper_12z_snapshot": "a" * 64}
    start, end = datetime(2025, 10, 20), datetime(2025, 10, 22)
    ensemble = np.zeros((2, 36, 12))
    ensemble[..., :3] = [2., 1., 3.]
    ensemble[..., 3] = 0.4
    ensemble[..., 4] = 2.0
    ensemble[..., 5] = 3.0
    oper = np.full((2, 36, 3), 20.)
    oper[:, :6] = np.nan
    oper[:, 30:] = np.nan
    oper[0, :, :] = np.nan
    monkeypatch.setattr(experiment, "_load_power", lambda *a: (None, (24.75, 109.75), None))
    monkeypatch.setattr(experiment, "load_gfs", lambda *a, **kw: (None, "gfs"))
    monkeypatch.setattr(experiment, "_transformer_context", lambda *a: (None, "gfs"))
    monkeypatch.setattr(experiment, "_ensemble_context", lambda *a, **kw: (ensemble, "base", {}))
    monkeypatch.setattr(experiment, "load_oper_context", lambda *a, **kw: oper.copy())
    baseline = experiment._load_day_ahead(data, start, end)
    np.testing.assert_equal(baseline[6][..., 12:], oper)
    assert "ifs_oper_12z_bounded_delta" not in baseline[7]
    raw_coverage = baseline[7]["ifs_oper_12z_coverage"]

    data["ifs_oper_12z_bounded_delta"] = True
    enabled = experiment._load_day_ahead(data, start, end)
    assert enabled[6].shape == baseline[6].shape
    np.testing.assert_equal(enabled[6][..., :12], ensemble)
    np.testing.assert_equal(enabled[6][..., 12:], experiment._bounded_oper_delta(oper, ensemble))
    np.testing.assert_allclose(enabled[6][0, :, 12:15], ensemble[0, :, :3])
    assert enabled[7]["ifs_oper_12z_bounded_delta"] is True
    assert enabled[7]["ifs_oper_12z_coverage"] == raw_coverage


def test_bounded_oper_delta_config_requires_pinned_snapshot():
    cfg = json.loads(Path("configs/experiments/v23_d1_02_ifs12z_v17_blend.json").read_text())
    cfg["data"]["ifs_oper_12z_bounded_delta"] = True
    assert parse_experiment_config(json.dumps(cfg).encode()).document["data"]["ifs_oper_12z_bounded_delta"]
    del cfg["data"]["ifs_oper_12z_snapshot"]
    with pytest.raises(ValueError, match="Bounded operational 12Z"):
        parse_experiment_config(json.dumps(cfg).encode())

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


def test_causal_aifs_debias_uses_only_strictly_past_hours_and_scales_vectors():
    from windpower.data.scada_grid import STEPS_PER_DAY
    from windpower.fleet.experiment import _causal_debias_aifs

    days = 20
    start, stop = date(2025, 1, 1), date(2025, 1, 21)
    windows = {
        "train_start": "2025-01-01", "train_end_exclusive": "2025-01-18",
        "validation_start": "2025-01-18", "validation_end_exclusive": "2025-01-21",
    }
    bias_true = 0.64
    observed_hourly = np.full((days, 24), 8.0)
    observed = np.repeat(observed_hourly.reshape(-1), 6)[:, None] * np.ones((1, 2))
    speed = observed_hourly - bias_true
    theta = np.radians(35.)
    oper = np.full((days, 36, 3), np.nan)
    oper[:, 6:30, 0] = speed * np.cos(theta)
    oper[:, 6:30, 1] = speed * np.sin(theta)
    oper[:, 6:30, 2] = speed
    oper[19, 6, :] = 0.  # Zero speed must stay finite without division by zero.
    oper[19, 7, :] = np.nan
    corrected, audit = _causal_debias_aifs(oper, observed, start, stop, windows)
    assert audit["lookback_days"] == 28 and audit["minimum_valid_days"] == 14
    assert audit["daily_bias_ms"][13] is None
    assert audit["valid_days"][13] == 13
    assert audit["daily_bias_ms"][14] == pytest.approx(bias_true)
    assert audit["valid_days"][14] == 14
    np.testing.assert_array_equal(corrected[13], oper[13])
    expected_speed = speed[14] + bias_true
    assert np.allclose(corrected[14, 6:30, 2], expected_speed)
    np.testing.assert_allclose(corrected[14, 6:30, 0] / expected_speed, np.cos(theta))
    np.testing.assert_allclose(corrected[14, 6:30, 1] / expected_speed, np.sin(theta))
    np.testing.assert_allclose(np.hypot(corrected[14, 6:30, 0], corrected[14, 6:30, 1]), expected_speed)
    np.testing.assert_array_equal(corrected[19, 6], [0., 0., 0.])
    assert np.isnan(corrected[19, 7]).all()
    assert audit["by_split"]["validation"]["applied_days"] == 3
    assert audit["by_split"]["validation"]["mean_bias_ms"] == pytest.approx(bias_true)

    # Changing observations at or after the D-1 08:45 cutoff must not affect past target days.
    changed = observed.copy()
    cutoff = (16 - 1) * 24 + 8
    changed[cutoff * 6:] += 25.
    corrected_changed, audit_changed = _causal_debias_aifs(oper, changed, start, stop, windows)
    np.testing.assert_array_equal(corrected_changed[:17], corrected[:17])
    assert audit_changed["daily_bias_ms"][16] == pytest.approx(audit["daily_bias_ms"][16])
    assert audit_changed["daily_bias_ms"][17] != audit["daily_bias_ms"][17]

    # Strong negative bias clamps speed at zero while keeping direction scaling finite.
    residual_obs = np.zeros((days, 1))
    zeros = np.zeros((days * STEPS_PER_DAY, 1))
    high = np.full((days, 24), 12.)
    oper_high = np.full((days, 36, 3), np.nan)
    oper_high[:, 6:30, 0] = high * 0.6
    oper_high[:, 6:30, 1] = high * 0.8
    oper_high[:, 6:30, 2] = high
    clamped, _ = _causal_debias_aifs(oper_high, zeros, start, stop, windows)
    np.testing.assert_array_equal(clamped[14, 6:30], 0.)
    assert residual_obs.sum() == 0.


def test_causal_aifs_debias_config_requires_pinned_snapshot():
    cfg = json.loads(Path("configs/experiments/v25_d1_01_lgbm_ifs_aifs12z.json").read_text())
    cfg["data"]["aifs_single_12z_causal_debias"] = True
    assert parse_experiment_config(json.dumps(cfg).encode()).document["data"]["aifs_single_12z_causal_debias"]
    del cfg["data"]["aifs_single_12z_snapshot"]
    with pytest.raises(ValueError, match="Causal AIFS 12Z debias"):
        parse_experiment_config(json.dumps(cfg).encode())


def test_causal_aifs_debias_loads_only_aifs_channels_and_default_off_is_unchanged(monkeypatch):
    from datetime import datetime
    from windpower.data.scada_grid import STEPS_PER_DAY
    from windpower.fleet import experiment

    source = Path("configs/experiments/v6_d1_01_ifs_ens_spatial_3x3.json")
    data = json.loads(source.read_text())["data"] | {
        "ifs_oper_12z_snapshot": "a" * 64, "aifs_single_12z_snapshot": "b" * 64,
    }
    start, end = datetime(2025, 9, 1), datetime(2025, 10, 2)
    days = (end - start).days
    ensemble = np.full((days, 36, 12), 5.)
    oper = np.full((days, 36, 3), np.nan)
    oper[:, 6:30, 0] = 6. * 0.6
    oper[:, 6:30, 1] = 6. * 0.8
    oper[:, 6:30, 2] = 6.
    monkeypatch.setattr(experiment, "_load_power", lambda *a: (None, (24.75, 109.75), None))
    monkeypatch.setattr(experiment, "load_gfs", lambda *a, **kw: (None, "gfs"))
    monkeypatch.setattr(experiment, "_transformer_context", lambda *a: (None, "gfs"))
    monkeypatch.setattr(experiment, "_ensemble_context", lambda *a, **kw: (ensemble, "base", {}))
    monkeypatch.setattr(experiment, "load_oper_context", lambda *a, **kw: oper.copy())
    monkeypatch.setattr(experiment, "read_scada_matrix",
                        lambda *a, **kw: (np.full((days * STEPS_PER_DAY, 10, 1), 8.), (24.75, 109.75)))
    baseline = experiment._load_day_ahead(data, start, end)
    assert baseline[6].shape == (days, 36, 18)
    np.testing.assert_equal(baseline[6][..., 12:15], oper)
    np.testing.assert_equal(baseline[6][..., 15:], oper)
    assert "aifs_single_12z_causal_debias" not in baseline[7]

    data["aifs_single_12z_causal_debias"] = True
    enabled = experiment._load_day_ahead(data, start, end)
    assert enabled[6].shape == baseline[6].shape
    np.testing.assert_equal(enabled[6][..., :12], ensemble)
    np.testing.assert_equal(enabled[6][..., 12:15], oper)
    assert not np.array_equal(enabled[6][..., 15:], oper)
    np.testing.assert_allclose(enabled[6][14:, 6:30, 17], 8.)
    np.testing.assert_allclose(enabled[6][:14, 6:30, 17], 6.)
    np.testing.assert_equal(enabled[6][..., :15], baseline[6][..., :15])
    np.testing.assert_equal(enabled[6][:, :6], baseline[6][:, :6])
    assert enabled[7]["aifs_single_12z_causal_debias"]["minimum_valid_days"] == 14
    assert enabled[7]["aifs_single_12z_causal_debias"]["mean_bias_ms"] == pytest.approx(2.)


def test_causal_ifs_debias_config_requires_pinned_snapshot():
    cfg = json.loads(Path("configs/experiments/v25_d1_01_lgbm_ifs_aifs12z.json").read_text())
    cfg["data"]["ifs_oper_12z_causal_debias"] = True
    assert parse_experiment_config(json.dumps(cfg).encode()).document["data"]["ifs_oper_12z_causal_debias"]
    del cfg["data"]["ifs_oper_12z_snapshot"]
    with pytest.raises(ValueError, match="Causal IFS 12Z debias"):
        parse_experiment_config(json.dumps(cfg).encode())


def test_causal_ifs_debias_only_changes_ifs_oper_and_is_causal(monkeypatch):
    from datetime import datetime
    from windpower.data.scada_grid import STEPS_PER_DAY
    from windpower.fleet import experiment

    source = Path("configs/experiments/v6_d1_01_ifs_ens_spatial_3x3.json")
    data = json.loads(source.read_text())["data"] | {
        "ifs_oper_12z_snapshot": "a" * 64, "aifs_single_12z_snapshot": "b" * 64,
    }
    start, end = datetime(2025, 9, 1), datetime(2025, 10, 2)
    days = (end - start).days
    ensemble = np.full((days, 36, 12), 5.)

    def make_oper(speed):
        oper = np.full((days, 36, 3), np.nan)
        oper[:, 6:30, 0] = speed * 0.6
        oper[:, 6:30, 1] = speed * 0.8
        oper[:, 6:30, 2] = speed
        return oper

    ifs_oper, aifs_oper = make_oper(6.), make_oper(7.)
    observed = np.full((days * STEPS_PER_DAY, 10), 8.)
    monkeypatch.setattr(experiment, "_load_power", lambda *a: (None, (24.75, 109.75), None))
    monkeypatch.setattr(experiment, "load_gfs", lambda *a, **kw: (None, "gfs"))
    monkeypatch.setattr(experiment, "_transformer_context", lambda *a: (None, "gfs"))
    monkeypatch.setattr(experiment, "_ensemble_context", lambda *a, **kw: (ensemble, "base", {}))
    monkeypatch.setattr(experiment, "load_oper_context",
                        lambda snapshot, grid, first, stop, model:
                        ifs_oper.copy() if model == "ifs" else aifs_oper.copy())
    monkeypatch.setattr(experiment, "read_scada_matrix",
                        lambda *a, **kw: (observed.copy()[..., None], (24.75, 109.75)))
    baseline = experiment._load_day_ahead(data, start, end)
    assert baseline[6].shape == (days, 36, 18)
    np.testing.assert_equal(baseline[6][..., 12:15], ifs_oper)
    np.testing.assert_equal(baseline[6][..., 15:], aifs_oper)
    assert "ifs_oper_12z_causal_debias" not in baseline[7]
    assert "aifs_single_12z_causal_debias" not in baseline[7]

    data["ifs_oper_12z_causal_debias"] = True
    enabled = experiment._load_day_ahead(data, start, end)
    assert enabled[6].shape == baseline[6].shape
    np.testing.assert_equal(enabled[6][..., :12], ensemble)
    np.testing.assert_equal(enabled[6][..., 15:], aifs_oper)
    np.testing.assert_equal(enabled[6][:, :6, 12:15], ifs_oper[:, :6])
    np.testing.assert_allclose(enabled[6][14:, 6:30, 12], 8. * 0.6)
    np.testing.assert_allclose(enabled[6][14:, 6:30, 13], 8. * 0.8)
    np.testing.assert_allclose(enabled[6][14:, 6:30, 14], 8.)
    np.testing.assert_allclose(enabled[6][:14, 6:30, 14], 6.)
    assert enabled[7]["ifs_oper_12z_causal_debias"]["minimum_valid_days"] == 14
    assert enabled[7]["ifs_oper_12z_causal_debias"]["mean_bias_ms"] == pytest.approx(2.)
    assert "aifs_single_12z_causal_debias" not in enabled[7]

    # Observations at or after the D-1 08:45 cutoff must not alter earlier target days.
    changed = observed.copy()
    changed[((16 - 1) * 24 + 8) * 6:] += 25.
    monkeypatch.setattr(experiment, "read_scada_matrix",
                        lambda *a, **kw: (changed.copy()[..., None], (24.75, 109.75)))
    future = experiment._load_day_ahead(data, start, end)
    np.testing.assert_array_equal(future[6][:17, :, 12:15], enabled[6][:17, :, 12:15])
    assert not np.allclose(future[6][17, 6:30, 14], enabled[6][17, 6:30, 14])


def test_causal_aifs_affine_debias_recovers_slope_and_scales_vectors():
    from windpower.data.scada_grid import STEPS_PER_DAY
    from windpower.fleet.experiment import _causal_debias_oper

    days = 20
    start, stop = date(2025, 1, 1), date(2025, 1, 21)
    windows = {
        "train_start": "2025-01-01", "train_end_exclusive": "2025-01-18",
        "validation_start": "2025-01-18", "validation_end_exclusive": "2025-01-21",
    }
    hours = days * 24
    speed_hourly = np.where(np.arange(hours) % 2 == 0, 3.0, 9.0).reshape(days, 24)
    observed_hourly = 1.2 * speed_hourly + 0.5
    observed = np.repeat(observed_hourly.reshape(-1), 6)[:, None] * np.ones((1, 2))
    theta = np.radians(35.)
    oper = np.full((days, 36, 3), np.nan)
    oper[:, 6:30, 0] = speed_hourly * np.cos(theta)
    oper[:, 6:30, 1] = speed_hourly * np.sin(theta)
    oper[:, 6:30, 2] = speed_hourly
    oper[19, 6, :] = 0.
    oper[19, 7, :] = np.nan
    corrected, audit = _causal_debias_oper(oper, observed, start, stop, windows, mode="affine")
    assert audit["mode"] == "affine"
    assert audit["daily_slope"][13] is None
    assert audit["daily_slope"][14] == pytest.approx(1.2)
    assert audit["daily_intercept"][14] == pytest.approx(0.5)
    assert audit["mean_slope"] == pytest.approx(1.2)
    assert audit["min_slope"] == pytest.approx(1.2)
    assert audit["max_slope"] == pytest.approx(1.2)
    assert audit["mean_intercept"] == pytest.approx(0.5)
    assert audit["by_split"]["validation"]["applied_days"] == 3
    assert audit["by_split"]["validation"]["mean_slope"] == pytest.approx(1.2)
    assert audit["by_split"]["validation"]["mean_intercept"] == pytest.approx(0.5)
    np.testing.assert_array_equal(corrected[13], oper[13])
    expected_speed = 1.2 * speed_hourly[14] + 0.5
    np.testing.assert_allclose(corrected[14, 6:30, 2], expected_speed)
    np.testing.assert_allclose(corrected[14, 6:30, 0] / expected_speed, np.cos(theta))
    np.testing.assert_allclose(corrected[14, 6:30, 1] / expected_speed, np.sin(theta))
    np.testing.assert_allclose(np.hypot(corrected[14, 6:30, 0], corrected[14, 6:30, 1]), expected_speed)
    np.testing.assert_array_equal(corrected[19, 6], [0., 0., 0.])
    assert np.isnan(corrected[19, 7]).all()

    # Scalar mode remains the default and is bit-identical to the historical entry point.
    scalar_corrected, scalar_audit = _causal_debias_oper(oper, observed, start, stop, windows)
    alias_corrected, alias_audit = _causal_debias_oper(oper, observed, start, stop, windows, mode="scalar")
    np.testing.assert_array_equal(scalar_corrected, alias_corrected)
    assert scalar_audit["mode"] == "scalar"
    assert scalar_audit["mean_slope"] == 1.0
    assert scalar_audit["mean_intercept"] == pytest.approx(scalar_audit["mean_bias_ms"])
    assert alias_audit["daily_bias_ms"] == scalar_audit["daily_bias_ms"]
    with pytest.raises(ValueError, match="debias mode"):
        _causal_debias_oper(oper, observed, start, stop, windows, mode="quadratic")


def test_causal_aifs_affine_debias_fallback_clip_and_leakage():
    from windpower.data.scada_grid import STEPS_PER_DAY
    from windpower.fleet.experiment import _causal_debias_oper

    days = 20
    start, stop = date(2025, 1, 1), date(2025, 1, 21)
    windows = {
        "train_start": "2025-01-01", "train_end_exclusive": "2025-01-18",
        "validation_start": "2025-01-18", "validation_end_exclusive": "2025-01-21",
    }

    def make_oper(speed):
        oper = np.full((days, 36, 3), np.nan)
        oper[:, 6:30, 0] = speed * 0.6
        oper[:, 6:30, 1] = speed * 0.8
        oper[:, 6:30, 2] = speed
        return oper

    # Constant AIFS speed has zero variance: slope falls back to 1.0 and intercept to mean residual.
    constant_speed = np.full((days, 24), 6.0)
    observed_const = np.repeat(np.full(days * 24, 8.0), 6)[:, None] * np.ones((1, 2))
    oper_const = make_oper(constant_speed)
    corrected_const, audit_const = _causal_debias_oper(
        oper_const, observed_const, start, stop, windows, mode="affine")
    assert audit_const["daily_slope"][14] == 1.0
    assert audit_const["daily_intercept"][14] == pytest.approx(2.0)
    np.testing.assert_allclose(corrected_const[14, 6:30, 2], 8.0)

    # Steep observed relation is physically clipped to a 1.5 slope with matched intercept.
    vary = np.where(np.arange(days * 24) % 2 == 0, 3.0, 9.0).reshape(days, 24)
    observed_steep = np.repeat((4.0 * vary).reshape(-1), 6)[:, None] * np.ones((1, 2))
    oper_vary = make_oper(vary)
    corrected_steep, audit_steep = _causal_debias_oper(
        oper_vary, observed_steep, start, stop, windows, mode="affine")
    assert audit_steep["daily_slope"][14] == pytest.approx(1.5)
    assert audit_steep["daily_intercept"][14] == pytest.approx(24.0 - 1.5 * 6.0)
    np.testing.assert_allclose(corrected_steep[14, 6:30, 2], 1.5 * vary[14] + 15.0)

    # Changing observations at or after the D-1 08:45 cutoff must not affect earlier target days.
    normal_obs = np.repeat((1.2 * vary + 0.5).reshape(-1), 6)[:, None] * np.ones((1, 2))
    corrected, audit = _causal_debias_oper(oper_vary, normal_obs, start, stop, windows, mode="affine")
    changed = normal_obs.copy()
    cutoff = (16 - 1) * 24 + 8
    changed[cutoff * 6:] += 25.0
    corrected_changed, audit_changed = _causal_debias_oper(
        oper_vary, changed, start, stop, windows, mode="affine")
    np.testing.assert_array_equal(corrected_changed[:17], corrected[:17])
    assert audit_changed["daily_slope"][16] == pytest.approx(audit["daily_slope"][16])
    assert audit_changed["daily_intercept"][16] == pytest.approx(audit["daily_intercept"][16])
    assert audit_changed["daily_intercept"][17] != audit["daily_intercept"][17]
    assert np.isfinite(audit["valid_days"][14])
    assert constant_speed.shape == (days, 24) and STEPS_PER_DAY > 0
    assert np.isfinite(normal_obs).all()


def test_causal_aifs_affine_debias_mode_config_validation():
    raw = json.loads(Path("configs/experiments/v28_d1_01_aifs_affine_debias.json").read_text())
    parsed = parse_experiment_config(json.dumps(raw).encode()).document
    assert parsed["data"]["aifs_single_12z_causal_debias_mode"] == "affine"
    scalar = json.loads(json.dumps(raw))
    scalar["data"]["aifs_single_12z_causal_debias_mode"] = "scalar"
    assert parse_experiment_config(json.dumps(scalar).encode()).document[
        "data"]["aifs_single_12z_causal_debias_mode"] == "scalar"
    disabled = json.loads(json.dumps(raw))
    disabled["data"]["aifs_single_12z_causal_debias"] = False
    with pytest.raises(ValueError, match="Causal AIFS 12Z debias mode"):
        parse_experiment_config(json.dumps(disabled).encode())
    invalid = json.loads(json.dumps(raw))
    invalid["data"]["aifs_single_12z_causal_debias_mode"] = "quadratic"
    with pytest.raises(ValueError):
        parse_experiment_config(json.dumps(invalid).encode())


def test_oper_scalar_speed_interp_preserves_speed_under_direction_rotation(tmp_path, monkeypatch, snapshots):
    monkeypatch.setattr(oper, "AIFS_CACHE", tmp_path)
    speeds = {24: 2., 30: 6., 36: 6., 42: 9., 48: 4., 54: 5.}
    directions = {24: 1., 30: 1., 36: -1., 42: -1., 48: 1., 54: 1.}
    for lead in oper.AIFS_LEADS:
        row = _row(lead)
        row["key"] = oper.object_key(TARGET, lead, "aifs-single")
        row["wind"] = np.tile([speeds[lead] * directions[lead], 0.], (3, 3, 1)).tolist()
        path = oper.tile_path(TARGET, lead, "aifs-single")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row))
    digest = oper.freeze_archive(TARGET, STOP, "aifs-single")["snapshot"]
    default = oper.load_oper_context(digest, oper.GRID, TARGET, STOP, "aifs-single")
    disabled = oper.load_oper_context(digest, oper.GRID, TARGET, STOP, "aifs-single",
                                      scalar_speed_interp=False)
    np.testing.assert_array_equal(default, disabled)
    enabled = oper.load_oper_context(digest, oper.GRID, TARGET, STOP, "aifs-single",
                                     scalar_speed_interp=True)
    np.testing.assert_array_equal(enabled[..., :2], default[..., :2])
    leads = np.asarray(oper.AIFS_LEADS, dtype=float)
    native_speed = np.asarray([speeds[lead] for lead in oper.AIFS_LEADS])
    np.testing.assert_allclose(enabled[0, 6:30, 2], np.interp(np.arange(28, 52), leads, native_speed))
    # f33 lies midway between opposite f30/f36 vectors: linear (u, v) cancels while scalar speed stays 6.
    midpoint = 6 + (33 - 28)
    assert np.hypot(default[0, midpoint, 0], default[0, midpoint, 1]) == pytest.approx(0., abs=1e-12)
    assert enabled[0, midpoint, 2] == pytest.approx(6.)
    assert np.isnan(enabled[0, :6]).all() and np.isnan(enabled[0, 30:]).all()


def test_oper_spatial_mean_speed_uses_3x3_mean_and_keeps_center_vectors(tmp_path, monkeypatch, snapshots):
    monkeypatch.setattr(oper, "CACHE", tmp_path)
    means, centers = [], []
    for lead in oper.LEADS:
        row = _row(lead)
        tile = np.zeros((3, 3, 2))
        tile[0, 0, 0] = 10.
        tile[1, 1, 0] = float(lead)
        tile[2, 2, 1] = 3.
        row["wind"] = tile.tolist()
        path = oper.tile_path(TARGET, lead)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row))
        speeds = np.hypot(tile[..., 0], tile[..., 1])
        means.append(speeds[np.isfinite(speeds)].mean())
        centers.append(float(np.hypot(*tile[1, 1])))
    digest = oper.freeze_archive(TARGET, STOP)["snapshot"]
    default = oper.load_oper_context(digest, oper.GRID, TARGET, STOP)
    disabled = oper.load_oper_context(digest, oper.GRID, TARGET, STOP,
                                      scalar_speed_interp=False, spatial_mean_speed=False)
    np.testing.assert_array_equal(default, disabled)
    spatial = oper.load_oper_context(digest, oper.GRID, TARGET, STOP, spatial_mean_speed=True)
    scalar = oper.load_oper_context(digest, oper.GRID, TARGET, STOP, scalar_speed_interp=True)
    assert spatial.shape == (1, 36, 3)
    np.testing.assert_array_equal(spatial[..., :2], default[..., :2])
    leads = np.asarray(oper.LEADS, dtype=float)
    np.testing.assert_allclose(spatial[0, 6:30, 2], np.interp(np.arange(28, 52), leads, means))
    np.testing.assert_allclose(scalar[0, 6:30, 2], np.interp(np.arange(28, 52), leads, centers))
    assert not np.allclose(spatial[0, 6:30, 2], scalar[0, 6:30, 2])
    assert np.isnan(spatial[0, :6]).all() and np.isnan(spatial[0, 30:]).all()
    with pytest.raises(ValueError, match="spatial mean"):
        oper.load_oper_context(digest, oper.GRID, TARGET, STOP, "aifs-single", spatial_mean_speed=True)


def test_aifs_18z_freeze_uses_independent_model_and_target_hours(tmp_path, monkeypatch, snapshots):
    monkeypatch.setattr(oper, "AIFS_18Z_CACHE", tmp_path)
    issued, _, cutoff = day_times(TARGET, 18)
    for lead in oper.AIFS_18Z_LEADS:
        row = {
            "key": oper.object_key(TARGET, lead, "aifs-single-18z"),
            "grid": oper.GRID,
            "issued": issued.isoformat(),
            "modified": cutoff.isoformat(),
            "ranges": {"100u": [0, 19], "100v": [20, 39]},
            "etag": "etag",
            "sha256": {"100u": "a" * 64, "100v": "b" * 64},
            "wind": np.tile([float(lead), 0.], (3, 3, 1)).tolist(),
        }
        path = oper.tile_path(TARGET, lead, "aifs-single-18z")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row))
    frozen = oper.freeze_archive(TARGET, STOP, "aifs-single-18z")
    digest = frozen["snapshot"]
    assert frozen["tiles"] == 6
    assert ("aifs-single-18z", digest) in snapshots
    assert ("aifs-single", digest) not in snapshots
    data = oper.load_oper_context(digest, oper.GRID, TARGET, STOP, "aifs-single-18z")
    assert data.shape == (1, 36, 3)
    np.testing.assert_allclose(data[0, 6, 0], 22.)   # local 00:00 = lead 22h from D-2 18Z
    np.testing.assert_allclose(data[0, 29, 0], 45.)  # local 23:00 = lead 45h from D-2 18Z
    np.testing.assert_allclose(data[0, 6:30, 2], np.arange(22., 46.))
    assert np.isnan(data[0, :6]).all() and np.isnan(data[0, 30:]).all()
    with pytest.raises(KeyError):
        oper.load_oper_context(digest, oper.GRID, TARGET, STOP, "aifs-single")

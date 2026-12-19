"""Portable champion artifact integrity and causality/input contract tests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from windpower.fleet import champion_portable as portable
from windpower.fleet import champion_runtime as runtime


def _write_artifact(root: Path, *, trusted=True, test_unlocked=False):
    root.mkdir(parents=True, exist_ok=True)
    (root / "metadata.json").write_text(json.dumps({
        "test_unlocked": test_unlocked, "task": "ultra_short",
        "validation_target_day": "2025-10-20",
    }), encoding="utf-8")
    np.savez(root / "stats.npz", capacity=np.ones(1))
    np.savez(root / "weights.npz", weight=np.ones((1, 1)))
    digests = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
               for name in ("metadata.json", "stats.npz", "weights.npz")}
    (root / "manifest.json").write_text(json.dumps({
        "origin": "WindDesk internal training export" if trusted else "unknown",
        "trusted": trusted, "sha256": digests, "format": "numpy_npz_allow_pickle_false",
    }), encoding="utf-8")


def test_artifact_integrity_blocks_tamper_and_untrusted(tmp_path):
    good = tmp_path / "good"
    _write_artifact(good)
    meta, stats = portable.verify_artifact(good)
    assert meta["task"] == "ultra_short" and "capacity" in stats.files
    bad = tmp_path / "untrusted"
    _write_artifact(bad, trusted=False)
    with pytest.raises(ValueError, match="可信内部导出"):
        portable.verify_artifact(bad)
    tampered = tmp_path / "tampered"
    _write_artifact(tampered)
    (tampered / "metadata.json").write_text('{"test_unlocked": false, "task": "changed"}', encoding="utf-8")
    with pytest.raises(ValueError, match="校验失败"):
        portable.verify_artifact(tampered)


def test_input_slice_rejects_non_10min_gaps_and_wrong_shapes(tmp_path):
    meta = {"lag": [1], "lags": [1], "horizons": [1], "turbines": ["F01"]}
    data = tmp_path / "bad.npz"
    np.savez(
        data,
        time=np.asarray(["2025-10-20 00:00", "2025-10-20 00:20"]),
        issue_time=np.asarray(["2025-10-20 00:00"]),
        power=np.zeros((2, 1)), nacelle=np.zeros((2, 1)),
        gfs_reference=np.zeros(2), ifs_reference=np.zeros(2),
        weather=np.zeros((1, 1, 18)),
    )
    with pytest.raises(ValueError, match="连续递增"):
        portable._check_slice(meta, data)


ARTIFACT = Path("runs/champion_portable/ultra_short")
INPUT = ARTIFACT / "input_validation_slice.npz"


@pytest.mark.skipif(not (ARTIFACT / "weights.npz").is_file() or not INPUT.is_file(),
                    reason="local exported V7 portable artifact not present")
def test_ported_v7_matches_frozen_validation_and_uses_no_database(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://invalid:invalid@127.0.0.1:1/invalid")
    output = tmp_path / "portable.parquet"
    summary = portable.predict_ultra(ARTIFACT, INPUT, output)
    assert summary["rows"] == 34560 and summary["target_day"] == "2025-10-20"
    comparison = runtime.run_portable_inference("ultra_short", __import__("datetime").date(2025, 10, 20), tmp_path / "out")
    report = json.loads((tmp_path / "out" / "comparison.json").read_text(encoding="utf-8"))
    assert report["samples"] == 34560
    assert report["max_abs_diff_kw"] < 0.002
    assert report["database_required"] is False and report["training_required"] is False
    assert report["default_lead"] == 60 and len(report["series_by_lead"]) == 24
    assert report["comparison_reference_label"] == "导出时验证最大差"
    assert report["series"]["step_minutes"] == 10
    assert report["series"]["step_hours"] == pytest.approx(1 / 6)
    assert report["series"]["lead_minutes"] == 60 and report["series"]["lead_unit"] == "minute"
    assert all(block["step_minutes"] == 10 and block["step_hours"] == pytest.approx(1 / 6)
               and block["lead_unit"] == "minute" for block in report["series_by_lead"].values())


@pytest.mark.skipif(not (ARTIFACT / "weights.npz").is_file() or not INPUT.is_file(),
                    reason="local exported V7 portable artifact not present")
def test_features_only_use_strictly_past_rows_for_each_issue():
    meta, stats = portable.verify_artifact(ARTIFACT)
    data, time_axis, issues, idx = portable._check_slice(meta, INPUT)
    history, clock, wind, latest, capacity = portable._build_ultra_features(meta, stats, data, issues, idx)
    first = int(idx[0])
    raw = {name: np.array(data[name], copy=True) for name in ("power", "nacelle", "gfs_reference", "ifs_reference")}
    # Perturb future actual SCADA observations at/after the first issue time;
    # issue-time forecast references and weather are legitimately available at
    # issue and must stay unchanged. First-issue features must be identical.
    raw["power"][first:] = 0.0
    raw["nacelle"][first:] = 0.0
    changed = {name: raw[name] for name in raw}
    changed.update(gfs_reference=data["gfs_reference"], ifs_reference=data["ifs_reference"],
                   weather=data["weather"])
    h2, c2, w2, l2, cap2 = portable._build_ultra_features(meta, stats, changed, issues, idx)
    assert np.array_equal(history[0], h2[0]) and np.array_equal(latest[0], l2[0])
    assert np.array_equal(clock[0], c2[0]) and np.array_equal(wind[0], w2[0]) and np.array_equal(capacity, cap2)


DAY_ARTIFACT = Path("runs/champion_portable/day_ahead")
MEDIUM_ARTIFACT = Path("runs/champion_portable/medium_term")


@pytest.mark.skipif(not (DAY_ARTIFACT / "weights.npz").is_file(),
                    reason="local exported V38 day-ahead portable artifact not present")
def test_ported_v38_matches_frozen_validation_without_database(tmp_path, monkeypatch):
    import polars as pl
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://offline:offline@127.0.0.1:1/offline")
    output = tmp_path / "day.parquet"
    summary = portable.predict_artifact(DAY_ARTIFACT, DAY_ARTIFACT / "input_validation_slice.npz", output)
    assert summary["task"] == "day_ahead" and summary["target_day"] == "2026-04-19"
    assert summary["rows"] == 1440
    assert summary["site_wind_local_max_diff"]["d1"] < 1e-8
    frozen = pl.read_parquet("runs/v38_d1_01_season_upwind_timexer/predictions.parquet").filter(
        (pl.col("split") == "validation") & (pl.col("valid_at").dt.date() == __import__("datetime").date(2026, 4, 19))
    )
    portable_frame = pl.read_parquet(output)
    joined = frozen.join(portable_frame, on=["turbine", "valid_at"], how="inner", validate="1:1",
                         suffix="_portable")
    assert joined.height == frozen.height == portable_frame.height == 1440
    diff = joined.select((pl.col("prediction_kw_portable") - pl.col("prediction_kw")).abs().max()).item()
    assert diff < 0.02


@pytest.mark.skipif(not (MEDIUM_ARTIFACT / "weights.npz").is_file(),
                    reason="local exported V33 medium-term portable artifact not present")
def test_ported_v33_all_leads_match_frozen_validation_without_database(tmp_path, monkeypatch):
    import polars as pl
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://offline:offline@127.0.0.1:1/offline")
    output = tmp_path / "medium.parquet"
    summary = portable.predict_artifact(MEDIUM_ARTIFACT, MEDIUM_ARTIFACT / "input_validation_slice.npz", output)
    assert summary["task"] == "medium_term" and summary["leads"] == [1, 2, 3, 4, 5, 6, 7]
    assert summary["rows"] == 10080
    assert summary["site_wind_local_max_diff"]["l4"] < 1e-8
    frozen = pl.read_parquet("runs/v33_med_01_d4_oof_weights/predictions.parquet").filter(
        (pl.col("split") == "validation") & (pl.col("valid_at").dt.date() == __import__("datetime").date(2026, 4, 19))
    )
    portable_frame = pl.read_parquet(output)
    joined = frozen.join(portable_frame, on=["turbine", "valid_at", "lead"], how="inner", validate="1:1",
                         suffix="_portable")
    assert joined.height == frozen.height == portable_frame.height == 10080
    for lead in range(1, 8):
        part = joined.filter(pl.col("lead") == lead)
        assert part.height == 1440
        diff = part.select((pl.col("prediction_kw_portable") - pl.col("prediction_kw")).abs().max()).item()
        assert diff < 0.05


LIVE_INPUT = ARTIFACT / "input_live_issue.npz"


@pytest.mark.skipif(not LIVE_INPUT.is_file(),
                    reason="local simulated-live V7 input slice not present")
def test_simulated_live_v7_causal_input_matches_frozen_issue_without_future(tmp_path, monkeypatch):
    import polars as pl
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://offline:offline@127.0.0.1:1/offline")
    with np.load(LIVE_INPUT, allow_pickle=False) as data:
        issue_index = list(data["time"]).index(str(data["issue_time"][0]))
        assert issue_index == 144
        for name in ("power", "nacelle"):
            assert np.isnan(data[name][issue_index:]).all()
        for name in ("gfs_reference", "ifs_reference"):
            assert np.isfinite(data[name][issue_index]).all()
            assert np.isnan(data[name][issue_index + 1:]).all()
    output = tmp_path / "live.parquet"
    summary = portable.predict_artifact(ARTIFACT, LIVE_INPUT, output)
    assert summary["rows"] == 240 and summary["target_day"] == "2025-10-21"
    live = pl.read_parquet(output)
    frozen = pl.read_parquet("runs/v7_us_01_ifs_spatial_3x3_rolling/predictions.parquet").filter(
        (pl.col("split") == "validation")
        & (pl.col("issued_at").dt.date() == __import__("datetime").date(2025, 10, 21))
        & (pl.col("issued_at").dt.hour() == 12) & (pl.col("issued_at").dt.minute() == 0)
    )
    joined = frozen.select(["turbine", "valid_at", "lead", "prediction_kw"]).join(
        live, on=["turbine", "valid_at", "lead"], how="inner", validate="1:1")
    assert joined.height == frozen.height == live.height == 240
    diff = joined.select((pl.col("prediction_kw_right") - pl.col("prediction_kw")).abs().max()).item()
    assert diff < 0.002


@pytest.mark.skipif(not (ARTIFACT / "weights.npz").is_file() or not INPUT.is_file(),
                    reason="local exported V7 portable artifact not present")
def test_portable_cache_singleflight_and_content_invalidation(tmp_path, monkeypatch):
    import shutil
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    portable._clear_caches()
    artifact = tmp_path / "artifact"
    shutil.copytree(ARTIFACT, artifact)
    input_path = artifact / "input_validation_slice.npz"
    calls = []
    original_forward = portable._forward_ultra_numpy

    def slow_forward(*args, **kwargs):
        calls.append(threading.get_ident())
        time.sleep(0.05)
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(portable, "_forward_ultra_numpy", slow_forward)
    outputs = [tmp_path / f"out-{index}.csv" for index in range(4)]
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            summaries = list(pool.map(
                lambda output: portable.predict_artifact(artifact, input_path, output),
                outputs,
            ))
        assert len(calls) == 1
        payloads = [output.read_bytes() for output in outputs]
        assert payloads[0] and all(payload == payloads[0] for payload in payloads)
        assert all(summary["rows"] == 34560 for summary in summaries)
        portable.predict_artifact(artifact, input_path, tmp_path / "again.csv")
        assert len(calls) == 1

        with np.load(input_path, allow_pickle=False) as data:
            arrays = {name: np.array(data[name], copy=True) for name in data.files}
        power = arrays["power"].astype(np.float64).copy()
        finite = np.isfinite(power)
        power[finite] *= 0.9
        arrays["power"] = power
        changed = artifact / "changed_input.npz"
        np.savez_compressed(changed, **arrays)
        changed_summary = portable.predict_artifact(artifact, changed, tmp_path / "changed.csv")
        assert len(calls) == 2 and changed_summary["rows"] == 34560
        assert (tmp_path / "changed.csv").read_bytes() != payloads[0]

        metadata = artifact / "metadata.json"
        metadata.write_text(metadata.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="校验失败"):
            portable.verify_artifact(artifact)
    finally:
        portable._clear_caches()


def test_champion_portable_has_single_linear_helper():
    source = Path(portable.__file__).read_text(encoding="utf-8")
    assert source.count("def _linear(") == 1

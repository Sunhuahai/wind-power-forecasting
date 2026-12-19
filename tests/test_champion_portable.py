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

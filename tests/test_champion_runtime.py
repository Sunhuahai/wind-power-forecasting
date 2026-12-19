"""Champion model registry, fallback, calibration and inference contract tests."""
from __future__ import annotations

import json
from datetime import date

import polars as pl
import pytest

from windpower.fleet import champion_runtime as cr
from windpower.fleet import winddesk_extension as ext


def _write_day(root, model_id, rows):
    folder = root / model_id
    folder.mkdir(parents=True)
    lines = ["split,scope,turbine,target_day,accuracy,passed,valid_points,complete,lead"]
    for i, (accuracy, passed) in enumerate(rows):
        lines.append(f"validation,fleet_sum,,2025-10-{20 + i:02d},{accuracy},{str(passed).lower()},144,true,1")
    (folder / "per_day.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_calibration_is_per_model_and_hides_small_samples(tmp_path, monkeypatch):
    _write_day(tmp_path, "v38_d1_01_season_upwind_timexer", [(0.62, True)] * 40)
    _write_day(tmp_path, "v6_d1_01_ifs_ens_spatial_3x3", [(0.55, False)] * 12)
    monkeypatch.setattr(cr, "RUNS", tmp_path)
    good = cr.calibration("day_ahead", "v38_d1_01_season_upwind_timexer")
    assert good["days"] == 40 and good["hits"] == 40 and good["probability"] == 1.0
    small = cr.calibration("day_ahead", "v6_d1_01_ifs_ens_spatial_3x3")
    assert small["days"] == 12 and small["probability"] is None and "样本不足" in small["note"]


def test_recommendation_is_walk_forward_and_same_sample(tmp_path, monkeypatch):
    _write_day(tmp_path, "v38_d1_01_season_upwind_timexer", [(0.60, False)] * 35 + [(0.70, True)] * 5)
    _write_day(tmp_path, "v6_d1_01_ifs_ens_spatial_3x3", [(0.55, False)] * 35 + [(0.65, True)] * 5)
    monkeypatch.setattr(cr, "RUNS", tmp_path)
    report = cr.recommendation_forward_report("day_ahead")
    assert report["same_sample_days"] == 10
    assert report["candidate_ids"][0].startswith("v38")
    assert report["delta_vs_champion"] == 0.0
    assert report["champion_selection_share"] == 1.0


def test_model_decision_explicitly_degrades_to_fallback(tmp_path, monkeypatch):
    _write_day(tmp_path, "v38_d1_01_season_upwind_timexer", [(0.62, True)] * 31)
    monkeypatch.setattr(cr, "RUNS", tmp_path)
    monkeypatch.setattr(cr, "input_status", lambda task, target=None: {
        "ready": False, "missing": ["缺少气象快照"], "actions": ["补齐缓存"],
        "data_time": {"validation_start": "2025-10-20", "validation_end_exclusive": "2026-04-20"},
    })
    decision = cr.model_decision("day_ahead", date(2026, 4, 19))
    assert decision["degraded"] is True
    assert decision["role"] == "fallback"
    assert "缺少气象快照" in decision["reason"]
    assert decision["prediction_kind"] == "fallback_inference"


def test_prediction_comparison_reports_pointwise_difference(tmp_path):
    base = pl.DataFrame({
        "turbine": ["F01", "F01"], "valid_at": pl.Series(["2025-10-20 00:00", "2025-10-20 01:00"]).str.to_datetime(),
        "lead": [1, 1], "split": ["validation", "validation"],
        "actual_kw": [30000.0, 32000.0], "prediction_kw": [31000.0, 33000.0],
    })
    same = base.with_columns(pl.col("prediction_kw").alias("prediction_kw"))
    for name, frame in (("frozen", base), ("same", same)):
        folder = tmp_path / name
        folder.mkdir()
        frame.write_parquet(folder / "predictions.parquet")
    report = cr.compare_prediction_dirs("day_ahead", tmp_path / "frozen", tmp_path / "same")
    assert report["samples"] == 2 and report["exact_match"] is True and report["max_abs_diff_kw"] == 0.0
    changed = base.with_columns(pl.col("prediction_kw") + 2.0)
    folder = tmp_path / "changed"
    folder.mkdir()
    changed.write_parquet(folder / "predictions.parquet")
    report = cr.compare_prediction_dirs("day_ahead", tmp_path / "frozen", folder)
    assert report["exact_match"] is False and report["max_abs_diff_kw"] == pytest.approx(2.0)


def test_live_config_single_target_and_test_lock(tmp_path):
    cfg = json.loads(cr.live_validation_config("ultra_short", date(2025, 10, 20), tmp_path).read_text())
    assert cfg["data"]["windows"]["validation_start"] == "2025-10-20"
    assert cfg["data"]["windows"]["validation_end_exclusive"] == "2025-10-21"
    assert cfg["data"]["windows"]["train_end_exclusive"] == "2025-10-19"
    assert cfg["data"]["windows"]["test_start"] == "2026-04-20"
    with pytest.raises(ValueError, match="不在冻结验证窗口"):
        cr.live_validation_config("ultra_short", date(2026, 4, 20), tmp_path)


def test_winddesk_dispatch_rejects_bad_champion_jobs(tmp_path):
    with pytest.raises(ValueError, match="任务"):
        ext.dispatch(tmp_path, tmp_path, {"action": "champion_infer", "task": "test", "target_day": "2025-10-20"})
    with pytest.raises(ValueError, match="任务编号"):
        ext.dispatch(tmp_path, tmp_path, {"action": "champion_job", "job_id": "../x"})


def test_input_status_gives_actionable_missing_snapshot_prompt(monkeypatch):
    monkeypatch.setattr(cr, "database_snapshot_status", lambda task: [
        {"snapshot": "abc", "table": None, "ok": False, "reason": "需先回补气象快照"},
    ])
    monkeypatch.setattr(cr, "nwp_sync_status", lambda target=None: {"ok": True, "target_day": "2026-12-20", "sources": []})
    status = cr.input_status("day_ahead", date(2026, 4, 19))
    assert status["ready"] is False
    assert "缺少气象快照 abc" in status["missing"]
    assert "需先回补气象快照" in status["actions"]


def test_portable_curve_step_metadata_contract():
    assert cr._curve_step_metadata("ultra_short") == {"step_minutes": 10, "step_hours": 10 / 60}
    assert cr._curve_step_metadata("day_ahead") == {"step_minutes": 60, "step_hours": 1.0}
    assert cr._curve_step_metadata("medium_term") == {"step_minutes": 60, "step_hours": 1.0}
    assert ext._curve_step_metadata("ultra_short") == {"step_minutes": 10, "step_hours": 10 / 60}
    assert ext._curve_step_metadata("day_ahead") == {"step_minutes": 60, "step_hours": 1.0}
    assert ext._curve_step_metadata("medium_term") == {"step_minutes": 60, "step_hours": 1.0}

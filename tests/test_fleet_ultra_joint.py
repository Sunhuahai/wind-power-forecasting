import json
from pathlib import Path

import numpy as np
import pytest

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet import ultra_joint
from windpower.fleet.experiment_config import parse_experiment_config


def test_joint_history_excludes_the_issue_and_future_slots():
    power = np.arange(60.).reshape(30, 2)
    capacity = np.array([50., 75.])
    issues = np.array([7, 11])
    before = ultra_joint.joint_issue_inputs(power, issues, [1, 2, 6], capacity)
    np.testing.assert_equal(before[-1], power[issues - 1])
    for issue, history in zip(issues, before[0], strict=True):
        changed = power.copy()
        changed[issue:] += 1000.
        observed, _, _ = ultra_joint.joint_issue_inputs(changed, np.array([issue]), [1, 2, 6], capacity)
        np.testing.assert_equal(observed[0], history)
    with pytest.raises(ValueError, match="before issue"):
        ultra_joint.joint_issue_inputs(power, np.array([5]), [1, 6], capacity)


def test_soft_weights_are_per_lead_and_train_only(monkeypatch):
    doc = json.loads(Path("configs/experiments/v3_us_01a_joint_gx_hard_route.json").read_text())
    doc["data"]["windows"].update(train_start="2025-01-01", train_end_exclusive="2025-01-07",
                                  validation_start="2025-01-08", validation_end_exclusive="2025-01-10",
                                  test_start="2025-01-10", test_end_exclusive="2025-01-11")
    doc["product"]["lead_blend"] = {"block_days": 1, "folds": 2}
    config = parse_experiment_config(json.dumps(doc).encode())
    observed = np.full((9 * STEPS_PER_DAY, 2), 50.)
    horizons = np.array([1, 24])

    def members(config, power, weather, windows, horizons):
        for window in windows:
            assert window.training.stop + horizons[-1] <= window.prediction.start
            assert window.prediction.stop <= 6 * STEPS_PER_DAY
        actual = power[windows[0].prediction.start:windows[-1].prediction.stop]
        return np.stack((actual - 10, actual)), np.stack((actual, actual + 10)), []

    monkeypatch.setattr(ultra_joint, "_forecast_maps", members)
    weights, fit = ultra_joint.calibrate_joint_weights(config, observed, None, horizons)
    np.testing.assert_allclose(weights, [1., 0.], atol=1e-8)
    assert fit["common_complete_days_by_lead"] == [2, 2]
    observed[7 * STEPS_PER_DAY:] = 1200.
    changed, _ = ultra_joint.calibrate_joint_weights(config, observed, None, horizons)
    np.testing.assert_array_equal(changed, weights)
    plain = np.array([[[1., 2.]], [[2., 2.]]])
    joint = np.array([[[3., 4.]], [[0., 4.]]])
    np.testing.assert_equal(ultra_joint.rolling_soft_blend(plain, joint, np.array([.5, 1.])),
                            [[[2., 3.]], [[0., 4.]]])


def test_soft_blend_ablation_keeps_the_joint_training_config():
    folder = Path("configs/experiments")
    hard, soft = (parse_experiment_config((folder / f"{key}.json").read_bytes()).document for key in
                  ("v3_us_01a_joint_gx_hard_route", "v3_us_01_joint_gx_soft_blend"))
    for cfg in (hard, soft):
        cfg.pop("experiment_id")
    assert hard["product"].pop("lead_blend")["frozen_alpha"] == [0.] * 3 + [1.] * 21
    assert soft["product"].pop("lead_blend") == {"block_days": 42, "folds": 2}
    assert hard == soft


def test_expanding_joint_config_freezes_weights_and_keeps_labels_pre_issue():
    from windpower.fleet.experiment_training import _expanding_schedule

    path = Path("configs/experiments/v3_us_02_joint_expanding.json")
    config = parse_experiment_config(path.read_bytes())
    windows = _expanding_schedule(config, config.windows.validation_end_exclusive)
    assert config.document["product"]["lead_blend"]["weight_source"] == "v3_us_01_joint_gx_soft_blend"
    assert len(config.document["product"]["lead_blend"]["frozen_alpha"]) == 24
    assert len(windows) == 7
    for window in windows:
        assert window.training.stop <= window.prediction.start - 24

import json
from datetime import datetime
from io import StringIO
from pathlib import Path

import numpy as np
import pytest

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet import ultra_joint
from windpower.fleet.curtailment import WIND_CENTERS
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.features import rolling_scada_physics
from windpower.fleet.scada_mechanical import mechanical_rows


def test_physical_scada_masks_and_history_is_strictly_preissue():
    nacelle = np.full((20, 2), 8.)
    mechanics = np.broadcast_to([10., np.nan, 150., 5.], (20, 2, 4)).copy()
    nacelle[5, 0] = 61.
    mechanics[5, 0, 3] = -1.
    physical = rolling_scada_physics(nacelle, mechanics)
    physical["gfs_reference"] = np.full(20, 5.)
    early = ultra_joint.issue_physical_history(physical, np.array([6]))
    np.testing.assert_allclose(early[0, 0], [np.nan, 8., 8., 8., 10., 10., 10., np.nan, 5., 5., np.nan])
    np.testing.assert_allclose(early[0, 1], [8., 8., 8., 8., 10., 10., 10., 5., 5., 5., 3.])
    for field in ("nacelle", "pitch_mean", "rotor_rpm"):
        physical[field][6:] = 500.
    np.testing.assert_array_equal(ultra_joint.issue_physical_history(physical, np.array([6])), early)
    with pytest.raises(ValueError, match="every requested channel"):
        rolling_scada_physics(np.full_like(nacelle, np.nan))


def test_mechanical_archive_rows_end_before_validation_cutoff():
    rows = StringIO("统计时间,设备名称,平均1#变桨桨距角(deg),平均2#变桨桨距角(deg),"
                    "平均3#变桨桨距角(deg),平均叶轮转速瞬时值(rpm)\n"
                    "2026/04/19 23:50,F01,4,--,6,13\n"
                    "2026/04/20 00:00,F02,9,9,9,9\n")
    assert list(mechanical_rows(rows, "F01", datetime(2026, 4, 19), datetime(2026, 4, 20))) == [
        (datetime(2026, 4, 19, 23, 50), 4., None, 6., 13.),
    ]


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


def test_trend_channels_are_causal_slopes_with_masks():
    steps, turbines = 30, 2
    power = (np.arange(steps)[:, None] * np.array([10., 20.])[None, :]).astype(float)
    wind = (np.arange(steps)[:, None] * np.ones((1, turbines))).astype(float)
    wind[9, 0] = np.nan
    capacity = np.array([100., 100.])
    physical = {"nacelle": wind}
    issues = np.array([12])
    base = ultra_joint.joint_issue_inputs(power, issues, [1, 2, 3, 6], capacity,
                                          physical=physical, standardize_physical=lambda x: x)[0]
    history = ultra_joint.joint_issue_inputs(power, issues, [1, 2, 3, 6], capacity,
                                             physical=physical, standardize_physical=lambda x: x,
                                             trend_channels=True)[0]
    assert history.shape[-1] == base.shape[-1] + 10
    trend = history[0, :, -10:]
    # power slopes per step in capacity units: turbine steps of 10/20 kW per 100 kW capacity
    np.testing.assert_allclose(trend[1, [0, 1, 2, 3]], [.2, 1., .2, 1.])
    # nacelle slopes scaled by 1/3: 1 m/s per step -> 1/3; turbine 0 lag-3 pair is intact here
    np.testing.assert_allclose(trend[1, [4, 5]], [1. / 3., 1.])
    np.testing.assert_allclose(trend[1, [8, 9]], [.15, 1.])
    changed_power, changed_wind = power.copy(), wind.copy()
    changed_power[12:] += 1000.
    changed_wind[12:] += 100.
    observed = ultra_joint.joint_issue_inputs(changed_power, issues, [1, 2, 3, 6], capacity,
                                              physical={"nacelle": changed_wind},
                                              standardize_physical=lambda x: x, trend_channels=True)[0]
    np.testing.assert_equal(observed[0], history[0])
    with pytest.raises(ValueError, match="lags 1, 3 and 6"):
        ultra_joint.joint_issue_inputs(power, issues, [1, 2], capacity, trend_channels=True)


def test_joint_ifs_bias_uses_previous_nacelle_and_current_asof_ifs():
    nacelle = np.full((20, 2), 8.)
    nacelle[10:] = 30.
    physical = {"nacelle": nacelle, "gfs_reference": np.full(20, 5.), "ifs_reference": np.full(20, 6.)}
    history = ultra_joint.issue_physical_history(physical, np.array([10]))
    np.testing.assert_array_equal(history[0, :, -2:], [[3., 2.], [3., 2.]])


def test_turbine_displacements_point_from_key_to_query():
    coords = {"east": (25., 110.01), "west": (25., 110.), "north": (25.01, 110.)}
    offsets = ultra_joint.turbine_displacements_km(coords, ("west", "east", "north"))
    np.testing.assert_allclose(offsets[1, 0], [1.008, 0.], atol=.002)
    np.testing.assert_allclose(offsets[2, 0], [0., 1.112], atol=.002)
    np.testing.assert_array_equal(offsets, -offsets.transpose(1, 0, 2))


def test_joint_realtime_availability_uses_only_completed_power_and_wind():
    power = np.full((20, 2), 20.)
    wind = np.full_like(power, 5.)
    wind[8, 1] = np.nan
    capacity = np.array([100., 120.])
    curves = [np.full(len(WIND_CENTERS), 40.), np.zeros(len(WIND_CENTERS))]

    def inputs():
        return ultra_joint.joint_issue_inputs(power, np.array([8, 9]), [1, 2], capacity,
                                              physical={"nacelle": wind}, standardize_physical=lambda x: x,
                                              power_curves=curves)[0][..., -2:]

    expected = [[[.5, 1.], [1.2, 1.]], [[.5, 1.], [0., 0.]]]
    np.testing.assert_equal(inputs(), expected)
    power[9:], wind[9:] = 10000., 24.
    np.testing.assert_equal(inputs(), expected)


def test_joint_wind_training_scales_and_fits_only_current_window(monkeypatch):
    from windpower.fleet.experiment_training import _expanding_schedule

    doc = json.loads(Path("configs/experiments/v5_us_01b_physics_power_synth.json").read_text())
    config = parse_experiment_config(json.dumps(doc).encode())
    window = _expanding_schedule(config, config.windows.validation_end_exclusive)[1]
    length = window.prediction.stop
    wind = np.broadcast_to((np.arange(length) % 17 + 1.)[:, None], (length, 10)).copy()
    power = wind * 100.
    wind[153] = np.nan
    wind[window.training.stop:] = 60.
    weather = np.zeros((length, 24, 1))
    horizons = np.arange(1, 25)
    monkeypatch.delenv("WINDPOWER_TORCH_PYTHON", raising=False)

    def worker(arrays, settings):
        assert settings["wind_aux_weight"] == .25
        assert arrays["power_curves"].shape == (10, len(WIND_CENTERS))
        assert arrays["power_curves"].max() == 1700.
        assert (arrays["wind_mean"] < 18.).all()
        assert np.isnan(arrays["wind_labels"]).any()
        np.testing.assert_allclose(np.nanmean(arrays["wind_labels"], axis=(0, 2)), 0., atol=1e-5)
        np.testing.assert_allclose(np.nanstd(arrays["wind_labels"], axis=(0, 2), dtype=np.float64), 1., atol=1e-6)
        return np.zeros((len(arrays["future_wind"]), 10, 24)), {}

    monkeypatch.setattr(ultra_joint, "train_joint_rolling", worker)
    ultra_joint._joint_window(config, power, weather, window, horizons, physical={"nacelle": wind})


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


def test_joint_early_stopping_keeps_one_day_gap_and_fit_only_scaling(monkeypatch):
    from windpower.fleet.experiment_training import _static_schedule

    doc = json.loads(Path("configs/experiments/v3_us_01a_joint_gx_hard_route.json").read_text())
    doc["data"]["windows"].update(train_start="2025-01-01", train_end_exclusive="2025-01-07",
                                  validation_start="2025-01-08", validation_end_exclusive="2025-01-10",
                                  test_start="2025-01-10", test_end_exclusive="2025-01-11")
    doc["model"]["early_stopping"] = {"rounds": 2, "inner_validation_days": 2}
    doc["model"]["params"]["fleet_l1_weight"] = .5
    config = parse_experiment_config(json.dumps(doc).encode())
    window, = _static_schedule(config, config.windows.validation_end_exclusive)
    assert window.inner_validation.start - window.training.stop == STEPS_PER_DAY
    power = np.full((9 * STEPS_PER_DAY, 2), 100.)
    weather = np.zeros((len(power), 2, 1))
    power[window.training.stop:] = 300.
    weather[window.training.stop:] = 20.
    monkeypatch.delenv("WINDPOWER_TORCH_PYTHON", raising=False)

    def worker(arrays, settings):
        assert settings["early_stopping_rounds"] == 2 and settings["fleet_l1_weight"] == .5
        np.testing.assert_array_equal(arrays["capacity"], [100., 100.])
        assert arrays["fleet_capacity"] == 200.
        assert arrays["target_days"].max() == 2
        np.testing.assert_array_equal(np.unique(arrays["inner_target_days"]), [4, 5])
        assert (arrays["inner_wind"][..., 0] == 20).all()
        assert (arrays["train_wind"][..., 0] == 0).all()
        return np.zeros((len(arrays["future_wind"]), 2, 2)), {}

    monkeypatch.setattr(ultra_joint, "train_joint_rolling", worker)
    _, _, _, record = ultra_joint._joint_window(config, power, weather, window, np.array([1, 2]))
    assert record["inner_validation_stop_exclusive"] <= record["first_prediction_issue_index"]
    doc["model"]["early_stopping"]["inner_validation_days"] = 6
    with pytest.raises(ValueError, match="fit period"):
        parse_experiment_config(json.dumps(doc).encode())

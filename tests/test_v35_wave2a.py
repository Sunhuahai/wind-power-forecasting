from datetime import date
from importlib.util import find_spec
import json
import os
from pathlib import Path
from subprocess import run
import sys

import numpy as np
import pytest

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet import ultra_joint
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.experiment_training import FitWindow
from windpower.fleet.temporal_weighting import temporal_sample_weight, validate_temporal_weighting

CONFIG_DIR = Path("configs/experiments")
MAIN = {"tau_fast_days": 60, "tau_slow_days": 365, "season_sigma_days": 30,
        "season_beta": 1.0, "floor_mix": 0.10}


@pytest.fixture
def torch_python():
    python = os.environ.get("WINDPOWER_TORCH_PYTHON")
    if python:
        return python
    if find_spec("torch") is None:
        pytest.skip("Set WINDPOWER_TORCH_PYTHON to run CPU PyTorch tests")
    return sys.executable


def test_fast_weight_default_preserves_v34_and_pure_season_switch():
    origin = date(2024, 1, 1)
    cutoff = 400
    days = np.array([35, 220, 390])
    legacy = temporal_sample_weight(days, cutoff, origin, MAIN)
    explicit = temporal_sample_weight(days, cutoff, origin, MAIN | {"fast_weight": 1.0})
    np.testing.assert_array_equal(legacy, explicit)
    validate_temporal_weighting(MAIN | {"fast_weight": 0.0})
    with pytest.raises(ValueError, match="fast_weight"):
        validate_temporal_weighting(MAIN | {"fast_weight": -0.1})
    with pytest.raises(ValueError, match="fast_weight"):
        validate_temporal_weighting(MAIN | {"fast_weight": True})
    with pytest.raises(ValueError, match="raw weights"):
        temporal_sample_weight(days, cutoff, origin,
                               MAIN | {"fast_weight": 0.0, "season_beta": 0.0})

    pure_season = temporal_sample_weight(
        days, cutoff, origin, MAIN | {"fast_weight": 0.0, "season_beta": 1.0})
    assert pure_season.mean() == pytest.approx(1.0)
    # Same-phase one year before the cutoff dominates the opposite season.
    assert pure_season[0] > pure_season[1]


def test_v35_configs_register_requested_seasonal_weighting():
    expected = {
        "v35_d1_01_laf_seasonal_kernel": (MAIN, "v33_d1_02_laf_analogue_blend", True),
        "v35_d1_02a_recency_only": (
            {"tau_fast_days": 60, "tau_slow_days": 365, "season_sigma_days": 30,
             "season_beta": 0.0, "fast_weight": 1.0, "floor_mix": 0.1},
            "v32_d1_02_aifs12z_18z_both", True),
        "v35_d1_02b_season_only": (
            {"tau_fast_days": 60, "tau_slow_days": 365, "season_sigma_days": 30,
             "season_beta": 1.0, "fast_weight": 0.0, "floor_mix": 0.1},
            "v32_d1_02_aifs12z_18z_both", True),
        "v35_med_01_d4_seasonal_kernel": (MAIN, "v33_med_01_d4_oof_weights", True),
        "v35_us_01_seasonal_kernel": (MAIN, "v7_us_01_ifs_spatial_3x3_rolling", False),
    }
    for name, (settings, base, has_member) in expected.items():
        cfg = parse_experiment_config((CONFIG_DIR / f"{name}.json").read_bytes()).document
        assert cfg["model"]["temporal_sample_weighting"] == settings
        if has_member:
            assert cfg["model"]["ensemble"]["members"][0]["temporal_sample_weighting"] == settings
        base_doc = json.loads((CONFIG_DIR / f"{base}.json").read_text())
        cfg.pop("experiment_id")
        base_doc.pop("experiment_id")
        assert cfg["model"]["temporal_sample_weighting"] == settings
        cfg["model"].pop("temporal_sample_weighting")
        if has_member:
            cfg["model"]["ensemble"]["members"][0].pop("temporal_sample_weighting")
        assert cfg == base_doc


def test_ultra_temporal_weighting_is_causal_and_default_off(monkeypatch):
    source = json.loads((CONFIG_DIR / "v35_us_01_seasonal_kernel.json").read_text())
    default = json.loads((CONFIG_DIR / "v7_us_01_ifs_spatial_3x3_rolling.json").read_text())
    window = FitWindow(slice(STEPS_PER_DAY, 4 * STEPS_PER_DAY), None,
                       slice(5 * STEPS_PER_DAY, 6 * STEPS_PER_DAY))
    horizons = np.array([1, 2])
    length = 6 * STEPS_PER_DAY
    power = np.full((length, 10), 100.)
    weather = np.zeros((length, 24, 1))
    captured = []

    def worker(arrays, settings):
        captured.append(arrays)
        return np.zeros((len(arrays["future_wind"]), 10, len(horizons))), {}

    monkeypatch.delenv("WINDPOWER_TORCH_PYTHON", raising=False)
    monkeypatch.setattr(ultra_joint, "train_joint_rolling", worker)
    config = parse_experiment_config(json.dumps(source).encode())
    ultra_joint._joint_window(config, power, weather, window, horizons)
    arrays = captured[-1]
    cutoff = (window.training.stop - 1) // STEPS_PER_DAY
    expected = temporal_sample_weight(arrays["target_days"], cutoff, config.windows.train_start,
                                      config.document["model"]["temporal_sample_weighting"])
    assert arrays["train_temporal_weight"].shape == arrays["target_days"].shape
    np.testing.assert_allclose(arrays["train_temporal_weight"], expected, rtol=1e-6)

    # Future labels after the registered training window cannot change the weights.
    changed = power.copy()
    changed[window.training.stop:] = 9000.
    ultra_joint._joint_window(config, changed, weather, window, horizons)
    np.testing.assert_array_equal(captured[-1]["train_temporal_weight"], arrays["train_temporal_weight"])

    off_config = parse_experiment_config(json.dumps(default).encode())
    ultra_joint._joint_window(off_config, power, weather, window, horizons)
    assert "train_temporal_weight" not in captured[-1]

    # Ultra temporal weighting is registered only for the joint rolling network.
    source["model"]["type"] = "rolling_tree"
    with pytest.raises((ValueError, KeyError)):
        parse_experiment_config(json.dumps(source).encode())


def test_joint_rolling_loss_temporal_weights_default_and_weighting(torch_python):
    module_path = Path("src/windpower/fleet/joint_rolling_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import torch

m = runpy.run_path(sys.argv[1])
loss = m["rolling_gx_loss"]
cap = torch.tensor([100., 200.])
prediction = torch.tensor([[[80., 75.], [110., 160.]], [[70., 90.], [120., 150.]]],
                          requires_grad=True)
labels = torch.tensor([[[50., 60.], [100., 140.]], [[60., 70.], [110., 130.]]])
days = torch.tensor([[0, 0], [1, 1]])
base = loss(prediction, labels, days, cap, 300., fleet_l1_weight=1.)
explicit = loss(prediction, labels, days, cap, 300., fleet_l1_weight=1.,
                temporal_weights=None)
assert torch.equal(base, explicit)
weights = torch.tensor([[1., 3.], [2., 1.]])
weighted = loss(prediction, labels, days, cap, 300., fleet_l1_weight=1.,
                temporal_weights=weights)
assert torch.isfinite(weighted) and not torch.equal(weighted, base)
weighted.backward()
assert torch.isfinite(prediction.grad).all()

labels_missing = labels.clone()
labels_missing[0, 0, 0] = float("nan")
masked = loss(prediction, labels_missing, days, cap, 300., fleet_l1_weight=1.,
              temporal_weights=weights)
assert torch.isfinite(masked)
weighted_health = loss(prediction, labels, days, cap, 300., fleet_l1_weight=1.,
                       health_weights=torch.ones_like(labels),
                       fleet_health_weights=torch.ones_like(days, dtype=labels.dtype),
                       temporal_weights=weights)
assert torch.isfinite(weighted_health)
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr

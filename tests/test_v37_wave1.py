import json
from importlib.util import find_spec
import os
from pathlib import Path
from subprocess import run
import sys

import numpy as np
import pytest

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet import experiment_training
from windpower.fleet.data import scada_status_abnormal_mask
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.experiment_training import FeaturePanel, FitWindow
from windpower.fleet.models import LightGBMFleetModel

CONFIG_DIR = Path("configs/experiments")
BASE = CONFIG_DIR / "v35_d1_02b_season_only.json"


@pytest.fixture
def torch_python():
    python = os.environ.get("WINDPOWER_TORCH_PYTHON")
    if python:
        return python
    if find_spec("torch") is None:
        pytest.skip("Set WINDPOWER_TORCH_PYTHON to run CPU PyTorch tests")
    return sys.executable


def _lightgbm_settings(**extra):
    return {
        "n_estimators": 30, "learning_rate": .1, "num_leaves": 8,
        "min_child_samples": 10, "reg_lambda": 1., "random_state": 7,
        "n_jobs": 1, "verbosity": -1,
    } | extra


def test_hurdle_gx_two_stage_range_default_off_and_degenerate_fallback():
    rng = np.random.default_rng(11)
    n, capacity = 600, 1000.
    features = np.column_stack((rng.uniform(0., 12., n), rng.uniform(0., 24., n)))
    active = features[:, 0] > 5.
    power = np.where(active, rng.uniform(.05, 1., n) * capacity,
                     rng.uniform(0., .01, n) * capacity)
    settings = _lightgbm_settings()
    baseline = LightGBMFleetModel(settings, capacity_kw=capacity).fit(features, power)
    explicit = LightGBMFleetModel(settings, capacity_kw=capacity, hurdle_active_threshold_ratio=None).fit(features, power)
    np.testing.assert_array_equal(baseline.predict(features), explicit.predict(features))

    model = LightGBMFleetModel(settings, capacity_kw=capacity, hurdle_active_threshold_ratio=.02)
    with pytest.raises(ValueError, match="hurdle_active_threshold_ratio"):
        LightGBMFleetModel(settings, capacity_kw=capacity, hurdle_active_threshold_ratio=1.)
    temporal = np.linspace(.5, 1.5, n)
    model.fit(features, power, temporal_weight=temporal)
    assert model.hurdle_used_ and model.classifier_booster_ is not None
    assert 0. < model.hurdle_positive_share_ < 1.
    prediction = model.predict(features)
    assert prediction.shape == (n,)
    assert np.isfinite(prediction).all()
    assert prediction.min() >= 0. and prediction.max() <= capacity

    # All-positive and all-zero labels fall back safely to the single-stage regressor.
    for labels in (np.full(n, .5 * capacity), np.full(n, .01 * capacity)):
        fallback = LightGBMFleetModel(settings, capacity_kw=capacity,
                                      hurdle_active_threshold_ratio=.02).fit(features, labels)
        assert not fallback.hurdle_used_ and fallback.classifier_booster_ is None
        output = fallback.predict(features)
        assert np.isfinite(output).all() and output.min() >= 0. and output.max() <= capacity
    # Tiny positive fold also falls back instead of fitting an unstable binary stage.
    mixed = power.copy()
    mixed[:] = .01 * capacity
    mixed[0] = .5 * capacity
    tiny = LightGBMFleetModel(settings, capacity_kw=capacity,
                              hurdle_active_threshold_ratio=.02).fit(features, mixed)
    assert not tiny.hurdle_used_


def test_scada_status_mask_rules_and_missing_columns_are_safe():
    observations = np.array([
        [[0., 0., 1., 8.]],  # normal
        [[.1, 0., 1., 8.]],  # fault
        [[0., .2, 1., 8.]],  # maintenance
        [[0., 0., 0., 8.]],  # high wind but not generating
        [[0., 0., 0., 4.9]],  # low wind idle is normal
        [[np.nan, np.nan, np.nan, np.nan]],  # missing status is normal
    ])
    np.testing.assert_array_equal(
        scada_status_abnormal_mask(observations),
        np.array([[False], [True], [True], [True], [False], [False]]),
    )
    # Synthetic panels that expose only active power (missing status columns) stay normal.
    assert not scada_status_abnormal_mask(np.zeros((4, 3, 1))).any()
    assert not scada_status_abnormal_mask(np.zeros((2, 2, 2))).any()


def _status_panel(n=24):
    base = np.column_stack((np.arange(n, dtype=float), np.zeros(n)))
    history = np.empty((0, 0))
    eligible = np.ones(n, dtype=bool)
    power = np.full(n, 500.)
    return base, history, eligible, power


def test_scada_status_downweight_only_affects_training_weights(monkeypatch):
    base, history, eligible, power = _status_panel()
    status = np.zeros(len(power), dtype=bool)
    status[[2, 5, 15]] = True  # positions 15 lies in the prediction slice
    panel = FeaturePanel(base, history, 0, eligible, power, status_abnormal=status)
    window = FitWindow(slice(0, 10), None, slice(15, 20))
    settings = json.loads(BASE.read_text())["model"]
    settings = {key: value for key, value in settings.items()
                if key not in {"ensemble", "temporal_sample_weighting"}}
    settings["scada_status_downweight"] = .25
    seen = {}

    class Capture:
        downweighted_points_ = 3

        def predict(self, features):
            return np.full(len(features), 1.)

    def fake_fit(settings, capacity, train, inner, *, profile=None, multiplier=None,
                 sample_weight=None, validation_sample_weight=None, temporal_weight=None,
                 validation_temporal_weight=None, feature_names=None):
        seen.update(multiplier=multiplier, labels=train[1], train_features=train[0])
        return Capture()

    monkeypatch.setattr(experiment_training, "_fit_model", fake_fit)
    model, size, profile = experiment_training._fit_turbine_window(settings, panel, window, None)
    assert size == 10 and profile is None
    assert seen["multiplier"].shape == (10,)
    expected = np.ones(10)
    expected[[2, 5]] = .25
    np.testing.assert_array_equal(seen["multiplier"], expected)
    assert model.scada_status_downweighted_points_ == 2
    assert model.scada_status_training_points_ == 10

    # Status bits never enter any feature matrix or feature names.
    config = json.loads(BASE.read_text())
    days = 2
    power_curve = np.full((days * STEPS_PER_DAY, 2), 300.)
    weather = np.column_stack((np.full(days * 24, 6.), np.full(days * 24, 180.)))
    mask = np.zeros((days * STEPS_PER_DAY, 2), dtype=bool)
    mask[10, 0] = True
    plain = experiment_training._day_ahead_panel(power_curve[:, 0], weather, config)
    flagged = experiment_training._day_ahead_panel(
        power_curve[:, 0], weather, config, status_abnormal=mask[:, 0])
    positions = np.arange(days * STEPS_PER_DAY)
    np.testing.assert_array_equal(flagged.at(positions, None), plain.at(positions, None))
    assert flagged.feature_names == plain.feature_names
    assert not any("status" in name for name in flagged.feature_names)


def test_scada_status_downweight_default_off_is_bitwise_equivalent(monkeypatch):
    base, history, eligible, power = _status_panel()
    panel = FeaturePanel(base, history, 0, eligible, power)
    window = FitWindow(slice(0, 16), None, slice(16, 24))
    raw = json.loads(BASE.read_text())["model"]
    raw = {key: value for key, value in raw.items() if key != "ensemble"}
    raw["params"]["n_estimators"] = 8
    raw["params"]["min_child_samples"] = 2
    raw["temporal_sample_weighting"] = None
    raw["training_cleaning"] = None
    raw.pop("hurdle_active_threshold_ratio", None)
    without = {key: value for key, value in raw.items() if key != "scada_status_downweight"}
    first = experiment_training._fit_turbine_window(without, panel, window, None)[0]
    with_null = raw | {"scada_status_downweight": None}
    second = experiment_training._fit_turbine_window(with_null, panel, window, None)[0]
    np.testing.assert_array_equal(first.predict(panel.at(np.arange(24), None)),
                                  second.predict(panel.at(np.arange(24), None)))


def test_v37_configs_are_single_variable_and_schema_guarded():
    base = json.loads(BASE.read_text())
    hurdle = parse_experiment_config((CONFIG_DIR / "v37_d1_01_hurdle_gx_lgbm.json").read_bytes()).document
    assert hurdle["model"]["hurdle_active_threshold_ratio"] == .02
    expected = json.loads(json.dumps(base))
    expected["experiment_id"] = "v37_d1_01_hurdle_gx_lgbm"
    expected["model"]["hurdle_active_threshold_ratio"] = .02
    assert hurdle == expected

    status = parse_experiment_config((CONFIG_DIR / "v37_d1_02_scada_status_clean.json").read_bytes()).document
    assert status["model"]["scada_status_downweight"] == .25
    assert status["model"]["ensemble"]["members"][0]["scada_status_downweight"] == .25
    expected = json.loads(json.dumps(base))
    expected["experiment_id"] = "v37_d1_02_scada_status_clean"
    expected["model"]["scada_status_downweight"] = .25
    expected["model"]["ensemble"]["members"][0]["scada_status_downweight"] = .25
    assert status == expected

    cross = parse_experiment_config((CONFIG_DIR / "v37_d1_03_timexer_cross_attn.json").read_bytes()).document
    assert cross["model"]["ensemble"]["members"][0]["params"]["exogenous_cross_attention"] is True
    expected = json.loads(json.dumps(base))
    expected["experiment_id"] = "v37_d1_03_timexer_cross_attn"
    expected["model"]["ensemble"]["members"][0]["params"]["exogenous_cross_attention"] = True
    assert cross == expected

    invalid = json.loads(json.dumps(base))
    invalid["model"]["hurdle_active_threshold_ratio"] = 0.
    with pytest.raises(ValueError, match="hurdle_active_threshold_ratio"):
        parse_experiment_config(json.dumps(invalid).encode())
    invalid = json.loads(json.dumps(base))
    invalid["model"]["scada_status_downweight"] = 1.5
    with pytest.raises(ValueError, match="scada_status_downweight"):
        parse_experiment_config(json.dumps(invalid).encode())
    plain = json.loads((CONFIG_DIR / "d1_gfs18z_lgbm_baseline.json").read_text())
    invalid = json.loads(json.dumps(plain))
    invalid["model"]["type"] = "weighted_curve"
    invalid["model"]["weight_mode"] = "guangxi_inverse_denominator_squared"
    invalid["model"]["params"] = {"curve_quantile_knots": 4, "curve_degree": 2, "ridge_alpha": 1.}
    invalid["model"]["scada_status_downweight"] = .25
    with pytest.raises(ValueError, match="SCADA status downweight"):
        parse_experiment_config(json.dumps(invalid).encode())
    invalid = json.loads(json.dumps(plain))
    invalid["model"]["scope"] = "pooled"
    invalid["model"]["hurdle_active_threshold_ratio"] = .02
    with pytest.raises(ValueError, match="Hurdle GX"):
        parse_experiment_config(json.dumps(invalid).encode())
    invalid = json.loads((CONFIG_DIR / "v36_d1_01_tide_only.json").read_text())
    invalid["model"]["params"]["exogenous_cross_attention"] = True
    with pytest.raises(ValueError):
        parse_experiment_config(json.dumps(invalid).encode())


def test_exogenous_cross_attention_zero_gate_equivalence_and_gradients(torch_python):
    module_path = Path("src/windpower/fleet/transformer_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import torch

torch.set_num_threads(1)
module = runpy.run_path(sys.argv[1])
settings = dict(d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.)
torch.manual_seed(31)
baseline = module["build_transformer"](8, 3, settings).eval()
torch.manual_seed(31)
network = module["build_transformer"](8, 3, settings | {"exogenous_cross_attention": True}).eval()
missing = network.load_state_dict(baseline.state_dict(), strict=False)
assert not missing.unexpected_keys and missing.missing_keys
assert all(key.startswith(("exogenous_query_norm.", "exogenous_key_norm.",
                           "exogenous_cross.", "exogenous_norm.", "exogenous_gate"))
           for key in missing.missing_keys)
assert network.exogenous_gate.shape == (1,)
assert float(network.exogenous_gate) == 0.
extra = sum(p.numel() for p in network.parameters()) - sum(p.numel() for p in baseline.parameters())
assert 15_000 <= extra <= 18_000, extra
weather = torch.randn(2, 36, 8)
padding = torch.zeros(2, 36, dtype=torch.bool)
padding[0, 12] = True
history = torch.randn(2, 24, 3, 12)
capacity = torch.tensor([100., 120., 80.])
base_out = baseline(weather, padding, history, capacity)
out = network(weather, padding, history, capacity)
assert out.shape == base_out.shape and torch.isfinite(out).all()
assert (out - base_out).abs().max().item() == 0.
with torch.no_grad():
    network.exogenous_gate.fill_(0.1)
out_active = network(weather, padding, history, capacity)
assert torch.isfinite(out_active).all()
assert (out_active - base_out).abs().max().item() > 0.
out_active.mean().backward()
assert network.exogenous_gate.grad is not None and torch.isfinite(network.exogenous_gate.grad).all()
for name, parameter in network.named_parameters():
    assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
assert network.exogenous_cross.in_proj_weight.grad.abs().max().item() > 0.
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr

from datetime import date, datetime, time
from hashlib import sha256
import json
import os
from pathlib import Path
from subprocess import run
import sys

import numpy as np
import pytest

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet import experiment, experiment_training
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.experiment_training import DayAheadForecast, FitWindow, _fit_day_transformer
from windpower.fleet.features import day_context_padding, day_transformer_history, day_transformer_weather
from windpower.fleet.models import DayTideModel, DayTransformerModel, TransformerTraining

CONFIG_DIR = Path("configs/experiments")
SEASON = {"tau_fast_days": 60, "tau_slow_days": 365, "season_sigma_days": 30,
          "season_beta": 1.0, "fast_weight": 0.0, "floor_mix": 0.1}
TIDE_PARAMS = dict(temporal_width=8, hidden_dim=64, decoder_hidden=16, temporal_hidden=32,
                   turbine_dim=16, dropout=.2, history_width=12)


@pytest.fixture
def torch_python():
    python = os.environ.get("WINDPOWER_TORCH_PYTHON")
    if python:
        return python
    from importlib.util import find_spec
    if find_spec("torch") is None:
        pytest.skip("Set WINDPOWER_TORCH_PYTHON to run CPU PyTorch tests")
    return sys.executable


def test_tide_forward_shape_parameter_budget_and_missing_inputs(torch_python):
    module_path = Path("src/windpower/fleet/tide_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import torch

torch.set_num_threads(1)
module = runpy.run_path(sys.argv[1])
network = module["build_tide"](92, 10, dict(temporal_width=8, hidden_dim=64, decoder_hidden=16,
                                            temporal_hidden=32, turbine_dim=16, dropout=.2,
                                            history_width=12))
torch.manual_seed(7)
parameters = sum(p.numel() for p in network.parameters())
assert 20_000 <= parameters <= 120_000, parameters
assert 40_000 <= parameters <= 80_000, parameters
network.eval()
weather = torch.randn(2, 36, 92)
weather[0, :6] = float("nan")
weather[:, 35] = float("nan")
padding = torch.zeros(2, 36, dtype=torch.bool)
padding[:, 35] = True
history = torch.randn(2, 24, 10, 12)
history[0, 0] = float("nan")
capacity = torch.arange(100., 110.)
out = network(weather, padding, history, capacity)
assert out.shape == (2, 10, 144)
assert torch.isfinite(out).all() and (out >= 0).all() and (out <= capacity[:, None]).all()
# Padding hours cannot leak through the issued-weather projection.
changed = weather.clone()
changed[:, 35] = 1.e6
torch.testing.assert_close(network(changed, padding, history, capacity), out)
out.sum().backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in network.parameters())
quantiles = dict(temporal_width=8, hidden_dim=32, decoder_hidden=8, temporal_hidden=16,
                 turbine_dim=8, dropout=0., history_width=12, quantiles=[.25, .5, .75])
qnet = module["build_tide"](16, 2, quantiles).eval()
qout = qnet(torch.randn(2, 36, 16), torch.zeros(2, 36, dtype=torch.bool),
            torch.zeros(2, 24, 2, 12), torch.tensor([100., 120.]))
assert qout.shape == (2, 2, 144, 3) and (qout.diff(dim=-1) >= 0).all()
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_day_tide_worker_early_stopping_and_seed_reuse(torch_python, monkeypatch):
    monkeypatch.setenv("WINDPOWER_TORCH_PYTHON", torch_python)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    params = {**TIDE_PARAMS, "device": "cuda", "epochs": 1, "batch_size": 2, "patience": 1,
              "seeds": [21], "inner_fraction": .2, "learning_rate": 1e-3, "weight_decay": .01,
              "max_grad_norm": 1., "beta": .5, "gamma": .15, "smooth_beta": .1}
    rng = np.random.default_rng(7)
    weather = rng.normal(size=(5, 36, 12))
    weather[:, :6] = np.nan
    history = rng.normal(size=(5, 24, 2, 6))
    history[:, 0] = np.nan
    power = rng.uniform(0, 100, size=(5, 2, STEPS_PER_DAY))
    power[0, 0, :-1] = np.nan
    dates = np.arange(5)
    selection = TransformerTraining(dates[:2], np.full(2, 100.), 200.,
                                    np.ones_like(power[:2]), np.ones_like(power[:2, 0]))
    refit = TransformerTraining(dates[:3], np.full(2, 100.), 200.,
                                np.ones_like(power[:3]), np.ones_like(power[:3, 0]))
    model = DayTideModel(params)
    args = (weather, ~np.isfinite(weather[:, :, 0]), history, power, refit, dates[3:])
    estimates, runtime = model.fit_predict(*args, selection=selection, inner=dates[2:3])
    assert runtime["architecture"] == "tide_d1"
    assert runtime["requested_device"] == "cuda" and runtime["device"] == "cpu"
    assert 20_000 <= runtime["parameters"] <= 120_000
    assert runtime["seeds"][0]["best_epoch"] == 1
    assert estimates.shape == (2, 2, STEPS_PER_DAY)
    assert np.isfinite(estimates).all() and (estimates >= 0).all() and (estimates <= 100).all()
    repeated, reused = model.fit_predict(*args, selection=None, inner=None, early_stop=runtime["seeds"])
    assert reused["early_stopping_reused"] is True
    np.testing.assert_array_equal(estimates, repeated)


def test_day_tide_configs_registration_and_schema_guards():
    base = json.loads((CONFIG_DIR / "v35_d1_02b_season_only.json").read_text())
    single = parse_experiment_config((CONFIG_DIR / "v36_d1_01_tide_only.json").read_bytes()).document
    ensemble = parse_experiment_config((CONFIG_DIR / "v36_d1_02_ensemble_lgbm_trans_tide.json").read_bytes()).document
    medium = parse_experiment_config((CONFIG_DIR / "v36_med_01_d4_season_only.json").read_bytes()).document
    assert single["model"]["type"] == "day_tide" and single["model"]["scope"] == "joint_fleet"
    assert single["model"]["drop_operational_12z"] is True
    assert single["model"]["temporal_sample_weighting"] == SEASON
    assert single["data"] == base["data"] and single["features"] == base["features"]
    assert single["retrain_mode"] == "expanding" and single["retrain_schedule"] == base["retrain_schedule"]

    assert ensemble["model"]["type"] == "lightgbm"
    assert [member["type"] for member in ensemble["model"]["ensemble"]["members"]] == [
        "day_transformer", "day_tide"]
    assert ensemble["model"]["ensemble"]["min_member_weight"] == .10
    tide = ensemble["model"]["ensemble"]["members"][1]
    assert tide["drop_operational_12z"] is True and tide["temporal_sample_weighting"] == SEASON
    assert tide["params"] == single["model"]["params"]

    assert medium["task"] == "medium_term"
    assert medium["model"]["temporal_sample_weighting"] == SEASON
    assert medium["model"]["ensemble"]["members"][0]["temporal_sample_weighting"] == SEASON

    invalid = json.loads((CONFIG_DIR / "v36_d1_01_tide_only.json").read_text())
    invalid["model"]["params"]["unknown_width"] = 3
    with pytest.raises(ValueError):
        parse_experiment_config(json.dumps(invalid).encode())
    invalid = json.loads((CONFIG_DIR / "v36_d1_01_tide_only.json").read_text())
    invalid["model"]["params"].pop("hidden_dim")
    with pytest.raises(ValueError):
        parse_experiment_config(json.dumps(invalid).encode())
    invalid = json.loads((CONFIG_DIR / "v36_d1_01_tide_only.json").read_text())
    invalid["model"]["scope"] = "per_turbine"
    with pytest.raises(ValueError):
        parse_experiment_config(json.dumps(invalid).encode())
    invalid = json.loads((CONFIG_DIR / "v36_d1_01_tide_only.json").read_text())
    invalid["model"]["temporal_sample_weighting"]["fast_weight"] = -1.
    with pytest.raises(ValueError, match="fast_weight"):
        parse_experiment_config(json.dumps(invalid).encode())


def test_day_tide_selected_by_fit_day_transformer(monkeypatch):
    config = parse_experiment_config((CONFIG_DIR / "v36_d1_01_tide_only.json").read_bytes())
    called = []

    def fake_fit(self, weather, padding, history, power, refit, prediction, **kwargs):
        called.append(self.settings.get("temporal_width"))
        return (np.zeros((len(prediction), power.shape[1], STEPS_PER_DAY), dtype=np.float32),
                {"parameters": 123, "seeds": []})

    monkeypatch.setattr(DayTideModel, "fit_predict", fake_fit)
    monkeypatch.setattr(DayTransformerModel, "fit_predict",
                        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("transformer used")))
    days = 6
    power = np.full((days * STEPS_PER_DAY, 10), 100.)
    weather = np.full((days * 24, 2), [5., 180.])
    context = np.zeros((days, 36, 10))
    spatial = np.zeros((days, 36, 6))
    window = FitWindow(slice(0, 4 * STEPS_PER_DAY), None, slice(4 * STEPS_PER_DAY, 6 * STEPS_PER_DAY))
    result = _fit_day_transformer(config, power, weather, context, (window,), 1, None, spatial)
    assert called == [8]
    assert result.fits[0]["tide_parameters"] == 123
    assert "sequence_runtime" in result.fits[0]


def test_three_member_ensemble_end_to_end_synthetic(monkeypatch, tmp_path):
    raw = json.loads((CONFIG_DIR / "v36_d1_02_ensemble_lgbm_trans_tide.json").read_text())
    raw["data"]["turbines"] = ["F01", "F02"]
    raw["data"]["windows"].update(
        train_start="2025-01-01", train_end_exclusive="2025-01-13",
        validation_start="2025-01-14", validation_end_exclusive="2025-01-18",
        test_start="2025-01-18", test_end_exclusive="2025-01-20",
    )
    raw["model"]["params"].update(n_estimators=4, min_child_samples=8)
    raw["model"]["ensemble"].update(block_days=2, folds=2)
    transformer = raw["model"]["ensemble"]["members"][0]
    transformer["params"].update(d_model=16, nhead=2, num_layers=1, dim_feedforward=32, epochs=1,
                                 seeds=[1], patience=1, device="cpu")
    tide = raw["model"]["ensemble"]["members"][1]
    tide["params"].update(hidden_dim=16, decoder_hidden=8, temporal_hidden=16, turbine_dim=8,
                          epochs=1, seeds=[1], patience=1, device="cpu")
    raw["evaluation"]["bootstrap"]["replicates"] = 50
    config_path = tmp_path / "ensemble.json"
    config_path.write_text(json.dumps(raw), encoding="utf-8")

    start = date(2025, 1, 1)
    validation_end = date(2025, 1, 18)
    days = (validation_end - start).days
    points = np.arange(days * STEPS_PER_DAY, dtype=float)
    power = 400. + 120. * np.sin(points[:, None] / 17. + np.arange(2)[None, :] * .2)
    weather = np.column_stack((5. + np.arange(days * 24) % 7, np.full(days * 24, 180.)))
    context = np.full((days, 36, 10), 4.)
    spatial = np.full((days, 36, 6), 2.)
    # Full IFS layout for two turbines: 12 base + 9 operational 12Z + 3 local wind.
    ensemble_weather = np.full((days, 36, 24), 3.)
    observed = np.full((days * STEPS_PER_DAY, 2), 7.)

    def load_day_ahead(data, left, right, **kwargs):
        assert (left, right) == (datetime(2025, 1, 1), datetime(2025, 1, 18))
        return power, weather, "weather", None, context, spatial, ensemble_weather, {}, observed

    def fake_transformer_fit(self, weather_inputs, padding, history, raw_power, refit, prediction, **kwargs):
        assert weather_inputs.shape[-1] in {46, 49}
        return (np.full((len(prediction), 2, STEPS_PER_DAY), 300., dtype=np.float32),
                {"parameters": 100, "architecture": "day_transformer", "seeds": []})

    def fake_tide_fit(self, weather_inputs, padding, history, raw_power, refit, prediction, **kwargs):
        assert weather_inputs.shape[-1] in {46, 49}
        return (np.full((len(prediction), 2, STEPS_PER_DAY), 500., dtype=np.float32),
                {"parameters": 200, "architecture": "tide_d1", "seeds": []})

    monkeypatch.setattr(experiment, "_load_day_ahead", load_day_ahead)
    monkeypatch.setattr(experiment, "site_wind_schedule", lambda cfg, schedule: ())
    monkeypatch.setattr(DayTransformerModel, "fit_predict", fake_transformer_fit)
    monkeypatch.setattr(DayTideModel, "fit_predict", fake_tide_fit)
    directory = experiment.run_experiment(config_path, tmp_path / "run")
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["scored_splits"] == ["validation"]
    assert manifest["test_unlocked"] is False
    assert manifest["official_site_accuracy"] is None
    calibration = manifest["fits"][0]["ensemble_calibration"]
    assert calibration["min_member_weight"] == .10
    assert len(calibration["weights"]) == 3
    assert all(weight >= .10 - 1e-12 for weight in calibration["weights"])
    assert abs(sum(calibration["weights"]) - 1.) < 1e-9
    assert [member["type"] for member in calibration["member_oof_fits"]] == [
        "lightgbm", "day_transformer", "day_tide"]
    assert json.loads((directory / "metrics.json").read_text())["validation"]["fleet_sum"]["mean_daily_accuracy"]

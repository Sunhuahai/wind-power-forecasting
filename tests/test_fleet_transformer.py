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
from windpower.fleet.data import DAY, HOUR, day_times, gfs_context_grid
from windpower.fleet.experiment_products import route_rolling_forecast
from windpower.fleet.experiment_training import FitWindow, _transformer_folds
from windpower.fleet.features import cycle_evolution, day_context_padding, day_transformer_history, day_transformer_weather
from windpower.fleet.models import DayTransformerModel, TransformerTraining, fit_rolling_transformer

CONFIG = Path("configs/experiments/w4_04_gx_transformer.json")


def test_context_uses_one_run_and_masks_unavailable_boundary_hours():
    target = date(2025, 1, 1)
    issued, midnight, cutoff = day_times(target, 18)
    stop = date(2025, 1, 2)
    records = [
        (target, issued, midnight, cutoff, 22, "grib", "etag", 3., 4., 0., 3., 7.),
        (target, issued, midnight + 29 * HOUR, cutoff, 51, "grib", "etag", 5., 12., 0., 4., 9.),
        (target, issued, midnight + HOUR, cutoff + HOUR, 23, "grib", "etag", 3., 4., 0., 3., 7.),
    ]
    context = gfs_context_grid(records, target, stop, 18)
    assert context.shape == (1, 36, 5)
    assert np.isnan(context[0, :6]).all() and np.isnan(context[0, 7]).all()
    assert context[0, -1, 0] == 5.
    channels = day_transformer_weather(context, target)
    np.testing.assert_allclose(channels[0, 6], [3., 4., 5., 0., 3., 3., 7., 2., 0., 1., 0., 1.])
    assert np.isfinite(channels[0, [0, 35], -4:]).all()
    with pytest.raises(ValueError, match="Invalid issue"):
        wrong_run = (target, issued + HOUR, *records[0][2:])
        gfs_context_grid([wrong_run], target, stop, 18)
    with pytest.raises(ValueError, match="Invalid issue"):
        late_issue = (target, cutoff + HOUR, midnight, cutoff + 2 * HOUR, *records[0][4:])
        gfs_context_grid([late_issue], target, stop, 18)


def test_scada_cutoff_and_chronological_inner_fold():
    day = STEPS_PER_DAY
    power = np.arange(4 * day * 10, dtype=float).reshape(-1, 10)
    original = day_transformer_history(power)
    changed = np.copy(power)
    changed[day + 53:] = -1e6
    np.testing.assert_array_equal(day_transformer_history(changed)[2], original[2])
    assert np.isnan(original[:2]).all()
    short_lag = day_transformer_history(power, lag_steps=day)
    assert np.isfinite(short_lag[2, 8, :, 4]).all()
    assert np.isnan(short_lag[2, 8, :, 5]).all()
    outer = FitWindow(slice(0, 20 * day), None, slice(21 * day, 25 * day))
    train, inner = _transformer_folds(outer, 1, .15, 20)
    assert (train, inner) == (slice(0, 16), slice(17, 20))
    expanded = FitWindow(slice(0, 50 * day), None, slice(51 * day, 55 * day))
    assert _transformer_folds(expanded, 1, .15, 20) == (train, inner)


def test_dual_context_fills_only_visible_prefix_and_preserves_true_cycle_difference():
    target = date(2025, 1, 1)
    issued12, midnight, cutoff = day_times(target, 12)
    issued18, _, _ = day_times(target, 18)
    stop = target + DAY
    older = gfs_context_grid([
        (target, issued12, midnight - 6 * HOUR, cutoff, 22, "g", "e", 3., 4., 0., 3., None),
        (target, issued12, midnight, cutoff, 28, "g", "e", 3., 4., 0., 3., 7.),
        (target, issued12, midnight - 5 * HOUR, cutoff + HOUR, 23, "g", "e", 3., 4., 0., 3., 7.),
    ], target, stop, 12)
    newer = gfs_context_grid([
        (target, issued18, midnight, cutoff, 22, "g", "e", 6., 8., 0., 6., 8.),
    ], target, stop, 18)
    raw = np.concatenate((newer, older), axis=-1)
    padding = day_context_padding(raw)
    assert not padding[0, 0] and padding[0, 1] and not padding[0, 6]
    inputs = day_transformer_weather(raw, target)
    assert inputs[0, 0, 2] == 5. and np.isnan(inputs[0, 0, -8:]).all()
    assert cycle_evolution(raw)[0, 6, 10] == 5.
    assert np.isnan(inputs[0, 0, 6])


def test_medium_context_uses_registered_origin_and_structural_interpolation():
    origin = date(2025, 1, 1)
    issued, midnight, cutoff = day_times(origin, 18)
    target = origin + 5 * DAY
    context = gfs_context_grid([
        (origin, issued, midnight + 119 * HOUR, cutoff, 141, "g", "e", 2., 4., 0., 3., 7.),
        (origin, issued, midnight + 122 * HOUR, cutoff, 144, "g", "e", 8., 4., 0., 3., 7.),
    ], target, target + DAY, 18, lead_day=6)
    np.testing.assert_allclose(context[0, 5:9, 0], [2., 4., 6., 8.])
    assert np.isnan(context[0, 9, 0])


def test_persistence_route_switches_after_30_minutes_only():
    values = np.arange(48).reshape(2, 24).astype(float)
    latest = np.array([100., 200.])
    result = route_rolling_forecast(values, latest, 30)
    np.testing.assert_array_equal(result[:, :3], np.broadcast_to(latest[:, None], (2, 3)))
    np.testing.assert_array_equal(result[:, 3:], values[:, 3:])


@pytest.fixture
def torch_python():
    python = os.environ.get("WINDPOWER_TORCH_PYTHON")
    if python:
        return python
    if find_spec("torch") is None:
        pytest.skip("Set WINDPOWER_TORCH_PYTHON to run CPU PyTorch tests")
    return sys.executable


def test_cpu_gradients_and_masked_multitask_loss(torch_python):
    module_path = Path("src/windpower/fleet/transformer_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import torch
from math import sqrt

module = runpy.run_path(sys.argv[1])
network = module["build_transformer"](24, 10, {
    "d_model": 64, "nhead": 4, "num_layers": 2, "dim_feedforward": 256, "dropout": .2,
})
torch.set_num_threads(1)
weather = torch.zeros(2, 36, 24)
padding = torch.ones(2, 36, dtype=torch.bool)
padding[0, 6:30] = False
history = torch.zeros(2, 24, 10, 12)
capacity = torch.arange(100., 110.)
prediction = network(weather, padding, history, capacity)
assert prediction.shape == (2, 10, 144)
assert (prediction >= 0).all() and (prediction <= capacity[:, None]).all()
power = torch.full_like(prediction, 30.)
power[0, 0, :-1] = float("nan")
power[1] = float("nan")
loss = module["multitask_loss"]
score = loss(prediction, power, capacity, capacity.sum(), torch.ones_like(power),
             torch.ones_like(power[:, 0]), .5, .15, .1)
score.backward()
assert torch.isfinite(score)
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in network.parameters())
assert 100_000 <= sum(p.numel() for p in network.parameters()) <= 300_000

p = torch.tensor([[[30., 0.], [90., 70.]]], requires_grad=True)
y = torch.tensor([[[10., float("nan")], [50., 50.]]])
w = torch.tensor([[[.25, 1.], [1., 1.]]])
f = torch.tensor([[.5, 1.]])
s = loss(p, y, torch.tensor([100., 200.]), torch.tensor(250.), w, f, .5, .15, .1)
expected = sqrt(.5 + 1e-8) + .5 * (sqrt(.25 + 1e-8) + sqrt(.4 + 1e-8)) / 2 + .15 * (.15 + .15 + .05) / 3
assert abs(float(s.detach()) - expected) < 1e-6
s.backward()
assert torch.isfinite(p.grad).all() and p.grad[0, 0, 1] == 0
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_cpu_bridge_trains_and_predicts_with_missing_inputs(torch_python, monkeypatch):
    monkeypatch.setenv("WINDPOWER_TORCH_PYTHON", torch_python)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    params = json.loads(CONFIG.read_text())["model"]["params"]
    params.update(epochs=1, seeds=[21], batch_size=2)
    rng = np.random.default_rng(7)
    weather = rng.normal(size=(5, 36, 12))
    weather[:, :6] = np.nan
    history = rng.normal(size=(5, 24, 10, 6))
    history[:, 0] = np.nan
    power = rng.uniform(0, 100, size=(5, 10, 144))
    power[0, 0, :-1] = np.nan
    dates = np.arange(5)
    selection = TransformerTraining(dates[:2], np.full(10, 100.), 1_000.,
                                    np.ones_like(power[:2]), np.ones_like(power[:2, 0]))
    refit = TransformerTraining(dates[:3], np.full(10, 100.), 1_000.,
                                np.ones_like(power[:3]), np.ones_like(power[:3, 0]))
    model = DayTransformerModel(params)
    args = (weather, ~np.isfinite(weather[:, :, 0]), history, power, refit, dates[3:])
    estimates, runtime = model.fit_predict(*args, selection=selection, inner=dates[2:3])
    assert runtime["requested_device"] == "cuda" and runtime["device"] == "cpu"
    assert runtime["seeds"][0]["best_epoch"] == 1
    assert estimates.shape == (2, 10, 144)
    assert np.isfinite(estimates).all() and (estimates >= 0).all() and (estimates <= 100).all()
    repeated, reused = model.fit_predict(*args, selection=None, inner=None, early_stop=runtime["seeds"])
    assert reused["early_stopping_reused"] is True
    np.testing.assert_array_equal(estimates, repeated)


def test_rolling_transformer_cpu_worker_predicts_all_24_leads(torch_python, monkeypatch):
    monkeypatch.setenv("WINDPOWER_TORCH_PYTHON", torch_python)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    rng = np.random.default_rng(33)
    history = rng.uniform(0, 300, size=(6, 5))
    history[::2, 1] = np.nan
    labels = rng.uniform(0, 300, size=(6, 24))
    labels[0, 3:] = np.nan
    settings = dict(device="cuda", d_model=8, nhead=2, num_layers=1, dim_feedforward=16, dropout=0.1,
                    epochs=1, batch_size=3, learning_rate=0.001, random_state=13)
    result, runtime = fit_rolling_transformer(settings, history, labels, history[:2], 300.)
    assert runtime["device"] == "cpu"
    assert result.shape == (2, 24) and np.isfinite(result).all()

def test_cpu_cross_attention_excludes_missing_memory_tokens(torch_python):
    module_path = Path("src/windpower/fleet/transformer_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import torch

torch.set_num_threads(1)
module = runpy.run_path(sys.argv[1])
settings = dict(d_model=16, nhead=4, num_layers=1, dim_feedforward=32, dropout=0., memory_hours=72)
model = module["build_transformer"](12, 10, settings, memory_width=60).eval()
weather = torch.zeros(2, 36, 12)
padding = torch.zeros(2, 36, dtype=torch.bool)
history = torch.zeros(2, 24, 10, 12)
capacity = torch.full((10,), 100.)
memory = torch.randn(2, 72, 60)
mask = torch.ones(2, 72, dtype=torch.bool)
mask[1, -6:] = False
prediction = model(weather, padding, history, capacity, memory, mask)
replaced = model(weather, padding, history, capacity, memory.masked_fill(mask[..., None], 1.e6), mask)
assert prediction.shape == (2, 10, 144)
torch.testing.assert_close(prediction, replaced)
prediction.mean().backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_quantile_head_pinball_mask_and_closed_form_gx(torch_python):
    module_path = Path("src/windpower/fleet/transformer_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import torch

module = runpy.run_path(sys.argv[1])
torch.set_num_threads(1)
cap = torch.tensor([100.])
samples = torch.tensor([[[[0., 20., 100.]]]])
numerator, denominator = module["gx_bayes_terms"](samples, cap)
torch.testing.assert_close(numerator / denominator, torch.full((1, 1, 1), 600. / 51.))
scored = torch.tensor([[[[25., 75.], [30., 70.]]]], requires_grad=True)
labels = torch.tensor([[[50., float("nan")]]])
loss = module["quantile_pinball"](scored, labels, cap, torch.ones_like(labels), torch.tensor([.25,.75]))
torch.testing.assert_close(loss, torch.tensor(.0625))
loss.backward()
assert (scored.grad[0,0,1] == 0).all()
settings = dict(d_model=16, nhead=4, num_layers=1, dim_feedforward=32, dropout=0., quantiles=[.25,.5,.75])
net = module["build_transformer"](8, 2, settings)
predicted = net(torch.zeros(2, 36, 8), torch.zeros(2, 36, dtype=torch.bool),
                torch.zeros(2, 24, 2, 12), torch.tensor([100., 120.]))
assert predicted.shape == (2, 2, 144, 3)
assert (predicted.diff(dim=-1) >= 0).all()
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_pass_surrogate_matches_threshold_and_has_no_partial_day_gradient(torch_python):
    module_path = Path("src/windpower/fleet/transformer_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import torch

module = runpy.run_path(sys.argv[1])
label = torch.tensor([[[20., 20.]], [[20., float("nan")]]])
forecast = torch.tensor([[[28., 28.]], [[40., 20.]]], requires_grad=True)
loss = module["borderline_pass_loss"](forecast, label, torch.tensor(100.), 15.)
torch.testing.assert_close(loss, torch.tensor(.5))
loss.backward()
assert forecast.grad[0].min() > 0
assert (forecast.grad[1] == 0).all()
all_incomplete = module["borderline_pass_loss"](forecast[1:], label[1:], torch.tensor(100.), 15.)
assert all_incomplete == 0
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_joint_rolling_gx_objective_and_missing_labels_on_cpu(torch_python):
    module_path = Path("src/windpower/fleet/joint_rolling_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import torch

m = runpy.run_path(sys.argv[1])
cap = torch.tensor([100.,100.])
prediction = torch.full((3,2,2), 30., requires_grad=True)
labels = torch.full_like(prediction, 20.)
labels[2,0,1] = float("nan")
target_days = torch.tensor([[0,0], [0,1], [1,1]])
score = m["rolling_gx_loss"](prediction, labels, target_days, cap, 200.)
torch.testing.assert_close(score, torch.tensor(.5075))
explicit = m["rolling_gx_loss"](prediction, labels, target_days, cap, 200.,
                                individual_l1_weight=.15, fleet_l1_weight=0.)
assert torch.equal(score, explicit)
anchored = m["rolling_gx_loss"](prediction, labels, target_days, cap, 200.,
                                individual_l1_weight=0., fleet_l1_weight=.5)
torch.testing.assert_close(anchored, torch.tensor(.525))
anchor_grad, = torch.autograd.grad(anchored, prediction)
assert (anchor_grad[2,:,1] == 0).all()
assert (anchor_grad[0] > 0).all()
score.backward()
assert torch.isfinite(prediction.grad).all() and prediction.grad[2,0,1] == 0
network = m["build_joint_network"](6, 6, 10, 24, 16)
shape = network(torch.zeros(2,10,6), torch.zeros(2,2), torch.zeros(2,24,6),
                torch.zeros(2,10), torch.ones(10))
assert shape.shape == (2,10,24) and ((shape>=0) & (shape<=1)).all()
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_joint_temporal_weather_and_bounded_heads_on_cpu(torch_python):
    module_path = Path("src/windpower/fleet/joint_rolling_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import torch

build = runpy.run_path(sys.argv[1])["build_joint_network"]
torch.manual_seed(42)
history, clock = torch.zeros(2, 10, 4), torch.zeros(2, 2)
weather = torch.zeros(2, 24, 3)
changed = weather.clone()
changed[:, 8] = 5.
capacity = torch.arange(1.,11.)
latest = torch.zeros(2, 10)
plain = build(4,3,10,24,8)
torch.testing.assert_close(plain(history,clock,weather,latest,capacity)[...,7],
                           plain(history,clock,changed,latest,capacity)[...,7], rtol=0, atol=0)
conv = build(4,3,10,24,8, weather_temporal_conv=True)
assert not torch.equal(conv(history,clock,weather,latest,capacity)[...,7],
                       conv(history,clock,changed,latest,capacity)[...,7])
attn = build(4,3,10,24,8, fleet_attention=True, bounded_residual_head=True)
captured = []
attn.fleet_attention.register_forward_pre_hook(lambda _, tensors: captured.append(tensors[0].detach()))
result = attn(history, clock, weather, latest, capacity)
attn(history, clock, weather + 3, latest, capacity)
assert captured[0].shape == (2, 10, 8) and not torch.equal(*captured)
assert result.shape == (2, 10, 24) and ((0 <= result) & (result <= capacity[:, None])).all()
result.sum().backward()
assert torch.isfinite(attn.fleet_attention.in_proj_weight.grad).all()
with torch.no_grad():
    for param in attn.head.parameters(): param.zero_()
    latest = capacity.expand(2, 10).clone() / 2
    torch.testing.assert_close(attn(history, clock, weather, latest, capacity),
                               latest[...,None].expand_as(result), rtol=0, atol=0)
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_joint_physical_curve_interpolation_and_masked_wind_gradients(torch_python):
    module_path = Path("src/windpower/fleet/joint_rolling_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import torch

m = runpy.run_path(sys.argv[1])
physics = dict(power_curves=torch.tensor([[20., 40., 80.]]), wind_mean=torch.tensor([.5]),
               wind_scale=torch.ones(1), curve_start=torch.tensor(.25), curve_inv_step=torch.tensor(2.))
net = m['build_joint_network'](4, 1, 1, 2, 8, wind_auxiliary=True, physics=physics, bounded_residual_head=True)
with torch.no_grad():
    for head in (net.head, net.wind_head, net.availability_head):
        for param in head.parameters():
            param.zero_()
inputs = (torch.tensor([[[0., 0., .5, 1.]]]), torch.zeros(1, 2), torch.zeros(1, 2, 1),
          torch.zeros(1, 1), torch.tensor([100.]))
power, wind = net(*inputs)
torch.testing.assert_close(power, torch.full((1, 1, 2), 15.))
power.sum().backward(retain_graph=True)
torch.testing.assert_close(net.wind_head.bias.grad, torch.tensor([40.]))
assert net.availability_head.bias.grad.item() > 0.
assert dict(net.named_buffers())['power_curves'].grad is None
labels = torch.tensor([[[.05, float('nan')]]])
loss = m['future_wind_loss'](wind, labels)
torch.testing.assert_close(loss, torch.tensor(.0125))
gradient, = torch.autograd.grad(loss, wind)
torch.testing.assert_close(gradient, torch.tensor([[[-.5, 0.]]]))
net.eval()
torch.testing.assert_close(net(*inputs), power)
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_joint_advection_projects_offsets_and_starts_with_zero_attention_output(torch_python):
    module_path = Path("src/windpower/fleet/joint_rolling_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import torch

m = runpy.run_path(sys.argv[1])
relative = torch.tensor([[[0., 0.], [-2., 0.]], [[2., 0.], [0., 0.]]])
wind = torch.tensor([[1., 0.], [0., 1.]])
edges = m['project_advection'](wind, relative)
torch.testing.assert_close(edges[:, 1, 0], torch.tensor([[2., 0., 2.], [0., -2., 2.]]))
net = m['build_joint_network'](4, 1, 2, 3, 8, advection_graph=True)
history = torch.arange(16.).reshape(1, 2, 8)[:, :, :4].expand(2, -1, -1)
args = history, torch.zeros(2, 2), torch.zeros(2, 3, 1), torch.ones(2, 2) / 2, torch.ones(2)
estimate = net(*args, edges)
assert torch.count_nonzero(net.fleet_attention.out_proj.weight) == 0
torch.testing.assert_close(estimate[0], estimate[1], rtol=0, atol=0)
estimate[0].sum().backward()
assert net.fleet_attention.out_proj.weight.grad.abs().sum() > 0
with torch.no_grad():
    net.fleet_attention.out_proj.weight.copy_(torch.eye(8))
assert not torch.equal(*net(*args, edges))
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_joint_dropout_zero_matches_default_and_only_randomizes_training(torch_python):
    module_path = Path("src/windpower/fleet/joint_rolling_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import torch

build = runpy.run_path(sys.argv[1])["build_joint_network"]
torch.manual_seed(7)
plain = build(4, 3, 10, 24, 16)
zero = build(4, 3, 10, 24, 16, dropout=0.)
assert list(plain.state_dict()) == list(zero.state_dict())
args = (torch.randn(2, 10, 4), torch.zeros(2, 2), torch.randn(2, 24, 3),
        torch.ones(2, 10) * 10, torch.ones(10) * 100)
drop = build(4, 3, 10, 24, 16, dropout=.5)
drop.eval()
torch.testing.assert_close(drop(*args), drop(*args), rtol=0, atol=0)
drop.train()
assert not torch.equal(drop(*args), drop(*args))
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_joint_rolling_early_stopping_restores_the_best_epoch_on_cpu(torch_python):
    module_path = Path("src/windpower/fleet/joint_rolling_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import numpy as np
import torch

m = runpy.run_path(sys.argv[1])
train = m["train_joint_rolling"]
arrays = {
    "issue_days": np.array([0, 1, 2]),
    "target_days": np.array([[0,0], [1,1], [2,2]]),
    "labels": np.full((3, 2, 2), 40., dtype=np.float32),
    "capacity": np.full(2, 100., dtype=np.float32),
    "fleet_capacity": np.float32(200.),
    "inner_target_days": np.array([[4,4], [5,5]]),
    "inner_labels": np.full((2, 2, 2), 45., dtype=np.float32),
}
for part, length in (("train", 3), ("inner", 2), ("future", 2)):
    arrays.update({
        f"{part}_history": np.zeros((length, 2, 4), dtype=np.float32),
        f"{part}_clock": np.zeros((length, 2), dtype=np.float32),
        f"{part}_wind": np.zeros((length, 2, 3), dtype=np.float32),
        f"{part}_latest": np.full((length, 2), 20., dtype=np.float32),
    })
scores = iter([.3, .1, .2, .4])
def loss(estimate, labels, *args, **kwargs):
    if torch.is_grad_enabled():
        return (estimate - labels).square().mean()
    return torch.tensor(next(scores))

train.__globals__["rolling_gx_loss"] = loss
settings = dict(device="cpu", hidden_size=8, random_state=321, learning_rate=.003, batch_days=2)
stopped, record = train(arrays, settings | {"epochs": 8, "early_stopping_rounds": 2})
reference, _ = train(arrays, settings | {"epochs": 2})
assert record["best_epoch"] == 2 and record["epochs_run"] == 4
np.testing.assert_array_equal(stopped, reference)
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_joint_rolling_cosine_and_seed_average_on_cpu(torch_python):
    module_path = Path("src/windpower/fleet/joint_rolling_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import numpy as np

train = runpy.run_path(sys.argv[1])["train_joint_rolling"]
arrays = {
    "issue_days": np.array([0, 1]),
    "target_days": np.array([[0, 0], [1, 1]]),
    "labels": np.full((2, 2, 2), 40., dtype=np.float32),
    "capacity": np.full(2, 100., dtype=np.float32),
    "fleet_capacity": np.float32(200.),
}
for part in ("train","future"):
    arrays[f"{part}_history"] = np.zeros((2, 2, 4), dtype=np.float32)
    arrays[f"{part}_clock"] = np.zeros((2, 2), dtype=np.float32)
    arrays[f"{part}_wind"] = np.zeros((2, 2, 3), dtype=np.float32)
    arrays[f"{part}_latest"] = np.full((2, 2), 20., dtype=np.float32)
settings = dict(device="cpu", hidden_size=8, random_state=321, learning_rate=.003, batch_days=2, epochs=3)
old, _ = train(arrays, settings)
explicit, _ = train(arrays, settings | {"cosine_lr": False, "seeds": [321]})
np.testing.assert_array_equal(old, explicit)
other, _ = train(arrays, settings | {"random_state": 322})
group, runtime = train(arrays, settings | {"seeds": [321, 322]})
np.testing.assert_array_equal(group, np.mean([old, other], axis=0, dtype=np.float64).astype(old.dtype))
assert [m["seed"] for m in runtime["seed_fits"]] == [321, 322]
adjusted, runtime = train(arrays, settings | {"cosine_lr": True})
np.testing.assert_allclose(runtime["epoch_learning_rates"], [.003, .00225, .00075])
assert not np.array_equal(adjusted, old)
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_joint_rolling_health_weights_only_change_the_training_anchors(torch_python):
    module_path = Path("src/windpower/fleet/joint_rolling_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import numpy as np
import torch
from torch.nn import functional as F

m = runpy.run_path(sys.argv[1])
loss = m["rolling_gx_loss"]
cap = torch.tensor([100., 200.])
predicted = torch.tensor([[[80., 75.], [110., 160.]]], requires_grad=True)
actual = torch.tensor([[[50., 60.], [100., 140.]]])
days = torch.tensor([[0, 0]])
health = torch.tensor([[[.2, 1.], [1., .5]]])
fleet_health = (health * cap[..., None]).sum(dim=1) / cap.sum()
pure_gx = loss(predicted, actual, days, cap, 300., individual_l1_weight=0.)
expected_individual = F.smooth_l1_loss(predicted / cap[:, None], actual / cap[:, None],
                                      beta=.1, reduction="none")
expected_fleet = F.smooth_l1_loss(predicted.sum(1) / 300., actual.sum(1) / 300.,
                                 beta=.1, reduction="none")
expected = (pure_gx + .15 * (health * expected_individual).sum() / (health.sum() + 1e-8)
            + (fleet_health * expected_fleet).sum() / (fleet_health.sum() + 1e-8))
weighted = loss(predicted, actual, days, cap, 300., fleet_l1_weight=1.,
                health_weights=health, fleet_health_weights=fleet_health)
torch.testing.assert_close(weighted, expected)
weighted.backward()
assert torch.isfinite(predicted.grad).all()
for labels in (actual.clone(), torch.full_like(actual, float('nan'))):
    labels[0, 0, 0] = float('nan')
    masked = loss(predicted, labels, days, cap, 300., fleet_l1_weight=1.,
                  health_weights=health, fleet_health_weights=fleet_health)
    assert torch.isfinite(masked)

settings = dict(device="cpu", hidden_size=8, random_state=321, learning_rate=.003,
                batch_days=2, epochs=2, fleet_l1_weight=1.)
arrays = {
    "issue_days": np.array([0, 1]),
    "target_days": np.array([[0, 0], [1, 1]]),
    "labels": np.full((2, 2, 2), 40., dtype=np.float32),
    "capacity": np.array([100., 200.], dtype=np.float32),
    "fleet_capacity": np.float32(300.),
}
for part in ("train", "future"):
    arrays.update({
        f"{part}_history": np.zeros((2, 2, 4), dtype=np.float32),
        f"{part}_clock": np.zeros((2, 2), dtype=np.float32),
        f"{part}_wind": np.zeros((2, 2, 3), dtype=np.float32),
        f"{part}_latest": np.full((2, 2), 20., dtype=np.float32),
    })
train = m["train_joint_rolling"]
reference, _ = train(arrays, settings)
disabled, _ = train(arrays | {
    "train_health": np.broadcast_to(health.numpy(), (2, 2, 2)).copy(),
    "train_fleet_health": np.broadcast_to(fleet_health.numpy(), (2, 2)).copy(),
}, settings | {"curtailment_gating_enabled": False})
np.testing.assert_array_equal(disabled, reference)
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_pointwise_bypass_is_zero_initialized_and_time_isolated(torch_python):
    module_path = Path("src/windpower/fleet/transformer_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import torch

torch.set_num_threads(1)
module = runpy.run_path(sys.argv[1])
settings = dict(d_model=16, nhead=4, num_layers=1, dim_feedforward=32, dropout=0.)
torch.manual_seed(17)
baseline = module["build_transformer"](8, 3, settings).eval()
torch.manual_seed(17)
network = module["build_transformer"](8, 3, settings, bypass_width=3).eval()
missing = network.load_state_dict(baseline.state_dict(), strict=False)
assert not missing.unexpected_keys and missing.missing_keys
assert all(key.startswith("bypass.") for key in missing.missing_keys)
weather = torch.randn(2, 36, 8)
padding = torch.zeros(2, 36, dtype=torch.bool)
history = torch.randn(2, 24, 3, 12)
capacity = torch.tensor([100., 120., 80.])
bypass = torch.randn(2, 24, 3)
mask = torch.ones(2, 24, 3, dtype=torch.bool)
base_out = baseline(weather, padding, history, capacity)
out = network(weather, padding, history, capacity, bypass=bypass, bypass_mask=mask)
assert (out - base_out).abs().max().item() == 0
with torch.no_grad():
    network.bypass[-1].weight.fill_(0.1)
    network.bypass[-1].bias.fill_(0.05)
out_valid = network(weather, padding, history, capacity, bypass=bypass, bypass_mask=mask)
changed = bypass.clone()
changed[0, 5] += 5.
out_changed = network(weather, padding, history, capacity, bypass=changed, bypass_mask=mask)
delta = (out_changed - out_valid).reshape(2, 3, 24, 6)
assert delta[0, :, 5].abs().max().item() > 0
hours = torch.ones(24, dtype=torch.bool)
hours[5] = False
assert delta[0, :, hours].abs().max().item() == 0
assert delta[1].abs().max().item() == 0
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_pointwise_bypass_masks_missing_hours_and_requires_inputs(torch_python):
    module_path = Path("src/windpower/fleet/transformer_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import torch

torch.set_num_threads(1)
module = runpy.run_path(sys.argv[1])
settings = dict(d_model=16, nhead=4, num_layers=1, dim_feedforward=32, dropout=0.)
torch.manual_seed(23)
baseline = module["build_transformer"](8, 3, settings).eval()
torch.manual_seed(23)
network = module["build_transformer"](8, 3, settings, bypass_width=3).eval()
network.load_state_dict(baseline.state_dict(), strict=False)
with torch.no_grad():
    network.bypass[-1].weight.fill_(0.2)
    network.bypass[-1].bias.fill_(0.05)
weather = torch.randn(2, 36, 8)
padding = torch.zeros(2, 36, dtype=torch.bool)
history = torch.randn(2, 24, 3, 12)
capacity = torch.tensor([100., 120., 80.])
bypass = torch.randn(2, 24, 3)
mask = torch.ones(2, 24, 3, dtype=torch.bool)
mask[:, 7] = False
out = network(weather, padding, history, capacity, bypass=bypass, bypass_mask=mask)
base_out = baseline(weather, padding, history, capacity)
hour7 = slice(7 * 6, 8 * 6)
base_hour7 = base_out[:, :, hour7]
assert (out[:, :, hour7] - base_hour7).abs().max().item() == 0
assert (out[:, :, :7 * 6] - base_out[:, :, :7 * 6]).abs().max().item() > 0
changed = bypass.clone()
changed[:, 7] = 1.e6
replaced = network(weather, padding, history, capacity, bypass=changed, bypass_mask=mask)
assert (replaced - out).abs().max().item() == 0
bypass.requires_grad_(True)
grad_out = network(weather, padding, history, capacity, bypass=bypass, bypass_mask=mask)
grad_out.mean().backward()
assert bypass.grad is not None and torch.isfinite(bypass.grad).all()
assert (bypass.grad[:, 7] == 0).all()
try:
    network(weather, padding, history, capacity)
except ValueError as error:
    assert "bypass" in str(error)
else:
    raise AssertionError("Expected missing bypass inputs to fail")
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_turbine_wind_film_is_zero_initialized_masked_and_turbine_local(torch_python):
    module_path = Path("src/windpower/fleet/transformer_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import torch

torch.set_num_threads(1)
module = runpy.run_path(sys.argv[1])
settings = dict(d_model=16, nhead=4, num_layers=2, dim_feedforward=32, dropout=0.)
torch.manual_seed(11)
baseline = module["build_transformer"](20, 3, settings).eval()
torch.manual_seed(11)
network = module["build_transformer"](
    20, 3, settings | {"turbine_wind_film": True},
    turbine_channels=(1, 2, 3), raw_weather_channels=10,
).eval()
missing = network.load_state_dict(baseline.state_dict(), strict=False)
assert not missing.unexpected_keys and missing.missing_keys
assert all(key.startswith(("wind_cond.", "film.")) for key in missing.missing_keys)
weather = torch.randn(2, 36, 20)
weather[:, :, 10:] = (torch.rand(2, 36, 10) > .2).float()
padding = torch.zeros(2, 36, dtype=torch.bool)
history = torch.randn(2, 24, 3, 12)
capacity = torch.tensor([100., 120., 80.])
base = baseline(weather, padding, history, capacity)
first = network(weather, padding, history, capacity)
assert (first - base).abs().max().item() == 0

with torch.no_grad():
    network.film.weight.normal_(std=.1)
    network.film.bias.normal_(std=.1)
weather_masked = weather.clone()
weather_masked[:, 6:30, [11, 12, 13]] = 0.
masked_out = network(weather_masked, padding, history, capacity)
base_masked = baseline(weather_masked, padding, history, capacity)
assert (masked_out - base_masked).abs().max().item() == 0

with torch.no_grad():
    network.weather.weight[:, :].zero_()
    network.weather.bias.zero_()
    network.position.zero_()
    network.encoder[0].self_attn.out_proj.weight.zero_()
    network.encoder[0].self_attn.out_proj.bias.zero_()
weather_all = weather.clone()
weather_all[:, :, 10:] = 1.
out = network(weather_all, padding, history, capacity)
changed = weather_all.clone()
changed[:, 6:30, 2] += .5
out_changed = network(changed, padding, history, capacity)
delta = (out_changed - out).reshape(2, 3, 24, 6)
assert delta[:, 1].abs().max().item() > 0
assert delta[:, 0].abs().max().item() == 0 and delta[:, 2].abs().max().item() == 0
try:
    module["build_transformer"](
        20, 3, settings | {"turbine_wind_film": True}, turbine_channels=(1, 2, 3))
except ValueError as error:
    assert "raw weather" in str(error)
else:
    raise AssertionError("Expected missing raw weather channel count to fail")
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_multiscale_conv_is_zero_initialized_and_padding_invariant(torch_python):
    module_path = Path("src/windpower/fleet/transformer_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import torch

torch.set_num_threads(1)
module = runpy.run_path(sys.argv[1])
settings = dict(d_model=16, nhead=4, num_layers=2, dim_feedforward=32, dropout=0.)
torch.manual_seed(23)
baseline = module["build_transformer"](8, 3, settings).eval()
torch.manual_seed(23)
network = module["build_transformer"](8, 3, settings | {"multi_scale_conv": True}).eval()
missing = network.load_state_dict(baseline.state_dict(), strict=False)
assert not missing.unexpected_keys and missing.missing_keys
assert all(key.startswith(("conv_norm.", "conv3.", "conv5.", "conv_gate"))
           for key in missing.missing_keys)
weather = torch.randn(2, 36, 8)
padding = torch.zeros(2, 36, dtype=torch.bool)
padding[:, 35] = True
history = torch.randn(2, 24, 3, 12)
capacity = torch.tensor([100., 120., 80.])
base = baseline(weather, padding, history, capacity)
first = network(weather, padding, history, capacity)
assert (first - base).abs().max().item() == 0
with torch.no_grad():
    network.conv_gate.copy_(torch.tensor([1., -.5]))
out = network(weather, padding, history, capacity)
changed = weather.clone()
changed[:, 35] += 100.
assert (network(changed, padding, history, capacity) - out).abs().max().item() == 0
changed = weather.clone()
changed[:, 5] += 100.
padding2 = padding.clone()
padding2[:, 5] = True
out2 = network(weather, padding2, history, capacity)
assert (network(changed, padding2, history, capacity) - out2).abs().max().item() == 0
assert out.shape == (2, 3, 144) and torch.isfinite(out).all()
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr

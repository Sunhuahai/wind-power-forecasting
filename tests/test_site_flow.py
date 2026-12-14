from importlib.util import find_spec
import os
from pathlib import Path
from subprocess import run
import sys

import numpy as np
import pytest

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet.experiment_training import FitWindow
from windpower.fleet.site_wind import fit_site_wind


@pytest.fixture
def torch_python():
    python = os.environ.get("WINDPOWER_TORCH_PYTHON")
    if python:
        return python
    if find_spec("torch") is None:
        pytest.skip("Set WINDPOWER_TORCH_PYTHON to run CPU PyTorch tests")
    return sys.executable


def test_spline_roundtrip_and_monotone_quantiles(torch_python):
    module_path = Path("src/windpower/fleet/site_flow_network.py").resolve()
    result = run([torch_python, "-c", """
import runpy
import sys
import torch

build = runpy.run_path(sys.argv[1])["build_flow"]
torch.manual_seed(3)
flow = build(6, 16, 6)
context = torch.randn(64, 6)
x = torch.linspace(-6., 6., 97).repeat_interleave(64)
repeated = context.repeat(97, 1)
z, logdet = flow(x, repeated)
assert torch.isfinite(z).all() and torch.isfinite(logdet).all()
recovered = flow.inverse(z, repeated)
torch.testing.assert_close(recovered, x, atol=1e-4, rtol=0)
levels = torch.tensor([-2., -1., 0., 1., 2.])
samples = flow.inverse(levels.repeat_interleave(64).reshape(5, 64).reshape(-1), context.repeat(5, 1))
samples = samples.reshape(5, 64)
assert (samples[1:] > samples[:-1]).all()
""", str(module_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(not os.environ.get("WINDPOWER_TORCH_PYTHON") and find_spec("torch") is None,
                    reason="Set WINDPOWER_TORCH_PYTHON for CPU flow training")
def test_flow_site_wind_quantiles_are_ordered_and_causal():
    rng = np.random.default_rng(5)
    days = 8
    ifs = rng.normal(5., 1., (days, 36, 12))
    observed = rng.uniform(1., 8., (days * STEPS_PER_DAY, 10))
    analogue = ifs[..., :1]
    settings = {"type": "flow", "params": {"device": "cpu", "epochs": 3, "batch_days": 2,
                                           "hidden_size": 16, "learning_rate": 0.003,
                                           "random_state": 1, "bins": 4}}
    fold = FitWindow(slice(0, 5 * STEPS_PER_DAY), None, slice(6 * STEPS_PER_DAY, 8 * STEPS_PER_DAY))

    def predict():
        return fit_site_wind(ifs, analogue, observed, (fold,), settings)

    baseline, logs = predict()
    assert logs[0]["flow"]["parameters"] > 0
    assert baseline.shape == (days, 36, 3)
    assert np.isnan(baseline[:6]).all()
    prediction = baseline[6:]
    assert np.isfinite(prediction).all()
    assert (prediction[..., 0] <= prediction[..., 1]).all() and (prediction[..., 1] <= prediction[..., 2]).all()
    observed[5 * STEPS_PER_DAY:] = 20.
    np.testing.assert_equal(predict()[0][6], baseline[6])
    settings["params"] = {**settings["params"], "per_turbine_deviation": True}
    deviated, _ = predict()
    assert deviated.shape == (days, 36, 13)
    np.testing.assert_allclose(deviated[6:, :, 3:].mean(axis=-1), deviated[6:, :, 1], atol=1e-5)

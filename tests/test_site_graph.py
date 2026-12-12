from datetime import UTC, date, datetime, timedelta
from importlib.util import find_spec
import os

import numpy as np
import pytest

from windpower.fleet import ifs_ens_archive
from windpower.fleet.site_graph_network import graph_inputs
from windpower.fleet.site_wind import fit_site_wind
from windpower.fleet.experiment_training import FitWindow
from windpower.data.scada_grid import STEPS_PER_DAY


def test_upwind_neighbours_and_missing_nodes():
    wind = np.zeros((1, 2, 9, 2))
    wind[0, 0, :, 0] = 3.
    wind[0, 1, :, 1] = 4.
    _, weights = graph_inputs(wind)
    # Centre receives more from west with an eastward flow, south with a northward flow.
    assert weights[0, 0, 4, 3] > weights[0, 0, 4, 5]
    assert weights[0, 1, 4, 7] > weights[0, 1, 4, 1]
    np.testing.assert_allclose(weights.sum(-1), 1., atol=1e-6)
    assert not weights[0, 0, 4, 0]
    wind[0, 0] = np.nan
    nodes, weights = graph_inputs(wind)
    assert np.isfinite(nodes).all() and not weights[0, 0].any()


def test_hourly_graph_interpolation_uses_same_issued_vectors(monkeypatch):
    first = date(2025, 10, 20)
    issued = datetime(2025, 10, 18, tzinfo=UTC)
    rows = [(issued, lead, np.arange(18) + lead) for lead in (39, 42)]
    monkeypatch.setattr(ifs_ens_archive, "context_rows", lambda *a: (rows, "hash"))
    wind, digest = ifs_ens_archive.load_ifs_graph_context("snapshot", (24.75, 109.75), first, first+timedelta(days=1))
    assert digest == "hash" and wind.shape == (1, 36, 9, 2)
    np.testing.assert_allclose(wind[0, 6], (np.arange(18)+40).reshape(9, 2))
    assert np.isnan(wind[0, 9:]).all()


@pytest.mark.skipif(not os.environ.get("WINDPOWER_TORCH_PYTHON") and find_spec("torch") is None,
                    reason="Set WINDPOWER_TORCH_PYTHON for CPU graph training")
def test_graph_fits_only_prior_labels_and_masks_unknown_hours():
    rng = np.random.default_rng(5)
    days = 8
    ifs = rng.normal(5., 1., (days, 36, 12))
    ifs[6, 7, 2] = np.nan
    wind = rng.normal(5., 1., (days, 36, 9, 2))
    observed = rng.uniform(1., 8., (days*STEPS_PER_DAY, 10))
    analogue = ifs[..., :1]
    settings = {"type": "graph", "params": {"device": "cpu", "epochs": 2, "batch_days": 3,
                 "hidden_size": 8, "learning_rate": 0.002, "random_state": 1}}
    fold = FitWindow(slice(0, 5*STEPS_PER_DAY), None, slice(6*STEPS_PER_DAY, 8*STEPS_PER_DAY))
    def predict():
        return fit_site_wind(ifs, analogue, observed, (fold,), settings, wind_grid=wind)
    baseline, logs = predict()
    assert logs[0]["graph"]["parameters"] > 0
    assert np.isnan(baseline[:6]).all() and np.isnan(baseline[6, 7]).all()
    assert np.isfinite(baseline[7]).all()
    observed[5*STEPS_PER_DAY:] = 20.
    wind[7] = 0.
    np.testing.assert_equal(predict()[0][6], baseline[6])

    # With incoming edges disabled, perturbing eight neighbouring nodes cannot
    # affect the result when centre, time and aggregate features stay identical.
    settings["params"]["ablation"] = "centre_only"
    ifs[7] = ifs[6]
    wind[7, :, 4] = wind[6, :, 4]
    control, _ = predict()
    np.testing.assert_allclose(control[6], control[7], equal_nan=True, atol=1e-6)


def test_graph_config_is_explicit_and_closed():
    import json
    from pathlib import Path
    from windpower.fleet.experiment_config import parse_experiment_config

    folder = Path("configs/experiments")
    graph = json.loads((folder / "v13_d1_01_site_graph.json").read_bytes())
    control = json.loads((folder / "v13_d1_02_centre_only.json").read_bytes())
    control["experiment_id"] = graph["experiment_id"]
    settings = control["data"]["ifs_ens"]["site_wind_model"]
    assert settings["params"].pop("ablation") == "centre_only"
    assert control == graph
    parse_experiment_config(json.dumps(control).encode())
    settings["params"]["n_estimators"] = 16
    with pytest.raises(ValueError):
        parse_experiment_config(json.dumps(control).encode())


def test_site_graph_rejects_incomplete_grid_shape():
    from windpower.fleet import site_wind

    wind = np.ones((4, 36, 9, 2))
    weather = np.ones((4, 36, 12))
    analogue = weather[..., :1]
    nacelle = np.full((4 * STEPS_PER_DAY, 10), 4.)
    fold = FitWindow(slice(0, 2*STEPS_PER_DAY), None, slice(3*STEPS_PER_DAY, 4*STEPS_PER_DAY))
    config = {"type": "graph", "params": {"ablation": "centre_only"}}
    with pytest.raises(ValueError, match="3×3"):
        site_wind.fit_site_wind(weather, analogue, nacelle, (fold,), config, wind_grid=wind[:, :, :8])


def test_risk_targets_exclude_future_capacity_and_incomplete_hours():
    from windpower.fleet.site_wind import low_power_targets
    power = np.full((5 * STEPS_PER_DAY, 2), 50.)
    power[:3] = 5.
    power[6, 0] = np.nan
    power[2 * STEPS_PER_DAY:] = 500.
    targets, capacities = low_power_targets(power, [(0, 2, 3, 4), (0, 3, 4, 5)], 5)
    assert capacities == [100., 1000.]
    assert targets[0, 0, 0] == .5 and np.isnan(targets[:, 0, 1]).all()
    assert targets[1, 0, 0] == 1.
    assert np.isnan(targets[0, 2:]).all() and np.isnan(targets[1, 3:]).all()


@pytest.mark.skipif(not os.environ.get("WINDPOWER_TORCH_PYTHON") and find_spec("torch") is None,
                    reason="Set WINDPOWER_TORCH_PYTHON for CPU graph training")
def test_dual_head_ignores_future_power_and_reports_bounded_risk():
    rng = np.random.default_rng(12)
    days = 7
    ifs = rng.uniform(3., 7., (days, 36, 12))
    grid = rng.uniform(1., 5., (days, 36, 9, 2))
    observed = rng.uniform(1., 10., (days * STEPS_PER_DAY, 10))
    power = rng.uniform(0., 3000., observed.shape)
    power[0] = 0.
    fold = FitWindow(slice(0, 5 * STEPS_PER_DAY), None, slice(6 * STEPS_PER_DAY, 7 * STEPS_PER_DAY))
    config = {"type": "graph", "params": {"device": "cpu", "epochs": 1, "batch_days": 3,
              "hidden_size": 8, "learning_rate": 0.002, "random_state": 1, "low_power_risk": True}}

    def predict():
        return fit_site_wind(ifs, ifs[..., :1], observed, (fold,), config, wind_grid=grid, power=power)[0]

    prediction = predict()
    assert prediction.shape == (days, 36, 2) and np.isnan(prediction[:6]).all()
    assert np.all((0 <= prediction[6, :, 1]) & (prediction[6, :, 1] <= 1))
    power[5 * STEPS_PER_DAY:] *= 100
    np.testing.assert_equal(predict(), prediction)

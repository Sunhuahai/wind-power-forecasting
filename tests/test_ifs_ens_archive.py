from datetime import UTC, date, datetime, timedelta
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet import experiment_training
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.gfs_spatial import spatial_wind_features
from windpower.fleet.ifs_ens_archive import context_coverage, ensemble_statistics, ifs_context_grid, ifs_spatial_context_grid


def test_ensemble_statistics_uses_paired_members_and_speed_quantiles():
    u = np.full((3, 51), np.nan)
    v = u.copy()
    u[0] = np.arange(51)
    v[0] = 0.
    u[1, :3] = [3., -3., 100.]
    v[1, :2] = [4., -4.]
    stats, count = ensemble_statistics(u, v)
    np.testing.assert_equal(count, [51, 2, 0])
    np.testing.assert_allclose(stats[0], [25., 0., 25., np.std(np.arange(51)), 5., 45.])
    np.testing.assert_allclose(stats[1], [0., 0., 5., 0., 5., 5.])
    assert np.isnan(stats[2]).all()
    assert np.isnan(ensemble_statistics(u[2:], v[2:])[0]).all()


@pytest.mark.parametrize(("lead_day", "shift", "head"), [(1, 2, 33), (4, 5, 105)])
def test_ifs_context_uses_only_its_registered_00z_and_does_not_bridge_gaps(lead_day, shift, head):
    first = date(2025, 1, 10)
    issued = datetime(2025, 1, 10 - shift, tzinfo=UTC)
    rows = [(issued, head, *([3.] * 6), 51), (issued, head + 3, *([12.] * 6), 51),
            (issued, head + 9, *([99.] * 6), 51), (issued + timedelta(days=1), head, *([42.] * 6), 50)]
    stop = first + timedelta(days=3)
    context = ifs_context_grid(rows, first, stop, lead_day)
    assert context.shape == (3, 36, 6)
    np.testing.assert_equal(context[0, :3, 0], [6., 9., 12.])
    assert np.isnan(context[0, 3:8]).all()
    np.testing.assert_equal(context[0, 8], np.full(6, 99.))
    assert np.isnan(context[1:]).all()
    assert context_coverage(context) == {"expected_days": 3, "complete_days": 0, "days_without_stats": 2,
                                         "expected_hours": 108, "covered_hours": 4, "covered_target_hours": 1}
    with pytest.raises(ValueError, match="Invalid ensemble issue"):
        ifs_context_grid([(issued + timedelta(hours=12), *rows[0][1:])], first, stop, lead_day)


def test_ifs_spatial_interpolates_native_gradients_on_the_registered_d4_issue():
    first = date(2025, 1, 10)
    issued = datetime(2025, 1, 5, tzinfo=UTC)
    tile = np.zeros((3, 3, 2))
    tile[..., 0] = [1., 2., 3.]
    other = -tile
    rows = [(issued, 105, tile.ravel()), (issued, 108, other.ravel())]
    grid = ifs_spatial_context_grid(rows, first, first + timedelta(days=1), 4)
    lo, hi = spatial_wind_features(np.stack([tile, other]))
    np.testing.assert_allclose(grid[0, 0], lo + (hi - lo) / 3.)
    np.testing.assert_allclose(grid[0, 2], hi)
    assert np.isnan(grid[0, 3:]).all()


def test_fusion_adds_the_same_ifs_channels_to_both_members(monkeypatch):
    path = Path("configs/experiments/v5_med_01_d4_ifs_ens.json")
    config = parse_experiment_config(path.read_bytes())
    days = 12
    power = np.full((days * STEPS_PER_DAY, 10), 500.)
    weather = np.ones((days * 24, 2))
    ifs = np.arange(days * 36 * 6, dtype=float).reshape(days, 36, 6)
    ifs[8, 6] = np.nan
    spatial = np.full((days, 36, 6), -99.)
    window = experiment_training.FitWindow(slice(0, 8 * STEPS_PER_DAY), None,
                                            slice(8 * STEPS_PER_DAY, len(power)))
    inputs = []

    def fit_point(settings, panel, window, profile):
        inputs.append(panel)
        return SimpleNamespace(downweighted_points_=0), 1, None

    def predict_point(model, panel, period, identity, output):
        output[period] = 500.

    def fit_sequence(cfg, actual, gfs, raw, schedule, lead, online, extra, *, observed_wind=None):
        assert lead == 4
        np.testing.assert_array_equal(extra[..., :6], spatial)
        np.testing.assert_array_equal(extra[..., 6:], ifs)
        return experiment_training.DayAheadForecast(actual, None, [{}])

    monkeypatch.setattr(experiment_training, "_fit_turbine_window", fit_point)
    monkeypatch.setattr(experiment_training, "_predict_panel", predict_point)
    monkeypatch.setattr(experiment_training, "_fit_day_transformer", fit_sequence)
    experiment_training.fit_day_ahead(config, power, weather, (window,), issue_days_before=4,
                                      spatial_weather=spatial, ifs_weather=ifs)
    for panel in inputs:
        hours = panel.base[:, -6:].reshape(days, 24, 6, 6)
        np.testing.assert_array_equal(hours[:, :, 0], ifs[:, 6:30])
        assert panel.eligible[8 * STEPS_PER_DAY:9 * STEPS_PER_DAY].all()
    assert len(inputs) == 10
    invalid = json.loads(path.read_text())
    invalid["data"]["ifs_ens"]["context_leads"] = [1]
    with pytest.raises(ValueError, match="IFS ENS requires"):
        parse_experiment_config(json.dumps(invalid).encode())

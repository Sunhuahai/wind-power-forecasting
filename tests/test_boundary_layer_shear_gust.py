from copy import deepcopy
from datetime import date
import json
from pathlib import Path

import numpy as np

from windpower.fleet.experiment_training import _day_ahead_panel, _issued_weather_rows
from windpower.fleet.features import boundary_layer_shear_gust, day_transformer_weather


def test_boundary_layer_wind_shear_and_gust_preserve_calm_and_missing():
    u100 = np.array([3., 0., 3., 3.])
    v100 = np.array([4., 0., 4., 4.])
    np.testing.assert_allclose(
        boundary_layer_shear_gust(np.hypot(u100, v100), u100, v100,
                                  np.array([0., 0., np.nan, -3.]), np.array([4., 1., 4., -4.]),
                                  np.array([9., 2., 9., np.nan])),
        [[4., 1., .8, 9., 4.], [1., -1., np.nan, 2., 2.],
         [np.nan, np.nan, np.nan, 9., 4.], [5., 0., -1., np.nan, np.nan]],
    )


def test_day_transformer_adds_two_primary_channels_and_preserves_missing():
    raw = np.broadcast_to([3., 4., 0., 4., 9., 1., 1., 1., 1., np.nan], (1, 36, 10)).copy()
    raw[0, 0, :5] = np.nan  # Only 12Z is available at the first context hour.
    raw[0, 9, 4] = np.nan  # A gust gap leaves the independent veer feature in place.
    first = date(2025, 1, 1)
    original = day_transformer_weather(raw, first)
    expanded = day_transformer_weather(raw, first, pbl=True)
    assert original.tobytes() == day_transformer_weather(raw, first, pbl=False).tobytes()
    assert expanded.shape[-1] == original.shape[-1] + 2
    np.testing.assert_array_equal(np.delete(expanded, [8, 9], axis=-1), original)
    assert np.isnan(expanded[0, 0, 8:10]).all()
    np.testing.assert_allclose(expanded[0, [8, 9], 8:10], [[4., .8], [np.nan, .8]])


def test_optional_boundary_layer_weather_does_not_remove_complete_core_days():
    path = Path("configs/experiments/v6_d1_01_ifs_ens_spatial_3x3.json")
    baseline = json.loads(path.read_text())
    candidate = deepcopy(baseline)
    fields = candidate["data"]["gfs"]["variables"]
    fields.extend(["wind_u_80m", "wind_v_80m", "wind_gust_surface"])
    candidate["features"]["groups"]["boundary_layer_shear_gust"] = True

    weather = np.broadcast_to([5., 270., 3., 0., 8.], (48, 5)).copy()
    weather[3, 2] = np.nan
    weather[4, 4] = np.nan
    weather[41, 0] = np.nan
    power = np.ones(288)
    original = _day_ahead_panel(power, weather[:, :2], baseline)
    expanded = _day_ahead_panel(power, weather, candidate)
    np.testing.assert_array_equal(expanded.eligible, original.eligible)
    np.testing.assert_array_equal(
        expanded.eligible.reshape(2, 144).all(axis=1), [True, False],
    )
    np.testing.assert_array_equal(_issued_weather_rows(weather, fields, pbl=True).reshape(2, 24).all(axis=1),
                                  [True, False])
    np.testing.assert_allclose(expanded.base[0, -5:], [3., 2., 1., 8., 3.])
    np.testing.assert_allclose(expanded.base[18, -5:], [np.nan, np.nan, np.nan, 8., 3.])
    np.testing.assert_allclose(expanded.base[24, -5:], [3., 2., 1., np.nan, np.nan])
    baseline["features"]["groups"]["boundary_layer_shear_gust"] = False
    disabled = _day_ahead_panel(power, weather[:, :2], baseline)
    assert original.base.tobytes() == disabled.base.tobytes()
    assert original.eligible.tobytes() == disabled.eligible.tobytes()

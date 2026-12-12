import numpy as np
import pytest

from windpower.fleet.experiment_training import FitWindow
from windpower.fleet.wind_structure import direction_profile, summarize


def test_direction_controls_for_speed_and_excludes_future_observations():
    uv = np.zeros((15, 24, 2))
    uv[:, ::2, 0] = 1.
    uv[:, 1::2, 0] = -1.
    wind = np.repeat(5. + uv[..., 0].reshape(-1, 1) * np.array([1., -1.]), 6, axis=0)
    fold = FitWindow(slice(0, 3 * 144), None, slice(4 * 144, 15 * 144))
    original = direction_profile(uv, wind, [fold])
    report = summarize(original)
    assert report["rmse_ms"]["speed"] == pytest.approx(1.)
    assert report["rmse_ms"]["speed_uv"] == pytest.approx(0.)
    assert report["uv_minus_speed_ci95_ms"] == pytest.approx([-1., -1.])
    wind[3 * 144:4 * 144] = 10.
    wind[-144:, 0] = 2.
    changed = direction_profile(uv, wind, [fold])
    np.testing.assert_equal(changed[:-1], original[:-1])
    assert changed[-1, 0, 3] > 0
    with pytest.raises(ValueError, match="gap"):
        direction_profile(uv, wind, [FitWindow(slice(0, 4 * 144), None, fold.prediction)])


def test_direction_uses_same_hours_for_every_projection():
    wind = np.full((4 * 144, 2), 5.)
    uv = np.ones((4, 24, 2))
    wind[-1, 1] = np.nan
    uv[-1, 0, 0] = np.nan
    fold = FitWindow(slice(0, 144), None, slice(3 * 144, 4 * 144))
    result = summarize(direction_profile(uv, wind, [fold]))
    assert result["hours"] == 22 and result["uv_minus_speed_ci95_ms"] is None

import numpy as np
import pytest

from windpower.fleet import desktop_models


def test_rolling_examples_align_windows_with_issue_time_and_target():
    power = np.arange(100, dtype=float)
    for horizon in (1, 12, 24):
        x, y = desktop_models.rolling_examples(power, horizon)
        assert x.shape == (100 - 11 - horizon, 12)
        assert y.shape == (100 - 11 - horizon,)
        assert np.array_equal(x[0], power[:12])
        assert y[0] == power[11 + horizon]
        assert np.array_equal(x[-1], power[100 - 12 - horizon:100 - horizon])
        assert y[-1] == power[-1]
        # Future observations never leak into a window that precedes them.
        for row, target in zip(x[:3], y[:3]):
            assert np.array_equal(row, power[int(row[0]):int(row[0]) + 12])
            assert target > row[-1]


def test_rolling_examples_drop_incomplete_windows_and_targets():
    power = np.arange(40, dtype=float)
    power[10] = np.nan
    power[39] = np.nan
    x, y = desktop_models.rolling_examples(power, 1)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    # Windows touching index 10 and the final NaN target are excluded.
    assert all(not (window[0] <= 10 <= window[-1]) for window in x)
    assert len(x) == len(y) > 0


@pytest.mark.parametrize("horizon", [0, 25, -1])
def test_rolling_examples_reject_out_of_range_horizon(horizon):
    with pytest.raises(ValueError, match="24"):
        desktop_models.rolling_examples(np.zeros(40), horizon)


def test_rolling_examples_requires_full_issue_window():
    with pytest.raises(ValueError):
        desktop_models.rolling_examples(np.zeros(11), 1)

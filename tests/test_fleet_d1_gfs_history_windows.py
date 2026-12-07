from datetime import time

import numpy as np

from scripts.run_fleet_d1_gfs_history_windows import daily_power_history, design
from windpower.data.scada_grid import STEPS_PER_DAY


def test_raw_history_is_shared_by_target_day_and_ends_before_issue():
    day = STEPS_PER_DAY
    power = np.arange(14 * day, dtype=np.float32)
    last = 10 * day + 51  # 08:30 on the day before target day 11.
    power[last - 1] = np.nan
    history, covered = daily_power_history(power, 10, time(8, 30))
    assert np.flatnonzero(covered).tolist() == [11, 12, 13]
    np.testing.assert_array_equal(history[11], power[last - 10 * day + 1:last + 1])
    assert np.isnan(history[11, -2])

    base = np.zeros((len(power), 6), dtype=np.float32)
    targets = np.array([11 * day, 12 * day - 1])
    for days in (2, 5, 10):
        features = design(base, history, targets, days)
        assert features.shape == (2, 6 + days * day)
        np.testing.assert_array_equal(features[0, 6:], power[last - days * day + 1:last + 1])
        np.testing.assert_array_equal(features[0], features[1])

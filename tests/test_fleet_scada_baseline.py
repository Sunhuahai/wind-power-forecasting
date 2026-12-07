"""Time grid and split regressions for the fleet validation baseline."""
import io
from datetime import datetime
from zipfile import ZipFile

import numpy as np

from scripts.run_fleet_scada_baseline import _load_grid, _paired_windows
from windpower.data.scada_grid import STEP, STEPS_PER_DAY


def test_archive_grid_keeps_gaps_and_negative_power():
    buf = io.BytesIO()
    start = datetime(2025, 1, 1)
    end = start + 3 * STEP
    with ZipFile(buf, "w") as zipfile:
        zipfile.writestr("turbine.csv", (
            "统计时间,设备名称,平均网侧有功功率(kW)\n"
            "2025-01-01 00:00:00,F01,-8,\n"
            "2025/01/01 00:20,F01,25\n"
        ).encode("gb18030"))
    with ZipFile(buf) as zipfile:
        actual = _load_grid(zipfile, "turbine.csv", "F01", start, end)
    np.testing.assert_equal(actual, [-8, np.nan, 25])


def test_history_and_targets_stay_on_the_correct_side_of_issue_and_boundary():
    split, horizon = STEPS_PER_DAY + 4, 2
    grid = np.arange(split + 5, dtype=float)
    x, y, count = _paired_windows(grid, STEPS_PER_DAY, split, [1, STEPS_PER_DAY], horizon)
    assert count == 2
    np.testing.assert_equal(x[0], [STEPS_PER_DAY - 1, 0])
    np.testing.assert_equal(y[-1], [split - 2, split - 1])

    grid[STEPS_PER_DAY - 1] = np.nan
    _, y, count = _paired_windows(grid, STEPS_PER_DAY, split, [1, STEPS_PER_DAY], horizon)
    assert count == 2 and len(y) == 0

    grid[STEPS_PER_DAY - 1] = 0
    grid[split + 2] = np.nan
    x, y, count = _paired_windows(grid, split, len(grid), [1], horizon)
    assert count == 3 and len(y) == 1
    assert x[0, 0] == split + 1
    np.testing.assert_equal(y[0], [split + 3, split + 4])

import json
from pathlib import Path

import numpy as np

from scripts.run_fleet_d1_multisource import CANDIDATES, fit_common
from windpower.data.scada_grid import STEPS_PER_DAY


def test_one_missing_source_restricts_every_comparator_to_identical_targets():
    step = STEPS_PER_DAY
    wind = np.column_stack((np.linspace(2, 15, 24 * 8), np.linspace(10, 250, 24 * 8)))
    field = np.column_stack((wind, wind))
    field[6 * 24 + 2, 1] = np.nan
    field[4 * 24 + 5, 0] = np.nan
    power = np.linspace(40, 1500, 8 * step)
    curve = json.loads(Path("configs/fleet_day_ahead_curve.json").read_text())
    forecasts, n = fit_common(power, wind, wind, np.column_stack((wind, wind)), field, 5 * step, 6 * step, curve)
    assert n == 3 * step - 6
    assert tuple(forecasts) == CANDIDATES
    for forecast in forecasts.values():
        assert np.flatnonzero(~np.isfinite(forecast)).tolist() == list(range(12, 18))

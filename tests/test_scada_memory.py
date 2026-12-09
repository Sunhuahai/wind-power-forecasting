import json
from pathlib import Path

import numpy as np
import pytest

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.scada_memory import scada_memory


@pytest.mark.parametrize("lead", [1, 4])
def test_scada_memory_includes_0830_but_excludes_later_observations(lead):
    power = np.full((12 * STEPS_PER_DAY, 2), 10.)
    online = np.zeros_like(power)
    weather = np.full(12 * 24, 8.)
    target = 10
    cutoff_stop = (target - lead) * STEPS_PER_DAY + 52
    power[cutoff_stop - 6:cutoff_stop] = 22
    online[cutoff_stop - 6:cutoff_stop] = 1
    expected = scada_memory(power, online, weather, hours=72, issue_days_before=lead)
    assert expected.shape == (12, 72, 6)
    assert np.isnan(expected[0]).all()
    np.testing.assert_array_equal(expected[target, -1], [22., 22., 1., 1., 12., 12.])
    power[cutoff_stop:] = 10_000.
    online[cutoff_stop:] = 1.
    weather[(target - lead) * 24 + 9:] = 40.
    shifted = scada_memory(power, online, weather, hours=72, issue_days_before=lead)
    np.testing.assert_array_equal(shifted[target], expected[target])


def test_cross_attention_configuration_limits_memory_hours():
    raw = Path("configs/experiments/v2_d1_01_scada_cross_attn.json").read_bytes()
    config = parse_experiment_config(raw).document
    params = config["model"]["ensemble"]["members"][0]["params"]
    assert params["memory_hours"] == 72
    params["memory_hours"] = 73
    with pytest.raises(ValueError, match="memory_hours"):
        parse_experiment_config(json.dumps(config).encode())

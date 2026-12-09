from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from windpower.fleet.data import day_times
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.gfs_laf import issued_context, laf_channels


@pytest.mark.parametrize("lead_day", (1, 4))
def test_cycle_alignment_rejects_forecasts_public_after_the_issue(lead_day):
    first = date(2025, 10, 20)
    original_day = first - timedelta(days=lead_day - 1)
    issued, _, cutoff = day_times(original_day, 6)
    lead = 34 + 24 * (lead_day - 1)
    rows = [(issued, lead, cutoff, "grib", "etag", 2., -3.),
            (issued, lead + 1, cutoff + timedelta(seconds=1), "grib", "etag", 7., 8.)]
    context = issued_context(rows, first, first + timedelta(days=1), lead_day, 6, 2)
    np.testing.assert_array_equal(context[0, 6], [2., -3.])
    assert np.isnan(context[0, 7]).all()
    with pytest.raises(ValueError, match="provenance"):
        issued_context(rows, first, first + timedelta(days=1), lead_day, 0, 2)


def test_laf_channels_respect_missing_pairs_and_latest_cycle():
    wind = np.array([[[1., 0.], [3., 0.], [np.nan, 100.], [5., 0.]],
                     [[np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan], [1., 0.]]])
    channels = laf_channels(wind)
    np.testing.assert_allclose(channels[0, :9], [3., 0., 3., np.sqrt(8 / 3), 0., np.sqrt(8 / 3), 3., 0., 3.])
    np.testing.assert_array_equal(channels[0, 9:], [1., 1., 0., 1.])
    assert np.isnan(channels[1, 3:9]).all()


def test_v3_laf_config_registers_the_day_ahead_lead():
    config = parse_experiment_config(Path("configs/experiments/v3_d1_01_four_cycle_laf.json").read_bytes()).document
    assert config["data"]["gfs"]["laf_context_leads"] == [1]

from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
import pytest

from windpower.fleet.data import day_times
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.gfs_spatial import spatial_context_grid, spatial_wind_features
from windpower.fleet.wind_archive import native_lead_hours


@pytest.mark.parametrize("lead_day", [1, 4])
def test_spatial_context_keeps_only_the_exact_issued_tile(lead_day):
    first = date(2025, 1, 10)
    issued, _, cutoff = day_times(first - timedelta(days=lead_day - 1), 18)
    initial = 22 + 24 * (lead_day - 1)
    timely = (issued, initial, cutoff, "gfs", "etag", [1., 2.] * 9)
    delayed = (issued, initial + 1, cutoff + timedelta(seconds=1), "gfs", "etag", [5., 6.] * 9)
    raw = spatial_context_grid([timely, delayed], first, first + timedelta(days=1), lead_day)
    assert raw.shape == (1, 36, 3, 3, 2)
    np.testing.assert_array_equal(raw[0, 6], np.tile([1., 2.], (3, 3, 1)))
    assert np.isnan(raw[0, 7]).all()
    with pytest.raises(ValueError, match="provenance"):
        spatial_context_grid([(issued + timedelta(hours=6), *timely[1:])], first,
                             first + timedelta(days=1), lead_day)


def test_spatial_wind_features_follow_east_and_north_axes():
    tile = np.zeros((3, 3, 2))
    tile[..., 0] = [1., 2., 3.]
    tile[..., 1] = [[2.], [0.], [-2.]]
    metrics = spatial_wind_features(tile)
    speeds = np.hypot(tile[..., 0], tile[..., 1])
    np.testing.assert_allclose(metrics, [2., 0., 0., 4., np.sqrt(5), speeds.std()])
    tile[0, 0, :] = np.nan
    assert np.isnan(spatial_wind_features(tile)).all()


def test_spatial_d1_configuration_accepts_only_its_business_lead():
    raw = Path("configs/experiments/v2_d1_02_spatial_3x3_gfs.json").read_bytes()
    config = parse_experiment_config(raw).document
    gfs = config["data"]["gfs"]
    assert gfs["spatial_context_leads"] == [1]
    gfs["spatial_context_leads"] = [4]
    with pytest.raises(ValueError, match="registered business lead"):
        parse_experiment_config(json.dumps(config).encode())


def test_d4_spatial_archive_uses_native_three_hour_leads_after_f120():
    assert native_lead_hours(88, 123) == (*range(88, 121), 123)

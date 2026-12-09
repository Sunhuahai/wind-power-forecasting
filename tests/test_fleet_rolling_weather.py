from datetime import datetime, timedelta

import numpy as np
import pytest

from windpower.fleet.data import SITE_TZ
from windpower.fleet.rolling_weather import rolling_weather_features


def test_rolling_wind_selects_newest_public_forecast_at_issue():
    first = datetime(2025, 1, 1)
    midnight = first.replace(tzinfo=SITE_TZ)
    hour, tick = timedelta(hours=1), timedelta(minutes=10)
    valid = midnight + hour
    rows = [
        (valid, midnight, midnight + 2 * tick, "new", "etag", 0., 2.),
        (valid, midnight - 6 * hour, midnight - 3 * hour, "old", "etag", 1., 0.),
        (valid, midnight + tick, midnight + 2 * tick + timedelta(seconds=1), "late", "etag", 3., 4.),
    ]
    weather = rolling_weather_features(rows, first, 1, np.arange(1, 25))
    np.testing.assert_array_equal(weather[1, 4], [1., -1., 0.])
    np.testing.assert_array_equal(weather[2, 3], [2., 0., -1.])
    np.testing.assert_allclose(weather[3, 2], [5., -.6, -.8])
    assert np.isnan(weather[-1, -1]).all()
    assert np.isnan(weather[0, 0]).all()


def test_rolling_wind_rejects_inconsistent_publication_timestamp():
    first = datetime(2025, 1, 1)
    issued = first.replace(tzinfo=SITE_TZ)
    invalid = [(issued + timedelta(hours=1), issued, issued - timedelta(seconds=1), "file", "etag", 1., 0.)]
    with pytest.raises(ValueError, match="publication"):
        rolling_weather_features(invalid, first, 1, np.arange(1, 25))

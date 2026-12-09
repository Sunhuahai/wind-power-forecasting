from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from windpower.fleet.data import SITE_TZ
from windpower.fleet.rolling_weather import (
    rolling_assimilation, rolling_ifs_inputs, rolling_ifs_spatial_inputs, rolling_weather_features,
)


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


def test_assimilation_uses_floor_hour_and_publication_time_for_both_ends():
    first = datetime(2025, 1, 1)
    start = first.replace(tzinfo=SITE_TZ)
    hour = timedelta(hours=1)
    cutoff = start + timedelta(minutes=20)
    old = start - 6 * hour
    rows = [
        (start, old, old, "old", "etag", 2., 0.),
        (start + hour, old, old, "old", "etag", 0., 5.),
        (start, start, cutoff, "new", "etag", 3., 4.),
        (start + hour, start, cutoff + timedelta(seconds=1), "late", "etag", 8., 0.),
    ]
    horizons = np.arange(25)
    all_leads = rolling_weather_features(rows, first, 1, horizons)
    augmented, reference = rolling_assimilation(all_leads)
    np.testing.assert_array_equal(augmented[..., :3], rolling_weather_features(rows, first, 1, horizons[1:]))
    np.testing.assert_array_equal(reference[1:4], [2., 5., 5.])
    np.testing.assert_allclose(augmented[1, 4, 3:], [3., -2., 5.])
    np.testing.assert_allclose(augmented[2, 3, 3:], [0., -3., 1.])
    np.testing.assert_allclose(augmented[3, 2, 3:], [3., 5., -4.])


def test_rolling_ifs_switches_at_09z_and_keeps_one_issue_for_every_target():
    first = datetime(2025, 1, 10)
    previous = datetime(2025, 1, 9, tzinfo=UTC)
    current = datetime(2025, 1, 10, tzinfo=UTC)
    rows = [(issued, hour, bias + hour, 0., bias + hour, 1., 51)
            for issued, bias in ((previous, 0), (current, 100)) for hour in range(9, 40, 3)]
    forecast = rolling_ifs_inputs(rows, first, first + timedelta(days=1), np.array([1, 24]))
    last_old, first_new = 16 * 6 + 5, 17 * 6
    np.testing.assert_allclose(forecast[last_old, :, 2], [32 + 5 / 6, 33., 36 + 5 / 6])
    np.testing.assert_allclose(forecast[first_new, :, 2], [109., 109 + 1 / 6, 113.])
    missing = [row for row in rows if row[:2] != (current, 12)]
    masked = rolling_ifs_inputs(missing, first, first + timedelta(days=1), np.array([1, 24]))
    np.testing.assert_array_equal(masked[:first_new], forecast[:first_new])
    assert masked[first_new, 0, 2] == 109. and np.isnan(masked[first_new, 1:]).all()


def test_rolling_ifs_spatial_uses_same_publication_cut_and_does_not_backfill_missing_tiles():
    first = datetime(2025, 1, 10)
    previous = datetime(2025, 1, 9, tzinfo=UTC)
    current = datetime(2025, 1, 10, tzinfo=UTC)
    tile = np.zeros((3, 3, 2))
    tile[..., 0] = [1., 2., 3.]
    rows = [(issued, hour, (factor * tile).ravel()) for issued, factor in ((previous, 1.), (current, 2.))
            for hour in range(9, 40, 3) if (issued, hour) != (current, 12)]
    result = rolling_ifs_spatial_inputs(rows, first, first + timedelta(days=1), np.array([1, 24]))
    assert result[101, 1, 0] == 2.
    assert np.isnan(result[102]).all()
    assert result[137, 0, 0] == 4.

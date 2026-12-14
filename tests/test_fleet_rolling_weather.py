from datetime import UTC, datetime, timedelta
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from windpower.fleet import experiment
from windpower.fleet.data import SITE_TZ
from windpower.fleet.gfs_spatial import spatial_wind_features
from windpower.fleet.rolling_weather import (
    rolling_assimilation, rolling_gefs_inputs, rolling_gfs_spatial_features, rolling_ifs_inputs,
    rolling_ifs_spatial_inputs, rolling_weather_features,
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


def test_rolling_gfs_spatial_uses_public_floor_hour_and_native_features():
    first = datetime(2025, 1, 1)
    start = first.replace(tzinfo=SITE_TZ)
    valid = start + timedelta(hours=1)
    switch = start + timedelta(minutes=20)
    yesterday = start - timedelta(hours=18)
    tile = np.arange(1., 19.).reshape(3, 3, 2)
    rows = [
        (valid, start, switch, "new", "etag", (2 * tile).ravel()),
        (valid, yesterday, yesterday, "18Z", "etag", tile.ravel()),
        (valid, start + timedelta(minutes=10), switch + timedelta(seconds=1), "late", "etag", (3 * tile).ravel()),
    ]
    features = rolling_gfs_spatial_features(rows, first, 1, np.arange(1, 25))
    np.testing.assert_array_equal(features[1, 4], spatial_wind_features(tile))
    np.testing.assert_array_equal(features[2, 3:8], np.broadcast_to(spatial_wind_features(2 * tile), (5, 6)))
    np.testing.assert_array_equal(features[3, 2], spatial_wind_features(3 * tile))
    assert np.isnan(features[1, 3]).all()
    assert np.isnan(features[2, 9]).all()


def test_rolling_gfs_spatial_default_off_leaves_weather_and_hash_unchanged(monkeypatch):
    weather = np.ones((144, 24, 3))
    monkeypatch.setattr(experiment, "load_rolling_weather", lambda *args: (weather, "gfs"))

    def unavailable(*args):
        pytest.fail("Disabled GFS spatial extension must not read the archive")

    monkeypatch.setattr(experiment, "load_rolling_gfs_spatial", unavailable)
    first = datetime(2025, 1, 1)
    gfs = {"snapshot": "fixed"}
    cfg = SimpleNamespace(document={"data": {"gfs": gfs}, "model": {"params": {}}})
    for settings in ({}, {"rolling_spatial": False}):
        gfs.update(settings)
        output, digest, options, audit = experiment._load_ultra_inputs(cfg, (25., 110.), first, first + timedelta(days=1))
        assert output is weather
        assert (digest, options, audit) == ("gfs", {}, {})

    spatial = np.full((144, 24, 6), np.nan)
    spatial[0, 0] = np.arange(6)
    monkeypatch.setattr(experiment, "load_rolling_gfs_spatial", lambda *args: (spatial, "spatial"))
    gfs["rolling_spatial"] = True
    output, digest, options, audit = experiment._load_ultra_inputs(cfg, (25., 110.), first, first + timedelta(days=1))
    np.testing.assert_array_equal(output[..., :3], weather)
    np.testing.assert_array_equal(output[..., 3:], spatial)
    assert digest == sha256(b"gfsspatial").hexdigest()
    assert audit == {"gfs_rolling_spatial_coverage": {"covered_targets": 1, "expected_targets": 144 * 24}}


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


def test_rolling_ifs_quantiles_interpolate_p10_p90_with_same_switch():
    first = datetime(2025, 1, 10)
    previous = datetime(2025, 1, 9, tzinfo=UTC)
    current = datetime(2025, 1, 10, tzinfo=UTC)
    rows = [(issued, hour, bias + hour, 0., bias + hour, 1., bias + hour - 2., bias + hour + 2., 51)
            for issued, bias in ((previous, 0), (current, 100)) for hour in range(9, 40, 3)]
    forecast = rolling_ifs_inputs(rows, first, first + timedelta(days=1), np.array([1, 24]), quantiles=True)
    assert forecast.shape[-1] == 6
    last_old, first_new = 16 * 6 + 5, 17 * 6
    np.testing.assert_allclose(forecast[last_old, :, 4], [30 + 5 / 6, 31., 34 + 5 / 6])
    np.testing.assert_allclose(forecast[first_new, :, 5], [111., 111 + 1 / 6, 115.])
    with pytest.raises(ValueError, match="Invalid rolling IFS"):
        bad = [(current, 9, 0., 0., 1., 1., np.nan, 4., 51)]
        rolling_ifs_inputs(bad, first, first + timedelta(days=1), np.array([1]), quantiles=True)


def test_rolling_gefs_switches_at_09z_and_keeps_missing_leads_nan():
    first = datetime(2025, 1, 10)
    previous = datetime(2025, 1, 9, tzinfo=UTC)
    current = datetime(2025, 1, 10, tzinfo=UTC)
    rows = [(issued, hour, bias + hour, 0., bias + hour, 1., 31)
            for issued, bias in ((previous, 0), (current, 100)) for hour in range(0, 40, 3)]
    forecast = rolling_gefs_inputs(rows, first, first + timedelta(days=1), np.array([1, 24]))
    last_old, first_new = 16 * 6 + 5, 17 * 6
    np.testing.assert_allclose(forecast[last_old, :, 2], [32 + 5 / 6, 33., 36 + 5 / 6])
    np.testing.assert_allclose(forecast[first_new, :, 2], [109., 109 + 1 / 6, 113.])
    missing = [row for row in rows if row[:2] != (current, 12)]
    masked = rolling_gefs_inputs(missing, first, first + timedelta(days=1), np.array([1, 24]))
    np.testing.assert_array_equal(masked[:first_new], forecast[:first_new])
    assert masked[first_new, 0, 2] == 109. and np.isnan(masked[first_new, 1, 2])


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

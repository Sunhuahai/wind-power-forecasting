from datetime import date

import numpy as np
import pytest

from windpower.fleet.features import fleet_hourly_wind
from windpower.fleet.wind_audit import audit_wind, wind_scores


def test_incomplete_or_nonphysical_fleet_hour_is_missing():
    wind = np.full((144, 10), 3.)
    wind[0, 0] = np.nan
    wind[6, 1] = -1.
    hourly = fleet_hourly_wind(wind)
    assert np.isnan(hourly[0, :2]).all()
    np.testing.assert_equal(hourly[0, 2:], 3.)
    with pytest.raises(ValueError, match="complete"):
        fleet_hourly_wind(wind[:-1])


def test_score_uses_same_calendar_hours_and_paired_resamples():
    actual = np.ones((14, 24))
    reference = actual + 1.
    candidate = actual + 0.25
    actual[0, 0] = np.nan
    reference[1, 1] = np.nan
    candidate[2, 1] = np.nan
    reference[2, 1] = 100.
    report = wind_scores(actual, {"ifs_ens": reference, "ifs": candidate})
    assert report["common_hours"] == 14 * 24 - 3 and report["common_complete_days"] == 11
    assert report["scores"]["ifs_ens"]["rmse_ms"] == 1.
    assert report["scores"]["ifs"]["bias_ms"] == 0.25
    assert report["scores"]["ifs"]["rmse_difference_vs_ifs_ens_ci95_ms"] == [-.75, -.75]
    with pytest.raises(ValueError, match="No common"):
        wind_scores(actual, {"ifs_ens": np.full_like(reference, np.nan)})
    with pytest.raises(ValueError, match="aligned"):
        wind_scores(actual, {"ifs_ens": reference[:1]})


def test_wind_audit_rejects_dates_outside_validation_before_reading_data():
    for first, stop in [(date(2025, 10, 19), date(2025, 10, 21)), (date(2026, 4, 19), date(2026, 4, 21))]:
        with pytest.raises(ValueError, match="Only validation"):
            audit_wind(first, stop, {}, "file")

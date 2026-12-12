from datetime import date

import numpy as np
import pytest

from windpower.fleet.features import fleet_hourly_wind
from windpower.fleet.wind_audit import audit_wind, paired_improvements, wind_scores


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
            audit_wind(first, stop, {})


def test_hourly_improvements_use_paired_absolute_errors_and_calendar_days():
    wind = np.arange(14 * 24, dtype=float).reshape(14, 24)
    power = -2 * wind
    new_wind = wind / 2
    new_power = power / 2
    new_power[0, 1] = -3
    new_wind[0, 2] = np.nan
    power[0, 3] = np.nan
    stats = paired_improvements(wind, new_wind, power, new_power)
    assert stats["common_hours"] == wind.size - 2
    assert stats["wind_improved_hours"] == wind.size - 3
    assert stats["both_improved_hours"] == wind.size - 4
    assert stats["baseline_signed_errors"]["r"] == pytest.approx(-1.)
    assert stats["baseline_absolute_errors"]["ci95"] == pytest.approx([1., 1.])
    keep = np.isfinite(new_wind + power)
    gain = np.corrcoef((wind - new_wind)[keep], (abs(power) - abs(new_power))[keep])[0, 1]
    assert stats["absolute_error_reductions"]["r"] == pytest.approx(gain)


def test_hourly_correlation_undefined_for_constant_errors():
    same = np.ones((2, 24))
    stats = paired_improvements(same, same, same, same)
    assert stats["absolute_error_reductions"] == {"r": None, "ci95": None}
    assert stats["wind_improved_hours"] == 0
    with pytest.raises(ValueError, match="No common"):
        paired_improvements(same, same, same, same * np.nan)
    with pytest.raises(ValueError, match="aligned"):
        paired_improvements(same, same[:1], same, same)

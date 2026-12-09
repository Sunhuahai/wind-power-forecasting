import numpy as np

from windpower.fleet.gfs_density import density_channels


def test_density_units_wind_flux_and_missing_stability_inputs():
    raw = np.array([[20., 101325., 0., 3., 4.],
                    [np.nan, 101325., 0., 3., 4.],
                    [22., np.nan, 150., 3., 4.],
                    [23., 101325., 500., 3., 4.]])
    features = density_channels(raw)
    expected_density = 101325 / (287.05 * 293.15)
    np.testing.assert_allclose(features[0, :3], [expected_density, .5 * expected_density * 125, 0.])
    assert np.isnan(features[1:3, :2]).all()
    assert np.isnan(features[:3, 3]).all()
    assert features[3, 3] == 3.
    assert features[3, 2] == np.log1p(500)


def test_late_thermal_record_cannot_feed_density_or_tendency():
    from datetime import date, timedelta

    from windpower.fleet.data import day_times
    from windpower.fleet.gfs_laf import issued_context

    day = date(2025, 10, 20)
    issued, _, cutoff = day_times(day, 18)
    timely = (issued, 22, cutoff, "grib", "etag", 20., 101325., 5., 3., 4.)
    late = (issued, 25, cutoff + timedelta(seconds=1), *timely[3:])
    raw = issued_context([timely, late], day, day + timedelta(days=1), 1, 18, 5)
    assert np.isfinite(density_channels(raw)[0, 6, :3]).all()
    assert np.isnan(density_channels(raw)[0, 9]).all()

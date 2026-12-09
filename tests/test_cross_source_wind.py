import numpy as np

from windpower.fleet.features import cross_source_wind


def test_cross_source_wind_uses_18z_and_preserves_missing_interactions():
    gfs = np.array([[[3., 4., 0., 0., 0., 100., 0., 0., 0., 0.],
                     [np.nan, np.nan, 0., 0., 0., 100., 0., 0., 0., 0.],
                     [0., 0., 0., 0., 0., 100., 0., 0., 0., 0.]]])
    ifs = np.broadcast_to([6., 0., 7., 2., 4., 9.], (1, 3, 6))
    pair = cross_source_wind(gfs, ifs)
    np.testing.assert_allclose(pair[0, 0], [6., 2., 2., .6, 427.])
    np.testing.assert_allclose(pair[0, 1], [np.nan, np.nan, np.nan, np.nan, 427.])
    assert np.isnan(pair[0, 2, 3])

    gefs = np.broadcast_to([0., -3., 3., 1., 1., 4.], (1, 3, 6))
    trio = cross_source_wind(gfs, ifs, gefs)
    np.testing.assert_allclose(trio[0, 0], [5., np.std([5., 7., 3.]), 0., 427., 36.])
    np.testing.assert_allclose(trio[0, 1], [np.nan, np.nan, 0., 427., 36.])

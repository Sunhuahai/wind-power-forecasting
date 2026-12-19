import json
from pathlib import Path

import numpy as np

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet import ultra_joint
from windpower.fleet.curtailment import WIND_CENTERS, curtailment_weights, fit_healthy_power_curve
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.turbine_ratings import rating_metadata


def test_registered_ratings_and_global_mode_for_missing_turbines():
    units = json.loads(Path("configs/fleet_scada_validation.json").read_text())["turbines"]
    full = rating_metadata(units)
    assert full["imputed_turbines"] == []
    assert full["fleet_sum_kw"] == 52160
    assert full["per_turbine"] == {u: 5000 if u in ("F08", "F12") else 5270 for u in units}
    subset = rating_metadata(["F08", "F12", "F99"])
    assert subset["imputed_turbines"] == ["F99"]
    assert subset["per_turbine"] == {"F08": 5000, "F12": 5000, "F99": 5270}
    assert subset["fleet_sum_kw"] == 15270


def test_healthy_curve_is_monotone_bounded_and_interpolates_sparse_bins():
    wind = np.repeat([.25, 5.25, 6.25, 7.25, 15.25, 25.], [30, 40, 29, 30, 40, 30])
    power = np.concatenate([np.full(30, -30.), np.arange(40.) * 50., np.full(29, 5000.),
                            np.full(30, 2000.), np.full(40, 7000.), np.full(30, 4000.)])
    envelope = fit_healthy_power_curve(wind, power, 5000.)
    np.testing.assert_array_equal(envelope[[0, -1]], [0., 5000.])
    assert np.all(np.diff(envelope) >= 0)
    prior = np.quantile(np.arange(40.) * 50., .85)
    np.testing.assert_allclose(envelope[np.isin(WIND_CENTERS, [5.25, 6.25, 7.25])],
                               [prior, (prior + 2000.) / 2, 2000.])


def test_gate_floors_abnormal_cases_keeps_normal_low_and_unknown_at_one():
    curve = np.interp(WIND_CENTERS, [.25, 5.25, 12.25], [0., 500., 5000.])
    wind = np.array([5.25, 12.25, 12.25, 12.25, 12.25, np.nan, 26., 12.25])
    power = np.array([-2000., 5000., 4000., 3000., 0., 0., 0., np.nan])
    weights = curtailment_weights(wind, power, 5000., curve)
    np.testing.assert_array_equal(weights[[0, 1, 2, 5, 6, 7]], 1.)
    np.testing.assert_allclose(weights[[3, 4]], [np.exp(-1.2), .2])


def test_fit_receives_only_the_training_intersection_and_future_targets_keep_unit_weight(monkeypatch):
    data = json.loads(Path("configs/experiments/v3_us_03b_expanding_fleet_anchor_10.json").read_text())
    data["data"]["turbines"] = ["F01", "F08"]
    data["data"]["windows"].update(train_start="2025-01-01", train_end_exclusive="2025-01-04",
                                   validation_start="2025-01-05", validation_end_exclusive="2025-01-09",
                                   test_start="2025-01-09", test_end_exclusive="2025-01-10")
    data["model"]["params"]["curtailment_gating_enabled"] = True
    config = parse_experiment_config(json.dumps(data).encode())
    stop = 3 * STEPS_PER_DAY
    wind = np.full((stop, 2), 12.25)
    power = np.full((6 * STEPS_PER_DAY, 2), 4500.)
    power[stop:] = 10_000.
    targets = np.array([[STEPS_PER_DAY - 1, STEPS_PER_DAY], [stop - 1, stop + STEPS_PER_DAY]])
    power[targets[0, 0], 0] = 0.
    labels = power[targets].transpose(0, 2, 1)
    fit_sizes = []
    original = ultra_joint.fit_healthy_power_curve

    def fit(wind_slice, power_slice, capacity, *, quantile):
        assert np.isfinite(wind_slice).all()
        assert (power_slice <= 4500.).all()
        fit_sizes.append(len(wind_slice))
        return original(wind_slice, power_slice, capacity, quantile=quantile)

    monkeypatch.setattr(ultra_joint, "fit_healthy_power_curve", fit)
    _, _, early = ultra_joint._training_health(config, power, wind, slice(0, STEPS_PER_DAY), targets, labels)
    individual, fleet, expanding = ultra_joint._training_health(
        config, power, wind, slice(0, 5 * STEPS_PER_DAY), targets, labels,
    )
    assert fit_sizes == [STEPS_PER_DAY] * 2 + [stop] * 2
    assert early["curve_fit_stop_index_exclusive"] == STEPS_PER_DAY
    assert expanding["curve_fit_stop_index_exclusive"] == stop
    np.testing.assert_array_equal(individual[1, :, 1], 1.)
    assert individual[0, 0, 0] < 1.
    np.testing.assert_allclose(fleet[0, 0], (5270. * individual[0, 0, 0] + 5000.) / 10270.)
    assert expanding["downweighted_training_labels"] == 1

    data["data"]["turbines"] = ["F99", "F08"]
    fallback = parse_experiment_config(json.dumps(data).encode())
    _, imputed_fleet, _ = ultra_joint._training_health(
        fallback, power, wind, slice(0, 5 * STEPS_PER_DAY), targets, labels,
    )
    np.testing.assert_array_equal(imputed_fleet, fleet)

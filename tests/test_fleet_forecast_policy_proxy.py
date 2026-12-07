from datetime import datetime

import numpy as np
import pytest

from scripts.run_fleet_forecast_diagnostic import score_fleet_policy_proxy
from windpower.data.scada_grid import STEPS_PER_DAY


def test_policy_proxy_uses_complete_days_and_fixed_training_scale():
    n = STEPS_PER_DAY
    actual = np.array([50_000.0] * n + [5_000.0] * n + [40_000.0] * n)
    baseline = actual[n:].copy()
    forecast = actual[n:].copy()
    baseline[:n] += 5_000
    forecast[:n] += 3_000
    forecast[-1] = np.nan
    report = score_fleet_policy_proxy(actual, {"base": baseline, "weather": forecast}, n,
                                      datetime(2025, 7, 1))
    assert report["scale_kw"] == 50_000
    assert report["threshold"] == 0.6
    assert report["complete_days"] == 1
    assert report["scored_points"] == n
    assert report["paired_points"] == 2*n - 1
    assert report["models"]["base"]["mean_daily_accuracy"] == pytest.approx(0.5)
    assert report["models"]["weather"]["mean_daily_accuracy"] == pytest.approx(0.7)
    assert report["models"]["weather"]["passing_days"] == 1
    assert report["models"]["weather"]["per_lead_mw"][0]["lead_minutes"] == 915
    assert report["days"][1]["missing_prediction_points"] == {"base": 0, "weather": 1}
    assert report["days"][1]["proxy_accuracy"] == {}

"""Fixed D+1 input ablation. Forecast vintages are not known in this archive."""

from windpower.fleet.data import load_delivery, read_weather
from windpower.fleet.evaluation import (
    DAY_AHEAD_FIRST_LEAD, GX_RULE, score_fleet_policy_proxy, score_native_d1_proxy,
)
from windpower.fleet.features import POWER_LAG, STEPS_PER_HOUR
from windpower.fleet.models import score
from windpower.fleet.runners.forecast_diagnostic import main, run

__all__ = [
    "DAY_AHEAD_FIRST_LEAD", "GX_RULE", "POWER_LAG", "STEPS_PER_HOUR", "load_delivery",
    "read_weather", "run", "score", "score_fleet_policy_proxy", "score_native_d1_proxy",
]


if __name__ == "__main__":
    main()

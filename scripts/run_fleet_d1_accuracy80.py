"""Development-only variants for the 80% ten-turbine day-ahead policy target."""

from windpower.fleet.data import STATE_FIELDS, fleet_state, observed_state
from windpower.fleet.features import fill_context, model_inputs, prior_state
from windpower.fleet.runners.d1_accuracy80 import (
    PROTOCOL, fit_daily, main, observed_wind_diagnostic, run,
)

__all__ = [
    "PROTOCOL", "STATE_FIELDS", "fill_context", "fit_daily", "fleet_state", "model_inputs",
    "observed_state", "observed_wind_diagnostic", "prior_state", "run",
]


if __name__ == "__main__":
    main()

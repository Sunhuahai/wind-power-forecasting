"""Read GFS and SCADA from PostgreSQL and predict each turbine separately."""

from windpower.fleet.data import DAY
from windpower.fleet.evaluation import score_period_d1, validate_turbine
from windpower.fleet.models import MODELS, fit_turbine
from windpower.fleet.runners import source_commit
from windpower.fleet.runners.d1_gfs_turbines import PROTOCOL, main, run, write_forecasts

__all__ = [
    "DAY", "MODELS", "PROTOCOL", "fit_turbine", "run", "score_period_d1", "source_commit",
    "validate_turbine", "write_forecasts",
]


if __name__ == "__main__":
    main()

"""Compare raw SCADA history windows for the fixed GFS 18Z LightGBM baseline."""

from windpower.fleet.features import daily_power_history, design
from windpower.fleet.runners.d1_gfs_history_windows import PROTOCOL, fit_turbine_windows, main, run

__all__ = ["PROTOCOL", "daily_power_history", "design", "fit_turbine_windows", "run"]


if __name__ == "__main__":
    main()

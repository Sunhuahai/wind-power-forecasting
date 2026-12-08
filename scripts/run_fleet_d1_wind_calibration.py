"""Test whether issue-time wind calibration reduces the gap to the policy target."""

from windpower.fleet.runners.d1_wind_calibration import (
    PROTOCOL, calibrate, hourly_average, main, run, timing_diagnostic,
)

__all__ = ["PROTOCOL", "calibrate", "hourly_average", "run", "timing_diagnostic"]


if __name__ == "__main__":
    main()

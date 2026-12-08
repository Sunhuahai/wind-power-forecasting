"""Fit a ten-turbine wind response curve and select loss weights on past days."""

from windpower.fleet.evaluation import compare_days, power_bands
from windpower.fleet.features import curve_inputs
from windpower.fleet.models import fit_curves, select_exponent
from windpower.fleet.runners.day_ahead_curve import PROTOCOL, main, run

__all__ = [
    "PROTOCOL", "compare_days", "curve_inputs", "fit_curves", "power_bands", "run",
    "select_exponent",
]


if __name__ == "__main__":
    main()

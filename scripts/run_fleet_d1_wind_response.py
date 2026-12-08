"""Optimize the registered ten-turbine D+1 curve and gate an independent holdout."""

from windpower.fleet.data import load_period, read_extra_weather
from windpower.fleet.features import make_inputs
from windpower.fleet.models import fit_tree, fit_weighted_tree
from windpower.fleet.runners.d1_wind_response import (
    BASELINE, PROTOCOL, assess, inner_scores, main, predict, raw_bands, run, validation_gate,
)

__all__ = [
    "BASELINE", "PROTOCOL", "assess", "fit_tree", "fit_weighted_tree", "inner_scores",
    "load_period", "make_inputs", "predict", "raw_bands", "read_extra_weather", "run",
    "validation_gate",
]


if __name__ == "__main__":
    main()

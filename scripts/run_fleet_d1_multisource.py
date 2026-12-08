"""Compare four weather inputs for independent per-turbine fits in the research DB."""

from windpower.fleet.data import gfs_archived_counts, read_research_data
from windpower.fleet.evaluation import coverage
from windpower.fleet.features import wind_features
from windpower.fleet.runners.d1_multisource import CANDIDATES, PROTOCOL, fit_common, main, run

__all__ = [
    "CANDIDATES", "PROTOCOL", "coverage", "fit_common", "gfs_archived_counts",
    "read_research_data", "run", "wind_features",
]


if __name__ == "__main__":
    main()

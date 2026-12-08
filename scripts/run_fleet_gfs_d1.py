"""Compare public GFS and delivered weather on the registered common ten-turbine grid."""

from windpower.fleet.data import load_gfs, shared_vendor_weather
from windpower.fleet.evaluation import compare_raw_errors
from windpower.fleet.runners.gfs_d1 import PROTOCOL, main, run

__all__ = ["PROTOCOL", "compare_raw_errors", "load_gfs", "run", "shared_vendor_weather"]


if __name__ == "__main__":
    main()

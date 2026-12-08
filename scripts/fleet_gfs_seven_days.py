"""Download, export, or import the site's seven-day GFS forecasts."""
import sys

from windpower.fleet import gfs_seven_days


if __name__ == "__main__":
    gfs_seven_days.main()
else:
    # Legacy imports share the module state used by PointClient.
    sys.modules[__name__] = gfs_seven_days

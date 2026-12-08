"""Load the registered ten-turbine D+1 public GFS replay into the local research DB."""
from windpower.fleet.data import DAY, HOUR, SITE_TZ, confirmed_grid, day_times, local_database
from windpower.fleet.gfs_import import cli, main

__all__ = ["DAY", "HOUR", "SITE_TZ", "confirmed_grid", "day_times", "local_database", "main"]


if __name__ == "__main__":
    cli()

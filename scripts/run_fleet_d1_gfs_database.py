"""Validate next-day ten-turbine power forecasts using PostgreSQL inputs."""

from windpower.fleet.data import read_scada, read_scada_matrix
from windpower.fleet.runners.d1_gfs_database import PROTOCOL, main, run

__all__ = ["PROTOCOL", "read_scada", "read_scada_matrix", "run"]


if __name__ == "__main__":
    main()

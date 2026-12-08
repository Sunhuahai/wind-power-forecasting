"""Ten-turbine power-only validation using the registered private archive."""

from windpower.fleet.data import ROW_FIELDS, SCADA_PROTOCOL as CONFIG, _load_grid
from windpower.fleet.evaluation import _pool
from windpower.fleet.features import _paired_windows
from windpower.fleet.runners.scada_baseline import main, run

__all__ = ["CONFIG", "ROW_FIELDS", "_load_grid", "_paired_windows", "_pool", "run"]


if __name__ == "__main__":
    main()

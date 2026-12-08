"""Compare separately archived IFS winds and their blend with delivered weather."""

from windpower.fleet.runners.d1_ifs import PROTOCOL, main, run

__all__ = ["PROTOCOL", "run"]


if __name__ == "__main__":
    main()

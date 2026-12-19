"""Rated power for this fleet. Keep equipment ratings separate from scoring proxies."""
from statistics import mode
from types import MappingProxyType

SOURCE = "WindDesk 1.5 / demo12.seed / turbines(id, rated_kw)"
REGISTERED_KW = MappingProxyType({
    "F01": 5270, "F02": 5270, "F05": 5270, "F06": 5270, "F08": 5000,
    "F11": 5270, "F12": 5000, "F13": 5270, "F14": 5270, "F15": 5270,
})
# Use the full register, even when an experiment selects only a subset.
FALLBACK_KW = mode(REGISTERED_KW.values())


def rated_power_kw(turbine: str) -> int:
    return REGISTERED_KW.get(turbine, FALLBACK_KW)


def rating_metadata(turbines: list[str]) -> dict:
    ratings = {name: rated_power_kw(name) for name in turbines}
    return {
        "source": SOURCE,
        "per_turbine": ratings,
        "fleet_sum_kw": sum(ratings.values()),
        "fallback_mode_kw": FALLBACK_KW,
        "imputed_turbines": [name for name in turbines if name not in REGISTERED_KW],
    }

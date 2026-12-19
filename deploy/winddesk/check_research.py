"""Check training APIs and schedules; private data and GPUs are unnecessary."""
from pathlib import Path
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.experiment_training import RETRAIN_SCHEDULES, fit_day_ahead
from windpower.fleet.experiment_products import fit_ultra_short
from windpower.fleet.site_wind import fit_site_wind

root = Path(__file__).resolve().parent
for name in ("ultra", "day", "medium"):
    path = root / "configs" / "experiments" / (name+".json")
    cfg = parse_experiment_config(path.read_bytes())
    windows = RETRAIN_SCHEDULES[cfg.document["retrain_mode"]](cfg, cfg.windows.validation_end_exclusive)
    if not windows:
        raise ValueError("Missing schedule")
    print(name, "OK", len(windows))

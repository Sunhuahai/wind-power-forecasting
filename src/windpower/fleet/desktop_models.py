"""Training-only exports for the standalone desktop. No validation labels enter a fit."""
from datetime import datetime
import json
from pathlib import Path

import numpy as np
from lightgbm import LGBMRegressor

from . import dashboard_forecast as day, data
from .ifs_oper_archive import GRID


def rolling_examples(power, horizon):
    """Twelve consecutive ten-minute fleet observations, ending at issue time."""
    if horizon not in range(1, 25):
        raise ValueError("Expected one to 24 steps")
    values = np.asarray(power, dtype=float)
    windows = np.lib.stride_tricks.sliding_window_view(values, 12)[:-horizon]
    target = values[11+horizon:]
    valid = np.isfinite(windows).all(axis=1) & np.isfinite(target)
    return windows[valid], target[valid]


def build():
    base, cfg, _, _ = day.build_model()
    source = cfg["data"]
    start = datetime.fromisoformat(source["windows"]["train_start"])
    stop = datetime.fromisoformat(source["windows"]["train_end_exclusive"])
    scada = dict(source["scada"], turbines=source["turbines"])
    matrix, grid = data.read_scada_matrix(scada, start, stop, ("grid_active_power_kw",),
                                          scada_cutoff=stop-data.STEP, all_partitions=True)
    if tuple(grid) != GRID:
        raise ValueError("Weather grid mismatch")
    power = matrix[:, :, 0].sum(axis=1)/1000
    hourly = power.reshape(-1, 6).mean(axis=1)
    ultra, medium = [], []
    for step in range(1, 25):
        x, y = rolling_examples(power, step)
        estimator = LGBMRegressor(n_estimators=60, num_leaves=15, learning_rate=0.07,
                                  min_child_samples=144, n_jobs=1, random_state=20261203, verbosity=-1)
        estimator.fit(x, y)
        ultra.append([day.compact_tree(t["tree_structure"])
                      for t in estimator.booster_.dump_model()["tree_info"]])
    for lead in range(1, 8):
        wind, _ = data.load_medium_gfs(source["gfs"]["snapshot"], grid, start, stop, cycle=18,
                                       lead_day=lead, variables=("wind_u_100m", "wind_v_100m"),
                                       allow_missing=True)
        if not np.isfinite(hourly[np.isfinite(wind).all(axis=1)]).any():
            raise ValueError("No valid medium samples")
        models, cap, samples = day.fit(cfg, wind, power.reshape(-1, 6)*1000)
        medium.append(dict(trees=[day.compact_tree(t["tree_structure"])
                                   for t in models["LightGBM"].booster_.dump_model()["tree_info"]],
                           cap_kw=cap, samples=samples, spline=day.compact_spline(models["Spline"])))
    return dict(day=base, ultra=ultra, medium=medium)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    path = parser.parse_args().out
    path.write_text(json.dumps(build(), allow_nan=False, separators=(",", ":")))

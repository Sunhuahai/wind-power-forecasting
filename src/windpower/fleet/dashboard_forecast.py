"""Day-ahead hourly research forecasts without any live SCADA dependency."""
from datetime import datetime, timedelta
import json
from pathlib import Path

import numpy as np

from windpower.fleet import data, nwp_sync
from windpower.fleet.ifs_oper_archive import GRID
from windpower.fleet.models import LightGBMFleetModel, WeightedCurveModel


def features(uv):
    """Use local hour, speed and the same centre-grid vector at training and inference."""
    uv = np.asarray(uv, dtype=float)
    phase = np.arange(len(uv)) * (2 * np.pi / 24)
    return np.column_stack((np.linalg.norm(uv, axis=1), uv, np.sin(phase), np.cos(phase)))


def tomorrow_uv(summary, target):
    spec = nwp_sync.SOURCE_REGISTRY["gfs_18z"]
    issued, start, cutoff = data.day_times(target, 18)
    slots = {s["lead"]: s for s in summary["slots"]
             if s["target_day"] == target.isoformat() and s["source"] == spec.name}
    vectors = []
    for hour in range(24):
        lead = (start + timedelta(hours=hour) - issued) // timedelta(hours=1)
        slot = slots.get(lead)
        if (not slot or slot["status"] != "ok" or not slot.get("received_at")
                or datetime.fromisoformat(slot["received_at"]) > cutoff
                or datetime.fromisoformat(slot["issued_at"]) != issued):
            return None
        status, row, _ = nwp_sync.inspect_cached_tile(spec, target, lead)
        if status != "ok" or datetime.fromisoformat(row["issued"]) != issued:
            return None
        vectors.append(nwp_sync._check_wind(spec, row, target, lead)[1, 1])
    return np.asarray(vectors)


def predict(summary):
    target = datetime.fromisoformat(summary["primary_target"]).date()
    uv = tomorrow_uv(summary, target)
    if uv is None:
        return None
    cfg = json.loads(Path("configs/experiments/d1_gfs18z_lgbm_baseline.json").read_text())
    inputs = cfg["data"]
    start = datetime.fromisoformat(inputs["windows"]["train_start"])
    stop = datetime.fromisoformat(inputs["windows"]["train_end_exclusive"])
    if stop.date() >= target:
        raise ValueError("Forecast target overlaps the fitting window")
    observations, grid = data.read_scada_matrix(
        dict(inputs["scada"], turbines=inputs["turbines"]), start, stop,
        ("grid_active_power_kw",), all_partitions=True)
    if tuple(grid) != GRID:
        raise ValueError("Training and operational GFS grids differ")
    wind, _ = data.load_gfs(inputs["gfs"]["snapshot"], grid, start, stop, cycle=18,
                            variables=("wind_u_100m", "wind_v_100m"), allow_missing=True)
    # Each training label requires six complete ten-machine slots.
    power = observations[:, :, 0].sum(axis=1).reshape(-1, 6).mean(axis=1)
    keep = np.isfinite(wind).all(axis=1) & np.isfinite(power)
    x, y = features(wind)[keep], power[keep]
    capacity = float(y.max())
    curve = json.loads(Path("configs/fleet_day_ahead_curve.json").read_text())
    models = {
        "LightGBM": LightGBMFleetModel(cfg["model"]["params"], capacity_kw=capacity,
                                        weighted=False, prediction_bounds=(0, capacity)),
        "Spline": WeightedCurveModel(curve, exponent=0, prediction_bounds=(0, capacity)),
    }
    curves = {key: (model.fit(x, y).predict(features(uv)) / 1000).round(3).tolist()
              for key, model in models.items()}
    return dict(curves=curves, samples=len(y), trainEnd=(stop-timedelta(days=1)).date().isoformat(),
                generated=datetime.now(data.SITE_TZ).isoformat())

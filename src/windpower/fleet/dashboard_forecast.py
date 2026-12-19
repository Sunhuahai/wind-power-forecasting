"""Day-ahead hourly research forecasts without any live SCADA dependency."""
from datetime import datetime, timedelta
import json
from pathlib import Path

import numpy as np

from windpower.fleet import data
from windpower.fleet.weather_delivery import gfs_request
from windpower.fleet import confidence, wind_inference as api
from windpower.fleet.online_ensemble import gx_daily_loss
from windpower.fleet.ifs_oper_archive import GRID
from windpower.fleet.models import LightGBMFleetModel, WeightedCurveModel


def features(uv):
    """Use local hour, speed and the same centre-grid vector at training and inference."""
    uv = np.asarray(uv, dtype=float)
    phase = np.arange(len(uv)) * (2 * np.pi / 24)
    return np.column_stack((np.linalg.norm(uv, axis=1), uv, np.sin(phase), np.cos(phase)))


def tomorrow_uv(summary, target):
    request = gfs_request(summary, target)
    if request is None:
        return None
    return np.asarray([[p["u100"], p["v100"]] for p in request["hours"]])


def inputs_for(cfg, window):
    inputs = cfg["data"]
    start = datetime.fromisoformat(inputs["windows"][window+"_start"])
    stop = datetime.fromisoformat(inputs["windows"][window+"_end_exclusive"])
    observations, grid = data.read_scada_matrix(
        dict(inputs["scada"], turbines=inputs["turbines"]), start, stop,
        ("grid_active_power_kw",), all_partitions=True)
    if tuple(grid) != GRID:
        raise ValueError("Training and operational GFS grids differ")
    wind, _ = data.load_gfs(inputs["gfs"]["snapshot"], grid, start, stop, cycle=18,
                            variables=("wind_u_100m", "wind_v_100m"), allow_missing=True)
    return wind, observations[:, :, 0].sum(axis=1).reshape(-1, 6)


def fit(cfg, wind, power):
    hourly = power.mean(axis=1)
    keep = np.isfinite(wind).all(axis=1) & np.isfinite(hourly)
    x, y = features(wind)[keep], hourly[keep]
    capacity = float(y.max())
    curve = json.loads(Path("configs/fleet_day_ahead_curve.json").read_text())
    models = {
        "LightGBM": LightGBMFleetModel(cfg["model"]["params"], capacity_kw=capacity,
                                        weighted=False, prediction_bounds=(0, capacity)),
        "Spline": WeightedCurveModel(curve, exponent=0, prediction_bounds=(0, capacity)),
    }
    return {k: m.fit(x, y) for k, m in models.items()}, capacity, len(y)


def daily_records(models, wind, power, capacity):
    valid = np.isfinite(wind).all(axis=1) & np.isfinite(power).all(axis=1)
    days = np.flatnonzero(valid.reshape(-1, 24).all(axis=1))
    if not len(days):
        return
    # Reset phase daily exactly as in the deployment call (tree splits near zero).
    x = np.vstack([features(day) for day in wind.reshape(-1, 24, 2)[days]])
    predictions = {k: (m.predict(x)/1000).round(3).reshape(-1, 24) for k, m in models.items()}
    for i, day in enumerate(days):
        curves = {k: v[i] for k, v in predictions.items()}
        actual = power[day*24:(day+1)*24].ravel()
        passed = {k: gx_daily_loss(actual, np.repeat(y, 6)*1000, capacity) <= 0.40
                  for k, y in curves.items()}
        yield float(np.mean(np.abs(curves["LightGBM"]-curves["Spline"]))), passed


def compact_tree(node):
    if "leaf_value" in node:
        return node["leaf_value"]
    if node["decision_type"] != "<=" or node["missing_type"] == "Zero":
        raise ValueError("Unsupported split in portable tree")
    return [node["split_feature"], node["threshold"], compact_tree(node["left_child"]),
            compact_tree(node["right_child"])]


def compact_spline(model):
    # A quadratic spline is exactly determined by both endpoints and the midpoint.
    spline = model.spline.bsplines_[0]
    if spline.k != 2:
        raise ValueError("Expected a quadratic spline")
    edges = spline.t[2:-2]
    weights = model.regressor.coef_ / model.scaler.scale_
    bias = model.regressor.intercept_ - weights @ model.scaler.mean_
    pieces = []
    for left, right in zip(edges, edges[1:]):
        speeds = np.linspace(left, right, 3)[:, None]
        c, mid, end = model.spline.transform(speeds) @ weights[:-4] + bias
        a = 2*(end+c-2*mid)
        pieces.append([a, end-c-a, c])
    return dict(edges=edges.tolist(), pieces=pieces, linear=weights[-4:].tolist())


def calibration_folds(hours):
    for days in (360, 270, 180, 90):
        left = hours - days*24
        if left <= 24:
            raise ValueError("Insufficient training history")
        yield slice(0, left-24), slice(left, left+90*24)


def build_model():
    cfg = json.loads(Path("configs/experiments/d1_gfs18z_lgbm_baseline.json").read_text())
    stop = datetime.fromisoformat(cfg["data"]["windows"]["train_end_exclusive"])
    wind, power = inputs_for(cfg, "train")
    history = []
    for train, holdout in calibration_folds(len(wind)):
        models, _, _ = fit(cfg, wind[train], power[train])
        history.extend(daily_records(models, wind[holdout], power[holdout],
                                     data.training_capacity_kw(power[train])))
    models, cap, n = fit(cfg, wind, power)
    trees = models["LightGBM"].booster_.dump_model()["tree_info"]
    bundle = dict(grid=list(GRID), cap_kw=cap, samples=n, train_end=str((stop-timedelta(days=1)).date()),
                  trees=[compact_tree(t["tree_structure"]) for t in trees],
                  spline=compact_spline(models["Spline"]), calibration=confidence.calibrate(history))
    return bundle, cfg, models, data.training_capacity_kw(power)


def predict(summary):
    target = datetime.fromisoformat(summary["primary_target"]).date()
    uv = tomorrow_uv(summary, target)
    if uv is None:
        return None
    model, _, _, _ = build_model()
    if target-timedelta(days=1) <= datetime.fromisoformat(model["train_end"]).date():
        raise ValueError("Forecast target overlaps the fitting window")
    curves = api.curves(model, uv)
    gap = confidence.difference(*curves.values())
    return dict(curves=curves, samples=model["samples"], trainEnd=model["train_end"],
                confidence=confidence.reliability(model["calibration"], gap), disagreement=round(gap, 3),
                generated=datetime.now(data.SITE_TZ).isoformat())

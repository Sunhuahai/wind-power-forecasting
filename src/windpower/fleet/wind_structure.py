"""Measure directional structure in within-farm wind differences on training folds only."""
from datetime import datetime, time
import json

import numpy as np

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.fleet.data import read_scada_matrix
from windpower.fleet.evaluation import calendar_block_indices
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.experiment_training import training_oof_schedule
from windpower.fleet.features import STEPS_PER_HOUR, fleet_hourly_wind
from windpower.fleet.ifs_ens_archive import load_ifs_context
from windpower.fleet.wind_audit import BASELINE


def direction_profile(uv, nacelle, folds):
    """Project turbine deviations on predicted speed and vector, never on future SCADA."""
    fleet = fleet_hourly_wind(nacelle)
    if uv.shape != (*fleet.shape, 2):
        raise ValueError("Expected one forecast vector for each fleet hour")
    hourly = nacelle.reshape(*fleet.shape, STEPS_PER_HOUR, -1).mean(axis=2)
    deviations = hourly - fleet[..., None]
    valid = np.isfinite(fleet) & np.isfinite(uv).all(axis=-1)
    speed = np.linalg.norm(uv, axis=-1)
    features = np.stack((np.ones_like(speed), speed, uv[..., 0], uv[..., 1]), axis=-1)
    errors = []
    previous = 0
    for fold in folds:
        bounds = (fold.training.start, fold.training.stop, fold.prediction.start, fold.prediction.stop)
        a, b, first, last = (n // STEPS_PER_DAY for n in bounds)
        if (any(n % STEPS_PER_DAY for n in bounds) or not 0 <= a < b < first < last <= len(fleet)
                or first < previous):
            raise ValueError("Require chronological whole-day folds with a gap")
        previous = last
        keep = valid[a:b]
        if not keep.any():
            raise ValueError("No usable training hours")
        x, y = features[a:b][keep], deviations[a:b][keep]
        target = deviations[first:last]
        residuals = [target]
        for k in (1, 2, 4):
            coef = np.linalg.lstsq(x[:, :k], y, rcond=None)[0]
            residuals.append(target - features[first:last, :, :k] @ coef)
        mse = np.square(np.stack(residuals, axis=2)).mean(axis=-1)
        errors.append(np.where(valid[first:last, :, None], mse, np.nan))
    return np.concatenate(errors)


def summarize(errors):
    counts = np.isfinite(errors[..., 0]).sum(axis=1)
    if not counts.sum():
        raise ValueError("No complete held-out hours")
    daily = np.nansum(errors, axis=1)
    rmse = np.sqrt(daily.sum(axis=0) / counts.sum())
    draws = calendar_block_indices(len(errors), 7, 2000, 20261203)
    samples = counts[draws].sum(axis=1)
    interval = None
    if len(errors) > 7 and samples.min() > 0:
        boot = np.sqrt(daily[draws].sum(axis=1) / samples[:, None])
        interval = np.quantile(boot[:, 3] - boot[:, 2], [.025, .975]).tolist()
    return {"days": len(errors), "hours": int(counts.sum()),
            "rmse_ms": dict(zip(("zero", "station_mean", "speed", "speed_uv"), rmse.tolist(), strict=True)),
            "uv_minus_speed_ci95_ms": interval}


def main():
    cfg = parse_experiment_config(BASELINE.read_bytes())
    data = cfg.document["data"]
    first, end = cfg.windows.train_start, cfg.windows.train_end_exclusive
    obs, grid = read_scada_matrix(data["scada"] | {"turbines": data["turbines"]},
                                  datetime.combine(first, time.min), datetime.combine(end, time.min),
                                  ("nacelle_wind_speed_ms",), all_partitions=True)
    ens, _ = load_ifs_context(data["ifs_ens"]["snapshot"], grid, first, end, 1)
    folds = training_oof_schedule(cfg, 30, 19)
    errors = direction_profile(ens[:, 6:30, :2], obs[..., 0], folds)
    print(json.dumps(summarize(errors), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

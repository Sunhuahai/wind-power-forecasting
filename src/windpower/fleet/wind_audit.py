"""Compare pinned D+1 winds against the same complete validation fleet hours."""
from __future__ import annotations

import argparse
from datetime import date, datetime, time
import json
from pathlib import Path

import numpy as np

from windpower.fleet.data import DAY, load_gfs, read_scada_matrix
from windpower.fleet.evaluation import calendar_block_indices
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.features import fleet_hourly_wind, local_ifs_wind
from windpower.fleet.ifs_ens_archive import load_ifs_context
from windpower.fleet.ifs_oper_archive import VALIDATION_STOP, load_oper_context

BASELINE = Path("configs/experiments/v6_d1_01_ifs_ens_spatial_3x3.json")


def wind_scores(observed, forecasts):
    """Use one mask and the same seven-day calendar draws for all RMSE differences."""
    if (observed.ndim != 2 or observed.shape[1] != 24 or "ifs_ens" not in forecasts
            or any(values.shape != observed.shape for values in forecasts.values())):
        raise ValueError("Expected aligned daily winds and IFS ENS")
    valid = np.isfinite(observed)
    for values in forecasts.values():
        valid &= np.isfinite(values)
    if not valid.any():
        raise ValueError("No common observed and forecast hours")
    draws = calendar_block_indices(len(valid), 7, 2000, 20261203)
    counts = valid.sum(axis=1)[draws].sum(axis=1)

    def bootstrap(values):
        daily = np.where(valid, (values - observed)**2, 0.).sum(axis=1)
        return np.sqrt(daily[draws].sum(axis=1) / counts)

    enough = len(valid) > 7 and (counts > 0).all()
    reference = forecasts["ifs_ens"]
    baseline = bootstrap(reference) if enough else None
    scores = {}
    for name, values in forecasts.items():
        errors = (values - observed)[valid]
        scores[name] = {
            "forecast_hours": int(np.isfinite(values).sum()),
            "mae_ms": float(abs(errors).mean()), "rmse_ms": float(np.sqrt(np.mean(errors**2))),
            "bias_ms": float(errors.mean()),
            "rmse_difference_vs_ifs_ens_ci95_ms": (
                np.quantile(bootstrap(values) - baseline, [.025, .975]).tolist() if enough else None
            ),
        }
    return {"expected_hours": valid.size, "observed_hours": int(np.isfinite(observed).sum()),
            "common_hours": int(valid.sum()), "common_complete_days": int(valid.all(axis=1).sum()),
            "scores": scores}


def audit_wind(first, stop, snapshots, backend):
    cfg = parse_experiment_config(BASELINE.read_bytes())
    left, right = cfg.windows.splits(False)["validation"]
    if not left <= first < stop <= min(right, VALIDATION_STOP):
        raise ValueError("Only validation target days may be scored")
    data = cfg.document["data"]
    # One extra day beyond the trailing 28 days covers the D-1 08:00 cutoff.
    history = first - 29 * DAY
    start, end = datetime.combine(first, time.min), datetime.combine(stop, time.min)
    scada = data["scada"] | {"turbines": data["turbines"]}
    observations, grid = read_scada_matrix(
        scada, datetime.combine(history, time.min), end, ("nacelle_wind_speed_ms",),
        all_partitions=scada["partition"] is None,
    )
    wind = observations[..., 0]
    ens, _ = load_ifs_context(data["ifs_ens"]["snapshot"], grid, history, stop, 1)
    gfs, _ = load_gfs(data["gfs"]["snapshot"], grid, start, end, cycle=18, allow_missing=True,
                       variables=["wind_speed_100m"])
    days = (stop - first).days
    forecasts = {
        "ifs_ens": ens[-days:, 6:30, 2],
        "ifs_ens_local": local_ifs_wind(ens, wind)[-days:, 6:30, 0],
        "gfs_18z": gfs.reshape(days, 24),
    }
    for model, snapshot in snapshots.items():
        context = load_oper_context(snapshot, grid, first, stop, model, backend=backend)
        forecasts[f"{model}_12z"] = context[:, 6:30, 2]
    return {"first": first.isoformat(), "stop_exclusive": stop.isoformat(),
            "baseline_config_sha256": cfg.sha256, "snapshots": snapshots,
            **wind_scores(fleet_hourly_wind(wind)[-days:], forecasts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=date.fromisoformat, default=date(2025, 10, 20))
    parser.add_argument("--stop", type=date.fromisoformat, default=VALIDATION_STOP)
    parser.add_argument("--backend", choices=("file", "timescale"), default="timescale")
    parser.add_argument("--ifs", metavar="SHA256")
    parser.add_argument("--aifs-single", metavar="SHA256")
    args = parser.parse_args()
    snapshots = {k: v for k, v in (("ifs", args.ifs), ("aifs-single", args.aifs_single)) if v}
    print(json.dumps(audit_wind(args.first, args.stop, snapshots, args.backend), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

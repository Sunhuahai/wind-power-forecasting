"""Compare pinned D+1 winds against the same complete validation fleet hours."""
from __future__ import annotations

import argparse
from datetime import date, datetime, time
import json
from pathlib import Path

import numpy as np

from windpower.fleet.data import DAY, load_gfs, read_scada_matrix
from windpower.fleet.evaluation import calendar_block_indices, paired_rows
from windpower.fleet.experiment_comparison import hourly_power_errors
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.experiment_training import RETRAIN_SCHEDULES, site_wind_schedule
from windpower.fleet.features import fleet_hourly_wind, local_ifs_wind
from windpower.fleet.ifs_ens_archive import load_ifs_context, load_ifs_graph_context, load_ifs_spatial_context
from windpower.fleet.ifs_oper_archive import VALIDATION_STOP, load_oper_context
from windpower.fleet.site_wind import fit_site_wind

BASELINE = Path("configs/experiments/v6_d1_01_ifs_ens_spatial_3x3.json")
ANALOGUE = BASELINE.with_name("v9_d1_01_ifs_local_wind.json")


def wind_scores(observed, forecasts):
    """Use one mask and the same seven-day calendar draws for all RMSE differences."""
    if (observed.ndim != 2 or observed.shape[1] != 24 or "ifs_ens" not in forecasts
            or any(values.shape != observed.shape for values in forecasts.values())):
        raise ValueError("Expected aligned daily winds and IFS ENS")
    valid = paired_rows(observed, forecasts)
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


def paired_improvements(wind_base, wind_new, power_base, power_new):
    """Compare reductions in absolute hourly errors on a single calendar mask."""
    if (wind_base.ndim != 2 or wind_base.shape[1] != 24 or
            any(v.shape != wind_base.shape for v in (wind_new, power_base, power_new))):
        raise ValueError("Expected aligned hourly error panels")
    valid = np.isfinite(wind_base) & np.isfinite(wind_new) & np.isfinite(power_base) & np.isfinite(power_new)
    if not valid.any():
        raise ValueError("No common wind and power hours")
    draws = calendar_block_indices(len(valid), 7, 2000, 20261203)

    def total(v):
        daily = np.where(valid, v, 0.).sum(axis=1)
        return np.r_[daily.sum(), daily[draws].sum(axis=1)]

    counts = total(1.)

    def correlation(x, y):
        # Centre first to keep the daily sufficient statistics numerically stable.
        x = x - x[valid].mean()
        y = y - y[valid].mean()
        sx, sy = total(x), total(y)
        cov = counts * total(x * y) - sx * sy
        denom = np.sqrt(np.maximum(counts * total(x * x) - sx * sx, 0.)) * np.sqrt(
            np.maximum(counts * total(y * y) - sy * sy, 0.))
        values = np.divide(cov, denom, out=np.full_like(cov, np.nan), where=denom > 0)
        interval = len(valid) > 7 and np.isfinite(values).all()
        return {"r": float(values[0]) if np.isfinite(values[0]) else None,
                "ci95": np.quantile(values[1:], [.025, .975]).tolist() if interval else None}

    wind_gain = abs(wind_base) - abs(wind_new)
    power_gain = abs(power_base) - abs(power_new)
    improved = valid & (wind_gain > 0)
    return {
        "common_hours": int(valid.sum()), "wind_improved_hours": int(improved.sum()),
        "both_improved_hours": int((improved & (power_gain > 0)).sum()),
        "baseline_signed_errors": correlation(wind_base, power_base),
        "baseline_absolute_errors": correlation(abs(wind_base), abs(power_base)),
        "candidate_absolute_errors": correlation(abs(wind_new), abs(power_new)),
        "absolute_error_reductions": correlation(wind_gain, power_gain),
    }


def audit_wind(first, stop, snapshots, *, site_config=None, power_runs=None):
    cfg = parse_experiment_config(BASELINE.read_bytes())
    left, right = cfg.windows.splits(False)["validation"]
    if not left <= first < stop <= min(right, VALIDATION_STOP):
        raise ValueError("Only validation target days may be scored")
    data = cfg.document["data"]
    # One extra day beyond the trailing 28 days covers the D-1 08:00 cutoff.
    history = first - 29 * DAY
    if site_config:
        site = parse_experiment_config(site_config.read_bytes())
        source = site.document["data"]
        if (not source.get("ifs_ens", {}).get("site_wind_model") or site.windows != cfg.windows
                or any(source[key] != data[key] for key in ("scada", "turbines"))
                or source["ifs_ens"]["snapshot"] != data["ifs_ens"]["snapshot"]):
            raise ValueError("Site wind audit requires the same fleet, IFS snapshot and dates as V6")
        history = site.windows.train_start
    start, end = datetime.combine(first, time.min), datetime.combine(stop, time.min)
    scada = data["scada"] | {"turbines": data["turbines"]}
    risk = site_config and source["ifs_ens"]["site_wind_model"]["params"].get("low_power_risk")
    fields = ("nacelle_wind_speed_ms", "grid_active_power_kw") if risk else ("nacelle_wind_speed_ms",)
    observations, grid = read_scada_matrix(
        scada, datetime.combine(history, time.min), end, fields,
        all_partitions=scada["partition"] is None,
    )
    wind = observations[..., 0]
    ens, _ = load_ifs_context(data["ifs_ens"]["snapshot"], grid, history, stop, 1)
    gfs, _ = load_gfs(data["gfs"]["snapshot"], grid, start, end, cycle=18, allow_missing=True,
                       variables=["wind_speed_100m"])
    days = (stop - first).days
    analogue = local_ifs_wind(ens, wind)
    forecasts = {
        "ifs_ens": ens[-days:, 6:30, 2],
        "ifs_ens_local": analogue[-days:, 6:30, 0],
        "gfs_18z": gfs.reshape(days, 24),
    }
    if site_config:
        spatial, _ = load_ifs_spatial_context(data["ifs_ens"]["snapshot"], grid, history, stop, 1)
        outer = RETRAIN_SCHEDULES[site.document["retrain_mode"]](site, stop)
        settings = source["ifs_ens"]["site_wind_model"]
        tile = None
        if settings["type"] == "graph":
            tile, _ = load_ifs_graph_context(data["ifs_ens"]["snapshot"], grid, history, stop)
        corrected, _ = fit_site_wind(np.concatenate((ens, spatial), axis=-1), analogue, wind,
                                      site_wind_schedule(site, outer), settings, wind_grid=tile,
                                      power=observations[..., 1] if risk else None)
        forecasts["site_wind"] = corrected[-days:, 6:30, 0]
    for model, snapshot in snapshots.items():
        context = load_oper_context(snapshot, grid, first, stop, model)
        forecasts[f"{model}_12z"] = context[:, 6:30, 2]
    observed = fleet_hourly_wind(wind)[-days:]
    report = wind_scores(observed, forecasts)
    if power_runs is not None:
        candidate = site if site_config else parse_experiment_config(ANALOGUE.read_bytes())
        base_power, new_power = hourly_power_errors(power_runs, (cfg, candidate), first, stop)
        corrected_wind = forecasts["site_wind" if site_config else "ifs_ens_local"]
        observed = np.where(paired_rows(observed, forecasts), observed, np.nan)
        report["paired_power"] = {
            "candidate": candidate.document["experiment_id"],
            **paired_improvements(forecasts["ifs_ens"] - observed, corrected_wind - observed,
                                   base_power, new_power),
        }
    return {"first": first.isoformat(), "stop_exclusive": stop.isoformat(),
            "baseline_config_sha256": cfg.sha256, "snapshots": snapshots,
            **({"site_config_sha256": site.sha256} if site_config else {}),
            **report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=date.fromisoformat, default=date(2025, 10, 20))
    parser.add_argument("--stop", type=date.fromisoformat, default=VALIDATION_STOP)
    parser.add_argument("--ifs", metavar="SHA256")
    parser.add_argument("--aifs-single", metavar="SHA256")
    parser.add_argument("--site-config", type=Path, help="Include a chronological local wind model")
    parser.add_argument("--power-runs", type=Path, help="Pair V6 with the site model (default V9) under this runs root")
    args = parser.parse_args()
    snapshots = {k: v for k, v in (("ifs", args.ifs), ("aifs-single", args.aifs_single)) if v}
    print(json.dumps(audit_wind(args.first, args.stop, snapshots, site_config=args.site_config,
                                power_runs=args.power_runs), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

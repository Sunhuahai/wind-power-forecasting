"""Validate next-day ten-turbine power forecasts using PostgreSQL inputs."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from subprocess import check_output

import numpy as np

from windpower.data.scada_grid import STEP
from windpower.fleet.data import load_gfs, read_scada
from windpower.fleet.evaluation import compare_days, power_bands, score_fleet_policy_proxy
from windpower.fleet.features import curve_inputs, fill_context, prior_state
from windpower.fleet.models import fit_curves, fit_tree

PROTOCOL = Path("configs/fleet_d1_gfs_database.json")


def run():
    protocol = json.loads(PROTOCOL.read_text())
    paths = {key: Path(protocol[key + "_protocol"]) for key in ("scada", "curve", "state", "tree")}
    settings = {key: json.loads(path.read_text()) for key, path in paths.items()}
    cfg = settings["scada"]
    start, validation, end = (
        datetime.fromisoformat(cfg[key]) for key in ("train_start", "validation_start", "validation_end")
    )
    cutoff = (datetime.fromisoformat(protocol["fit_end_exclusive"]) - start) // STEP
    left = (validation - start) // STEP
    power, state, grid = read_scada(cfg, start, end)
    weather, weather_hash = load_gfs(protocol["gfs_snapshot"], grid, start, end,
                                     cycle=protocol["gfs_cycle_utc"])
    base = curve_inputs(power, weather)
    train = np.isfinite(base[:cutoff]).all(axis=1) & np.isfinite(power[:cutoff])
    with_state = fill_context(
        np.column_stack((base, prior_state(power, state, settings["state"]["state_windows"]))),
        base, train, cutoff,
    )
    predictions = {}
    for name, inputs in (("curve", base), ("state_curve", with_state)):
        fitted, n = fit_curves(inputs, power, cutoff, left, len(power), [2], settings["curve"])
        if n != int(train.sum()):
            raise ValueError("Curve fits must use identical training rows")
        predictions[name] = fitted[2]
    capacity = float(np.nanmax(power[:cutoff]))
    tree = fit_tree(with_state, power, train, left, len(power), capacity, settings["tree"]["tree"])
    predictions["state_curve_tree"] = (predictions["state_curve"] + tree) / 2
    if any(not np.array_equal(np.isfinite(values), np.isfinite(predictions["curve"]))
           for values in predictions.values()):
        raise ValueError("Validation prediction coverage differs")
    report = score_fleet_policy_proxy(power, predictions, left, validation, scale_end=cutoff)
    if not report["complete_days"]:
        raise ValueError("No complete common validation day")
    comparisons = {
        candidate: compare_days(report, "curve", settings["curve"]["uncertainty"], candidate=candidate)
        for candidate in ("state_curve", "state_curve_tree")
    }
    return dict(
        experiment=protocol["experiment"],
        git_commit=check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        config_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in (PROTOCOL, *paths.values())},
        archive_sha256=cfg["archive_sha256"], scada_partition=cfg["partition"],
        gfs_snapshot=protocol["gfs_snapshot"], gfs_cycle_utc=protocol["gfs_cycle_utc"],
        weather_sha256=weather_hash, gfs_hours=len(weather), train_points=int(train.sum()),
        fit_end_exclusive=protocol["fit_end_exclusive"], validation=report,
        power_bands=power_bands(power[left:], predictions, report["scale_kw"]),
        paired_days=comparisons, test_opened=False, GX_policy_accuracy=None,
    )


def main():
    print(json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False))

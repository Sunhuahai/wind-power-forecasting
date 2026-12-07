"""Compare separately archived IFS winds and their blend with delivered weather."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from subprocess import check_output

import numpy as np

from scripts.import_fleet_ifs_d1 import load_ifs
from scripts.run_fleet_d1_accuracy80 import fill_context, model_inputs, observed_state
from scripts.run_fleet_d1_cycle_turbines import wind_errors
from scripts.run_fleet_d1_wind_response import fit_tree, load_period, make_inputs
from scripts.run_fleet_day_ahead_curve import fit_curves, power_bands
from scripts.run_fleet_forecast_diagnostic import score_fleet_policy_proxy
from windpower.data.scada_grid import STEP

PROTOCOL = Path("configs/fleet_d1_ifs.json")


def run(archive):
    cfg = json.loads(PROTOCOL.read_text())
    ref = json.loads(Path(cfg["reference"]).read_text())
    settings = json.loads(Path(ref["reference_protocol"]).read_text())
    fleet = json.loads(Path(settings["base_protocol"]).read_text())
    curve = json.loads(Path(settings["curve_protocol"]).read_text())
    start, validation, end = [datetime.fromisoformat(fleet[k])
                              for k in ("train_start", "validation_start", "validation_end")]
    cutoff = (datetime.fromisoformat(settings["fit_end_exclusive"]) - start) // STEP
    left = (validation - start) // STEP
    ifs, weather_hash = load_ifs(start, end)
    archive_hash, power, weather, extra = load_period(
        archive, fleet, start, end, dict(settings, weather_columns=ref["weather_columns"]),
    )
    state = observed_state(archive, fleet, start, end)
    base, original = make_inputs(power, weather, extra[:, :2], settings)
    train = np.isfinite(base[:cutoff]).all(axis=1) & np.isfinite(power[:cutoff])
    capacity = float(np.nanmax(power[:cutoff]))
    before, dual = model_inputs(original, extra, ifs[:, :2], power, state, ref)
    before, dual = [fill_context(x, base, train, cutoff) for x in (before, dual)]
    # IFS includes 10 m wind. The same-structure curve gets a neutral gust contrast.
    ifs_only = make_inputs(power, ifs[:, :2], np.column_stack((ifs[:, 2], ifs[:, 0])), settings)[1]
    ifs_only = fill_context(ifs_only, base, train, cutoff)

    curves = {}
    for name, inputs in (("delivered", before), ("dual", dual), ("ifs_only", ifs_only)):
        result, n = fit_curves(inputs, power, cutoff, left, len(power), [2], curve)
        if n != int(train.sum()):
            raise RuntimeError("IFS model training coverage differs")
        curves[name] = result[2]
    original_tree = fit_tree(before, power, train, left, len(power), capacity, settings["tree"])
    dual_tree = fit_tree(dual, power, train, left, len(power), capacity, settings["tree"])
    previous = (curves["delivered"] + original_tree) / 2
    dual_mix = (curves["dual"] + dual_tree) / 2
    forecasts = dict(previous_development_best=previous, ifs_only_curve=curves["ifs_only"],
                     dual_weather_curve=curves["dual"], dual_weather_tree=dual_tree,
                     dual_weather_mix=dual_mix, previous_and_dual=(previous + dual_mix) / 2)
    if any(not np.array_equal(np.isfinite(values), np.isfinite(previous)) for values in forecasts.values()):
        raise RuntimeError("IFS model validation coverage differs")
    report = score_fleet_policy_proxy(power, forecasts, left, validation, scale_end=cutoff)
    best = max(report["models"], key=lambda name: report["models"][name]["mean_daily_accuracy"])
    compare = wind_errors(state, weather, ifs[:, :2], cutoff, left)
    wind = {"n": compare["n"], "delivered": compare["12Z"], "ifs": compare["18Z"]}
    return dict(experiment=cfg["experiment"], git_commit=check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                archive_sha256=archive_hash, ifs_sha256=weather_hash, train_points=n,
                config_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
                best_candidate=best, validation_target_met=report["models"][best]["mean_daily_accuracy"] >= cfg["target"],
                calibrated_wind_errors=wind, validation=report,
                power_bands=power_bands(power[left:], forecasts, report["scale_kw"]),
                test_opened=False, GX_policy_accuracy=None,
                archive_receipt_verified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), ensure_ascii=False, indent=2, allow_nan=False))

"""Fit a ten-turbine wind response curve and select loss weights on past days."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from windpower.data.scada_grid import STEP, STEPS_PER_DAY
from windpower.fleet.data import load_delivery
from windpower.fleet.evaluation import compare_days, power_bands, score_fleet_policy_proxy
from windpower.fleet.features import curve_inputs
from windpower.fleet.models import fit_curves, score

PROTOCOL = Path("configs/fleet_day_ahead_curve.json")


def select_exponent(inputs, power, start, protocol):
    exponents = protocol["inverse_denominator_exponents"]
    accuracy_sums = dict.fromkeys(exponents, 0.0)
    folds = []
    for begin, end in protocol["inner_windows"]:
        date = datetime.fromisoformat(begin)
        left = (date - start) // STEP
        right = (datetime.fromisoformat(end) - start) // STEP
        cutoff = left - protocol["fit_gap_days"] * STEPS_PER_DAY
        predictions, fit_points = fit_curves(inputs, power, cutoff, left, right, exponents, protocol)
        report = score_fleet_policy_proxy(power[:right], predictions, left, date, scale_end=cutoff)
        if not report["complete_days"]:
            raise ValueError(f"No comparable complete days in training fold {begin}")
        scores = {}
        for exponent, model in report["models"].items():
            accuracy_sums[exponent] += model["mean_daily_accuracy"] * report["complete_days"]
            scores[exponent] = dict(mean_daily_accuracy=model["mean_daily_accuracy"],
                                    passing_days=model["passing_days"])
        folds.append(dict(start=begin, end_exclusive=end, fit_end_exclusive=str(start + cutoff * STEP),
                          fit_points=fit_points, complete_days=report["complete_days"],
                          scale_kw=report["scale_kw"], scores=scores))
    n_days = sum(fold["complete_days"] for fold in folds)
    means = {exponent: total / n_days for exponent, total in accuracy_sums.items()}
    winner = max(exponents, key=lambda exponent: (means[exponent], -exponent))
    return dict(exponent=winner, complete_days=n_days, mean_daily_accuracy=means, folds=folds)


def run(path):
    protocol = json.loads(PROTOCOL.read_text())
    cfg = json.loads(Path(protocol["base_protocol"]).read_text())
    start, validation, end = (
        datetime.fromisoformat(cfg[key]) for key in ("train_start", "validation_start", "validation_end")
    )
    split = (validation - start) // STEP
    cutoff = split - protocol["fit_gap_days"] * STEPS_PER_DAY
    digest, turbine_power, weather = load_delivery(path, cfg, start, end)
    shared_weather = weather[cfg["turbines"][0]]
    if any(not np.array_equal(grid, shared_weather, equal_nan=True) for grid in weather.values()):
        raise ValueError("The registered curve requires shared 100m weather across all ten turbines")
    power = np.sum(list(turbine_power.values()), axis=0)
    inputs = curve_inputs(power, shared_weather)
    selection = select_exponent(inputs[:cutoff], power[:cutoff], start, protocol)
    chosen = selection["exponent"]
    curves, fit_points = fit_curves(inputs, power, cutoff, split, len(power),
                                    sorted({0, chosen}), protocol)
    predictions = {"curve_unweighted": curves[0], "curve_selected": curves[chosen]}
    comparators = {"prior_ridge": split, "cutoff_matched_ridge": cutoff}
    for name, fit_stop in comparators.items():
        individual = []
        for turbine, grid in turbine_power.items():
            _, pred = score(grid, weather[turbine], split, fit_stop=fit_stop)
            individual.append(pred["history_forecast"])
        predictions[name] = np.sum(individual, axis=0)
    report = score_fleet_policy_proxy(power, predictions, split, validation, scale_end=cutoff)
    selected = report["models"]["curve_selected"]
    retained = bool(report["complete_days"]) and all(
        selected["mean_daily_accuracy"] > report["models"][name]["mean_daily_accuracy"]
        and selected["passing_days"] > report["models"][name]["passing_days"] for name in comparators
    )
    return dict(
        experiment=protocol["experiment"], archive_sha256=digest,
        split={key: cfg[key] for key in ("train_start", "validation_start", "validation_end")},
        curve_fit_end_exclusive=str(start + cutoff * STEP), curve_fit_points=fit_points,
        selection=selection, GX_day_ahead_proxy=report,
        validation_power_bands=power_bands(power[split:], predictions, report["scale_kw"]),
        uncertainty=protocol["uncertainty"],
        comparisons={name: compare_days(report, name, protocol["uncertainty"]) for name in comparators},
        retained_as_research_candidate=retained, availability_verified=False,
        GX_policy_accuracy=None, GX_ultra_short_policy_accuracy=None, test_opened=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), ensure_ascii=False, indent=2, allow_nan=False))

"""Fit a ten-turbine wind response curve and select loss weights on past days."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer, StandardScaler

from scripts.run_fleet_forecast_diagnostic import (
    POWER_LAG, STEPS_PER_HOUR, load_delivery, score, score_fleet_policy_proxy,
)
from windpower.data.scada_grid import STEP, STEPS_PER_DAY
from windpower.evaluation.paired import calendar_block_indices
from windpower.evaluation.scada_scores import basic_metrics

PROTOCOL = Path("configs/fleet_day_ahead_curve.json")


def curve_inputs(power, weather):
    """Only timestamp, target-hour forecast and the 48h-old fleet sum enter X."""
    targets = np.arange(len(power))
    speed, direction = weather[targets // STEPS_PER_HOUR].T
    angle = np.deg2rad(direction)
    phase = 2 * np.pi * (targets % STEPS_PER_DAY) / STEPS_PER_DAY
    history = np.full(len(power), np.nan)
    history[POWER_LAG:] = power[:-POWER_LAG]
    return np.column_stack((speed, speed * np.sin(angle), speed * np.cos(angle),
                            history, np.sin(phase), np.cos(phase)))


def fit_curves(inputs, power, fit_stop, eval_start, eval_end, exponents, protocol, *, policy_reference=None,
               include_training=False):
    if not 0 < fit_stop <= eval_start < eval_end <= len(inputs) or len(power) != len(inputs):
        raise ValueError("Invalid fit and evaluation boundaries")
    x_train, y_train = inputs[:fit_stop], power[:fit_stop]
    reference = y_train if policy_reference is None else policy_reference[:fit_stop]
    train = np.isfinite(x_train).all(axis=1) & np.isfinite(y_train) & np.isfinite(reference)
    predict_start = 0 if include_training else eval_start
    available = np.isfinite(inputs[predict_start:eval_end]).all(axis=1)
    if not train.any() or not available[eval_start-predict_start:].any():
        raise ValueError("No usable training rows or forecast inputs")
    capacity = np.max(reference[np.isfinite(reference)])
    if capacity <= 0:
        raise ValueError("A positive training capacity proxy is required")
    x_train, y_train = x_train[train], y_train[train]
    spline = SplineTransformer(
        n_knots=protocol["curve_quantile_knots"], degree=protocol["curve_degree"],
        knots="quantile", extrapolation="constant", include_bias=False,
    )
    train_design = np.column_stack((spline.fit_transform(x_train[:, :1]), x_train[:, 1:]))
    scaler = StandardScaler()
    train_design = scaler.fit_transform(train_design)
    x_eval = inputs[predict_start:eval_end][available]
    eval_design = np.column_stack((spline.transform(x_eval[:, :1]), x_eval[:, 1:]))
    eval_design = scaler.transform(eval_design)

    denominator = np.maximum(reference[train] / capacity, 0.2)
    predictions = {}
    for exponent in exponents:
        weights = denominator ** (-exponent)
        model = Ridge(alpha=protocol["ridge_alpha"])
        model.fit(train_design, y_train, sample_weight=weights / weights.mean())
        forecast = np.full(eval_end - predict_start, np.nan)
        forecast[available] = model.predict(eval_design)
        predictions[exponent] = forecast
    return predictions, int(train.sum())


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


def compare_days(report, comparator, settings, *, candidate="curve_selected"):
    scores = [day["proxy_accuracy"] for day in report["days"]]
    delta = np.array([row[candidate] - row[comparator] if row else np.nan for row in scores])
    indices = calendar_block_indices(len(scores), settings["calendar_block_days"],
                                    settings["replicates"], settings["seed"])
    sampled = delta[indices]
    counts = np.isfinite(sampled).sum(axis=1)
    draws = np.nansum(sampled[counts > 0], axis=1) / counts[counts > 0]
    passed = np.array([[row[name] >= report["threshold"] for name in (comparator, candidate)]
                       for row in scores if row], dtype=bool).reshape(-1, 2)
    return dict(
        mean_accuracy_difference=float(np.nanmean(delta)) if len(passed) else None,
        accuracy_difference_95pct=np.quantile(draws, [0.025, 0.975]).tolist() if len(draws) else None,
        bootstrap_draws_with_scores=len(draws), improved_days=int((delta > 0).sum()),
        newly_passing_days=int((~passed[:, 0] & passed[:, 1]).sum()),
        newly_failing_days=int((passed[:, 0] & ~passed[:, 1]).sum()),
    )


def power_bands(actual, predictions, scale_kw):
    """Descriptive raw errors for the same paired targets as overall MAE/RMSE."""
    paired = np.isfinite(actual)
    for values in predictions.values():
        paired &= np.isfinite(values)
    bands = {
        "below_20pct": actual < 0.2 * scale_kw,
        "20_to_below_80pct": (actual >= 0.2 * scale_kw) & (actual < 0.8 * scale_kw),
        "at_least_80pct": actual >= 0.8 * scale_kw,
    }
    result = {}
    for name, band in bands.items():
        mask = paired & band
        result[name] = dict(n=int(mask.sum()), metrics_mw={
            model: basic_metrics(actual[mask] / 1000, values[mask] / 1000)
            for model, values in predictions.items() if mask.any()
        })
    return result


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), ensure_ascii=False, indent=2, allow_nan=False))

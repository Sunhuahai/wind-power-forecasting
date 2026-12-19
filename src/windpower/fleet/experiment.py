"""Run a self-contained fleet experiment and publish its evaluation artifacts."""
from __future__ import annotations

import hashlib
import json
import os
import platform
from datetime import UTC, datetime, time, timedelta
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl

from windpower.data.scada_grid import STEP, STEP_MINUTES, STEPS_PER_DAY
from windpower.fleet.data import (
    D1_CUTOFF, GFS_CONTEXT_HOURS, SCADA_MECHANICAL_COLUMNS, SCADA_STATUS_FIELDS, SITE_TZ, confirmed_coordinates,
    load_gfs, load_gfs_day_context, load_medium_gfs, read_scada_matrix, scada_status_abnormal_mask,
    training_capacity_kw,
)
from windpower.fleet.evaluation import GX_RULE
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.experiment_evaluation import (
    ARTIFACT_VERSION, FLEET_KEY, SCORE_SCOPE, prediction_grid, score_experiment_split,
)
from windpower.fleet.experiment_products import MEDIUM_LEADS, ULTRA_LEADS, fit_ultra_short
from windpower.fleet.experiment_training import (
    DayAheadForecast, RETRAIN_SCHEDULES, fit_day_ahead, site_wind_schedule, training_oof_schedule,
)
from windpower.fleet.features import cross_source_wind, fleet_hourly_wind, local_ifs_wind, rolling_scada_physics
from windpower.fleet.gefs_ens_archive import load_gefs_context
from windpower.fleet.gfs_density import load_density_context
from windpower.fleet.gfs_laf import load_laf_context
from windpower.fleet.gfs_spatial import load_spatial_context, load_upwind_lag_context
from windpower.fleet.ifs_ens_archive import context_coverage, load_ifs_context, load_ifs_graph_context, load_ifs_spatial_context
from windpower.fleet.ifs_oper_archive import load_oper_context
from windpower.fleet.rolling_residual_ema import apply_residual_ema, fit_residual_damping
from windpower.fleet.rolling_weather import (
    load_rolling_gefs, load_rolling_gfs_spatial, load_rolling_ifs, load_rolling_ifs_spatial, load_rolling_weather,
)
from windpower.fleet.runners import source_commit
from windpower.fleet.site_wind import fit_site_wind
from windpower.fleet.turbine_ratings import rating_metadata
from windpower.fleet.ultra_joint import turbine_displacements_km

def _load_power(data, start, stop, use_online):
    scada = data["scada"]
    cfg = {"archive_sha256": scada["archive_sha256"], "partition": scada["partition"], "turbines": data["turbines"]}
    fields = ("grid_active_power_kw", "generating_h") if use_online else ("grid_active_power_kw",)
    observations, grid = read_scada_matrix(cfg, start, stop, fields,
                                           all_partitions=scada["partition"] is None)
    online = observations[:, :, 1] if use_online else None
    if online is not None:
        online = np.where(np.isfinite(online) & (online >= 0), (online > 0).astype(float), np.nan)
    return observations[:, :, 0], grid, online


def _transformer_context(gfs, grid, first, stop, lead, digest):
    channels = []
    groups = (("spatial_context_leads", load_spatial_context), ("laf_context_leads", load_laf_context),
              ("density_context_leads", load_density_context))
    for key, load in groups:
        if lead in gfs.get(key, ()):
            extra, source_hash = load(gfs["snapshot"], grid, first, stop, lead)
            digest = hashlib.sha256((digest + source_hash).encode()).hexdigest()
            channels.append(extra)
    return (np.concatenate(channels, axis=-1) if channels else None), digest


def _ensemble_context(data, grid, first, stop, lead, digest, *, gfs_context=None):
    channels, audit = [], {}
    sources = (("ifs_ens", load_ifs_context, "ifs_ens_coverage"),
               ("ifs_ens", load_ifs_spatial_context, "ifs_ens_spatial_coverage"),
               ("gefs_ens", load_gefs_context, "gefs_ens_coverage"))
    for source, load, coverage_key in sources:
        settings = data.get(source)
        if settings is None or lead not in settings["context_leads"]:
            continue
        if load is load_ifs_spatial_context and not settings.get("spatial_context", False):
            continue
        features, source_hash = load(settings["snapshot"], grid, first, stop, lead)
        digest = hashlib.sha256((digest + source_hash).encode()).hexdigest()
        channels.append(features)
        audit[coverage_key] = context_coverage(features)
    if ifs := data.get("ifs_ens"):
        if ifs.get("cross_source_physics", False) and lead in ifs["context_leads"]:
            if gfs_context is None:
                raise ValueError("Cross-source wind requires aligned GFS 18Z context")
            physics = cross_source_wind(gfs_context, channels[0], channels[-1] if "gefs_ens" in data else None)
            channels.append(physics)
            audit["cross_source_wind_coverage"] = context_coverage(physics)
    return (np.concatenate(channels, axis=-1) if channels else None), digest, audit


def _target_coverage(known):
    return {"expected_days": len(known), "complete_days": int(known.all(axis=1).sum()),
            "expected_target_hours": known.size, "covered_target_hours": int(known.sum())}


def _bounded_oper_delta(oper, ensemble_weather):
    """Reconstruct deterministic 12Z wind as a bounded deviation around the ENS mean."""
    if (oper.ndim != 3 or oper.shape[-1] != 3 or ensemble_weather.ndim != 3
            or ensemble_weather.shape[-1] < 6 or oper.shape[:2] != ensemble_weather.shape[:2]):
        raise ValueError("Bounded operational 12Z requires aligned 3-channel 12Z and six ENS statistics")
    mean = ensemble_weather[..., :3]
    spread = ensemble_weather[..., 3]
    width = (ensemble_weather[..., 5] - ensemble_weather[..., 4]) / 2.5631
    fallback = np.where(np.isfinite(width) & (width > 0), width, 1e-3)
    scale = np.where(np.isfinite(spread) & (spread > 0), spread, fallback)
    delta = np.where(np.isfinite(oper), oper - mean, 0.0)
    bounded = mean + scale[..., None] * np.tanh(delta / scale[..., None])
    return np.where(np.isfinite(mean), bounded, np.nan)


AIFS_CAUSAL_DEBIAS_LOOKBACK_DAYS = 28
AIFS_CAUSAL_DEBIAS_MIN_VALID_DAYS = 14


AIFS_CAUSAL_DEBIAS_MIN_VARIANCE = 0.25
AIFS_CAUSAL_DEBIAS_SLOPE_BOUNDS = (0.5, 1.5)


def _causal_debias_oper(oper, observed_wind, start, stop, windows, mode="scalar",
                        causal_debias_mode="window_mean"):
    """Debias operational 12Z wind speed with fleet nacelle errors strictly before the issue cutoff.

    Each target day only sees historical hourly pairs from the trailing 28 days
    ending before D-1 08:45 local time, and needs at least 14 valid days.
    ``scalar`` keeps the historical additive correction. ``affine`` fits an OLS
    line on the same causal window with a low-variance fallback to scalar and a
    physical slope guardrail whose matched intercept preserves the window mean.
    ``window_mean`` keeps the original equal-weight 28-day rectangular window.
    ``dab`` uses a causal exponentially forgetting daily-mean residual state
    with the same 14-day cold-start threshold.
    """
    if mode not in ("scalar", "affine"):
        raise ValueError("Causal 12Z debias mode must be 'scalar' or 'affine'")
    if causal_debias_mode not in ("window_mean", "dab"):
        raise ValueError("causal_debias_mode must be 'window_mean' or 'dab'")
    days = (stop - start).days
    if (oper.ndim != 3 or oper.shape != (days, len(GFS_CONTEXT_HOURS), 3)
            or observed_wind.ndim != 2 or len(observed_wind) != days * STEPS_PER_DAY):
        raise ValueError("Expected daily AIFS 12Z contexts and aligned ten-minute nacelle winds")
    hourly_observed = fleet_hourly_wind(observed_wind)
    aifs_speed = oper[:, 6:30, 2]
    flat_aifs = aifs_speed.reshape(-1)
    flat_observed = hourly_observed.reshape(-1)
    residual = flat_observed - flat_aifs
    biases = np.full(days, np.nan)
    slopes = np.full(days, np.nan)
    intercepts = np.full(days, np.nan)
    valid_days = np.zeros(days, dtype=int)
    valid_hours = np.zeros(days, dtype=int)
    if causal_debias_mode == "dab":
        # Daily means of clipped hourly residuals, restricted to the causal cutoff of each target day.
        clipped = np.where(np.isfinite(residual), np.clip(residual, -3.0, 3.0), np.nan).reshape(days, 24)
        forgetting = 1.0 / 28.0
        minimum = AIFS_CAUSAL_DEBIAS_MIN_VALID_DAYS
        for day in range(days):
            cutoff = (day - 1) * 24 + D1_CUTOFF.hour
            day_means = []
            seen_hours = 0
            if cutoff > 0:
                for previous in range(max(0, day - 1)):
                    values = clipped[previous]
                    finite = np.isfinite(values)
                    if finite.any():
                        day_means.append(float(values[finite].mean()))
                        seen_hours += int(finite.sum())
                if day >= 1:
                    hours = min(24, max(0, cutoff - (day - 1) * 24))
                    if hours > 0:
                        values = clipped[day - 1, :hours]
                        finite = np.isfinite(values)
                        if finite.any():
                            day_means.append(float(values[finite].mean()))
                            seen_hours += int(finite.sum())
            valid_days[day] = len(day_means)
            valid_hours[day] = seen_hours
            if len(day_means) < minimum:
                bias = 0.0
            elif len(day_means) == minimum:
                bias = float(np.mean(day_means[:minimum]))
            else:
                bias = float(np.mean(day_means[:minimum]))
                for daily_mean in day_means[minimum:]:
                    bias = (1.0 - forgetting) * bias + forgetting * daily_mean
            biases[day] = bias
            slopes[day] = 1.0
            intercepts[day] = bias
    else:
        for day in range(days):
            # Complete hours strictly before local D-1 08:45 (08:00 is the last full hour).
            cutoff = (day - 1) * 24 + D1_CUTOFF.hour
            if cutoff <= 0:
                continue
            left = max(0, cutoff - AIFS_CAUSAL_DEBIAS_LOOKBACK_DAYS * 24)
            window = np.arange(left, cutoff)
            finite = np.isfinite(residual[window])
            if not finite.any():
                continue
            days_seen = np.unique(window[finite] // 24).size
            valid_days[day] = int(days_seen)
            valid_hours[day] = int(finite.sum())
            if days_seen < AIFS_CAUSAL_DEBIAS_MIN_VALID_DAYS:
                continue
            if mode == "scalar":
                bias = float(residual[window][finite].mean())
                biases[day] = bias
                slopes[day] = 1.0
                intercepts[day] = bias
                continue
            valid = window[finite]
            x = flat_aifs[valid]
            y = flat_observed[valid]
            mean_x = float(x.mean())
            mean_y = float(y.mean())
            biases[day] = mean_y - mean_x
            variance = float(np.mean((x - mean_x) ** 2))
            if variance < AIFS_CAUSAL_DEBIAS_MIN_VARIANCE:
                slope = 1.0
                intercept = float(np.mean(y - x))
            else:
                covariance = float(np.mean((x - mean_x) * (y - mean_y)))
                slope = float(np.clip(covariance / variance, *AIFS_CAUSAL_DEBIAS_SLOPE_BOUNDS))
                intercept = mean_y - slope * mean_x
            slopes[day] = slope
            intercepts[day] = intercept
    corrected = oper.copy()
    for day in range(days):
        if not np.isfinite(intercepts[day]):
            continue
        speed = oper[day, 6:30, 2]
        finite = np.isfinite(speed)
        if mode == "scalar":
            new_speed = np.where(finite, np.maximum(0., speed + biases[day]), np.nan)
        else:
            new_speed = np.where(finite, np.maximum(0., slopes[day] * speed + intercepts[day]), np.nan)
        positive = finite & (speed > 0.)
        scale = np.zeros_like(speed)
        np.divide(new_speed, speed, out=scale, where=positive)
        for channel in (0, 1):
            corrected[day, 6:30, channel] = np.where(
                finite, np.where(positive, oper[day, 6:30, channel] * scale, 0.), np.nan)
        corrected[day, 6:30, 2] = np.where(finite, np.where(positive, new_speed, 0.), np.nan)
    by_split = {}
    for split in ("train", "validation"):
        left = max(start, datetime.fromisoformat(windows[f"{split}_start"]).date())
        right = min(stop, datetime.fromisoformat(windows[f"{split}_end_exclusive"]).date())
        if left >= right:
            continue
        extent = slice((left - start).days, (right - start).days)
        values = biases[extent]
        applied = values[np.isfinite(values)]
        slope_values = slopes[extent]
        applied_slopes = slope_values[np.isfinite(slope_values)]
        intercept_values = intercepts[extent]
        applied_intercepts = intercept_values[np.isfinite(intercept_values)]
        by_split[split] = {
            "days": len(values), "applied_days": int(applied.size),
            "mean_bias_ms": float(applied.mean()) if applied.size else None,
            "mean_slope": float(applied_slopes.mean()) if applied_slopes.size else None,
            "min_slope": float(applied_slopes.min()) if applied_slopes.size else None,
            "max_slope": float(applied_slopes.max()) if applied_slopes.size else None,
            "mean_intercept": float(applied_intercepts.mean()) if applied_intercepts.size else None,
        }
    applied = biases[np.isfinite(biases)]
    applied_slopes = slopes[np.isfinite(slopes)]
    applied_intercepts = intercepts[np.isfinite(intercepts)]
    audit = {
        "mode": mode,
        "causal_debias_mode": causal_debias_mode,
        "lookback_days": AIFS_CAUSAL_DEBIAS_LOOKBACK_DAYS,
        "minimum_valid_days": AIFS_CAUSAL_DEBIAS_MIN_VALID_DAYS,
        "start": start.isoformat(), "stop_exclusive": stop.isoformat(),
        "applied_days": int(applied.size),
        "mean_bias_ms": float(applied.mean()) if applied.size else None,
        "min_bias_ms": float(applied.min()) if applied.size else None,
        "max_bias_ms": float(applied.max()) if applied.size else None,
        "mean_slope": float(applied_slopes.mean()) if applied_slopes.size else None,
        "min_slope": float(applied_slopes.min()) if applied_slopes.size else None,
        "max_slope": float(applied_slopes.max()) if applied_slopes.size else None,
        "mean_intercept": float(applied_intercepts.mean()) if applied_intercepts.size else None,
        "by_split": by_split,
        "daily_bias_ms": [float(value) if np.isfinite(value) else None for value in biases],
        "daily_slope": [float(value) if np.isfinite(value) else None for value in slopes],
        "daily_intercept": [float(value) if np.isfinite(value) else None for value in intercepts],
        "valid_days": valid_days.tolist(),
        "valid_hours": valid_hours.tolist(),
    }
    return corrected, audit


# Backward-compatible alias for the original AIFS-only entry point.
_causal_debias_aifs = _causal_debias_oper


WALE_LAF_LOOKBACK_DAYS = 28
WALE_LAF_MIN_VALID_DAYS = 14
WALE_LAF_ALPHA = 0.5
WALE_LAF_ENS_WEIGHT = 0.5
WALE_LAF_SUBSOURCE_BOUNDS = (0.15, 0.35)


def _wale_laf_daily_weights(aifs_12z, aifs_18z, observed_hourly, *, issue_days_before=1):
    """Causal inverse-MSE weights for AIFS 12Z/18Z inside the LAF target blend.

    The ENS anchor stays fixed at 0.5. The two AIFS sources share the remaining
    0.5 via a shrunk, floor/ceiling-guarded minimum-variance solution fitted only
    on common complete hourly residuals before each target day's issue cutoff.
    """
    if (aifs_12z.ndim != 3 or aifs_18z.ndim != 3 or aifs_12z.shape[1:] != aifs_18z.shape[1:]
            or aifs_12z.shape[-1] < 3 or observed_hourly.shape != (len(aifs_12z), 24)):
        raise ValueError("WALE LAF weighting requires aligned AIFS 12Z/18Z contexts and fleet hourly wind")
    days = len(observed_hourly)
    residual12 = observed_hourly - aifs_12z[:, 6:30, 2]
    residual18 = observed_hourly - aifs_18z[:, 6:30, 2]
    weights = np.full((days, 2), 0.25, dtype=float)
    valid_days = np.zeros(days, dtype=int)
    regularizer = np.eye(2) * 1e-4
    equal = np.array([0.5, 0.5], dtype=float)
    for day in range(days):
        cutoff = (day - issue_days_before) * 24 + D1_CUTOFF.hour
        if cutoff <= 0:
            continue
        left = max(0, cutoff - WALE_LAF_LOOKBACK_DAYS * 24)
        indices = np.arange(left, cutoff)
        day_index, hour_index = np.divmod(indices, 24)
        e12 = residual12[day_index, hour_index]
        e18 = residual18[day_index, hour_index]
        valid = np.isfinite(e12) & np.isfinite(e18)
        count_days = int(np.unique(day_index[valid]).size)
        valid_days[day] = count_days
        if count_days < WALE_LAF_MIN_VALID_DAYS or int(valid.sum()) < 2:
            continue
        errors = np.column_stack((e12[valid], e18[valid]))
        covariance = (errors.T @ errors) / len(errors) + regularizer
        inverse = np.linalg.inv(covariance)
        ones = np.ones(2, dtype=float)
        denominator = float(ones @ inverse @ ones)
        if not np.isfinite(denominator) or denominator <= 0:
            continue
        optimal = inverse @ ones / denominator
        optimal = np.clip(optimal, 0.0, 1.0)
        if optimal.sum() <= 0:
            optimal = equal.copy()
        else:
            optimal = optimal / optimal.sum()
        shrunk = WALE_LAF_ALPHA * equal + (1.0 - WALE_LAF_ALPHA) * optimal
        aifs_weights = WALE_LAF_ENS_WEIGHT * shrunk
        aifs_weights = np.clip(aifs_weights, *WALE_LAF_SUBSOURCE_BOUNDS)
        weights[day] = aifs_weights
    return weights, valid_days


def _local_wind_correction(data, grid, ensemble_weather, power, start, stop, lead, site_windows, weather_hash,
                           *, aifs_wind=None, aifs_wind_12z=None, aifs_wind_18z=None):
    """Attach causal analogue or site-wind corrections issued ``lead`` days before target days."""
    scada = data["scada"]
    cutoff = stop - timedelta(days=lead + 1) + timedelta(hours=D1_CUTOFF.hour) - STEP
    wind, _ = read_scada_matrix(scada | {"turbines": data["turbines"]}, start, stop,
                                ("nacelle_wind_speed_ms",), all_partitions=scada["partition"] is None,
                                scada_cutoff=cutoff)
    # The six ENS point statistics always precede the optional spatial channels.
    local_input = ensemble_weather[..., :6]
    audit = {}
    blend_mode = data["ifs_ens"].get("local_wind_aifs_blend", False)
    if blend_mode:
        if blend_mode in ("laf", "laf_wale"):
            sources = [source for source in (aifs_wind_12z, aifs_wind_18z) if source is not None]
            if not sources:
                raise ValueError("Local wind AIFS LAF blending requires debiased AIFS wind")
            for source in sources:
                if source.shape != (len(ensemble_weather), len(GFS_CONTEXT_HOURS), 3):
                    raise ValueError("Local wind AIFS blending requires aligned daily AIFS wind")
            if blend_mode == "laf_wale" and (aifs_wind_12z is None or aifs_wind_18z is None):
                raise ValueError("Local wind AIFS WALE blending requires both debiased AIFS 12Z and 18Z wind")
            local_input = local_input.copy()
            target = local_input[:, 6:30, :3].copy()
            aifs12 = aifs_wind_12z[:, 6:30, :3] if aifs_wind_12z is not None else None
            aifs18 = aifs_wind_18z[:, 6:30, :3] if aifs_wind_18z is not None else None
            finite12 = (np.isfinite(aifs12).all(axis=-1) if aifs12 is not None
                        else np.zeros(target.shape[:2], dtype=bool))
            finite18 = (np.isfinite(aifs18).all(axis=-1) if aifs18 is not None
                        else np.zeros(target.shape[:2], dtype=bool))
            both = finite12 & finite18
            only12 = finite12 & ~finite18
            only18 = finite18 & ~finite12
            blended = target.copy()
            if blend_mode == "laf":
                if both.any():
                    blended[both] = (0.5 * target[both] + 0.25 * aifs12[both] + 0.25 * aifs18[both])
                audit["local_wind_aifs_blend"] = "laf"
            else:
                observed_hourly = fleet_hourly_wind(wind[..., 0])
                daily_weights, valid_days = _wale_laf_daily_weights(
                    aifs_wind_12z, aifs_wind_18z, observed_hourly, issue_days_before=lead,
                )
                if both.any():
                    blend_both = (0.5 * target + daily_weights[:, 0][:, None, None] * aifs12
                                  + daily_weights[:, 1][:, None, None] * aifs18)
                    blended[both] = blend_both[both]
                audit["local_wind_aifs_blend"] = "laf_wale"
                audit["local_wind_aifs_wale"] = {
                    "alpha": WALE_LAF_ALPHA, "ens_weight": WALE_LAF_ENS_WEIGHT,
                    "subsource_bounds": list(WALE_LAF_SUBSOURCE_BOUNDS),
                    "lookback_days": WALE_LAF_LOOKBACK_DAYS,
                    "minimum_valid_days": WALE_LAF_MIN_VALID_DAYS,
                    "daily_weights": [[float(w12), float(w18)] for w12, w18 in daily_weights],
                    "daily_valid_days": valid_days.tolist(),
                }
            if only12.any():
                blended[only12] = 0.5 * target[only12] + 0.5 * aifs12[only12]
            if only18.any():
                blended[only18] = 0.5 * target[only18] + 0.5 * aifs18[only18]
            local_input[:, 6:30, :3] = blended
        else:
            if aifs_wind is None:
                raise ValueError("Local wind AIFS blending requires debiased AIFS wind")
            if aifs_wind.shape != (len(ensemble_weather), len(GFS_CONTEXT_HOURS), 3):
                raise ValueError("Local wind AIFS blending requires aligned daily AIFS wind")
            local_input = local_input.copy()
            ens_target = local_input[:, 6:30, :3]
            aifs_target = aifs_wind[:, 6:30, :3]
            finite = np.isfinite(aifs_target).all(axis=-1, keepdims=True)
            local_input[:, 6:30, :3] = np.where(finite, 0.5 * ens_target + 0.5 * aifs_target, ens_target)
            audit["local_wind_aifs_blend"] = True
    kernel = data["ifs_ens"].get("local_wind_kernel", "hard")
    if kernel == "hard":
        local = local_ifs_wind(local_input, wind[..., 0], issue_days_before=lead)
    else:
        local = local_ifs_wind(local_input, wind[..., 0], issue_days_before=lead, kernel=kernel)
        audit["local_wind_kernel"] = kernel
    if settings := data["ifs_ens"].get("site_wind_model"):
        tile = None
        if settings["type"] == "graph":
            tile, tile_hash = load_ifs_graph_context(data["ifs_ens"]["snapshot"], grid, start.date(), stop.date())
            weather_hash = hashlib.sha256((weather_hash + tile_hash).encode()).hexdigest()
        local, records = fit_site_wind(ensemble_weather, local, wind[..., 0], site_windows, settings,
                                       wind_grid=tile, power=power, issue_days_before=lead)
        audit["site_wind_folds"] = records
        audit["site_wind_sha256"] = _numeric_digest(local)
        weather_hash = hashlib.sha256((weather_hash + audit["site_wind_sha256"]).encode()).hexdigest()
    audit["ifs_local_wind_coverage"] = context_coverage(local)
    audit["nacelle_sha256"] = _numeric_digest(wind)
    weather_hash = hashlib.sha256((weather_hash + audit["nacelle_sha256"]).encode()).hexdigest()
    return np.concatenate((ensemble_weather, local), axis=-1), weather_hash, audit


def _load_day_ahead(data: dict, start, stop, *, use_online=False, use_context=False, site_windows=(),
                    use_observed_wind=False, gfs_upwind_lag=False):
    power, grid, online = _load_power(data, start, stop, use_online)
    observed_wind = None
    if (use_observed_wind or data.get("aifs_single_12z_causal_debias", False)
            or data.get("aifs_single_18z_causal_debias", False)
            or data.get("ifs_oper_12z_causal_debias", False)):
        scada = data["scada"]
        observations, _ = read_scada_matrix(scada | {"turbines": data["turbines"]}, start, stop,
                                            ("nacelle_wind_speed_ms",),
                                            all_partitions=scada["partition"] is None)
        observed_wind = observations[..., 0]
    gfs = data["gfs"]
    weather, weather_hash = load_gfs(gfs["snapshot"], grid, start, stop, cycle=gfs["cycle_utc"],
                                    allow_missing=gfs["allow_missing"], variables=gfs["variables"])
    context = None
    if use_context:
        context, context_hash = load_gfs_day_context(gfs["snapshot"], grid, start.date(), stop.date(),
                                                    cycle=gfs["cycle_utc"], dual_cycle=gfs.get("dual_cycle", False))
        weather_hash = hashlib.sha256((weather_hash + context_hash).encode()).hexdigest()
    spatial, weather_hash = _transformer_context(gfs, grid, start.date(), stop.date(), 1, weather_hash)
    ensemble_weather, weather_hash, audit = _ensemble_context(data, grid, start.date(), stop.date(), 1, weather_hash,
                                                               gfs_context=context)
    upwind_features = None
    if gfs_upwind_lag:
        upwind_features, upwind_hash = load_upwind_lag_context(
            gfs["snapshot"], grid, start.date(), stop.date(), 1)
        weather_hash = hashlib.sha256((weather_hash + upwind_hash).encode()).hexdigest()
        known = np.isfinite(upwind_features).all(axis=-1)[:, 6:30]
        audit["gfs_upwind_lag_coverage"] = _target_coverage(known)
    aifs_12z = None
    aifs_18z = None
    for source, model in (("ifs_oper_12z", "ifs"), ("aifs_single_12z", "aifs-single"),
                          ("aifs_single_18z", "aifs-single-18z")):
        snapshot = data.get(f"{source}_snapshot")
        if not snapshot:
            continue
        oper_kwargs = {}
        if data.get("oper_12z_scalar_speed_interp", False):
            oper_kwargs["scalar_speed_interp"] = True
            audit["oper_12z_scalar_speed_interp"] = True
        if source == "ifs_oper_12z" and data.get("ifs_oper_12z_spatial_mean", False):
            oper_kwargs["spatial_mean_speed"] = True
            audit["ifs_oper_12z_spatial_mean"] = True
        oper = load_oper_context(snapshot, grid, start.date(), stop.date(), model, **oper_kwargs)
        # This source supplies only the target day, not the six-hour prefix and suffix.
        known = np.isfinite(oper[:, 6:30]).all(axis=-1)
        audit[f"{source}_coverage"] = _target_coverage(known)
        # Keep the gap day out of both denominators and expose sparse training history.
        windows = data["windows"]
        by_split = {}
        for split in ("train", "validation"):
            left = max(start, datetime.fromisoformat(windows[f"{split}_start"]))
            right = min(stop, datetime.fromisoformat(windows[f"{split}_end_exclusive"]))
            if left < right:
                by_split[split] = _target_coverage(known[(left - start).days:(right - start).days])
        audit[f"{source}_coverage_by_split"] = by_split
        if source == "ifs_oper_12z" and data.get("ifs_oper_12z_bounded_delta", False):
            oper = _bounded_oper_delta(oper, ensemble_weather)
            audit["ifs_oper_12z_bounded_delta"] = True
        if data.get(f"{source}_causal_debias", False):
            if observed_wind is None:
                raise ValueError(f"Causal {source} 12Z debias requires aligned observed nacelle wind")
            mode = (data.get("aifs_single_12z_causal_debias_mode", "scalar")
                    if source == "aifs_single_12z" else "scalar")
            debias_kwargs = {"mode": mode}
            if "causal_debias_mode" in data:
                debias_kwargs["causal_debias_mode"] = data["causal_debias_mode"]
            oper, debias_audit = _causal_debias_oper(
                oper, observed_wind, start.date(), stop.date(), data["windows"], **debias_kwargs,
            )
            audit[f"{source}_causal_debias"] = debias_audit
        if source == "aifs_single_12z":
            aifs_12z = oper
        elif source == "aifs_single_18z":
            aifs_18z = oper
        weather_hash = hashlib.sha256((weather_hash + snapshot).encode()).hexdigest()
        ensemble_weather = np.concatenate((ensemble_weather, oper), axis=-1)
    aifs_wind = None
    if aifs_18z is not None:
        if aifs_12z is None:
            aifs_wind = aifs_18z
        else:
            # Prefer the newer 18Z issue, falling back to 12Z on incomplete target hours.
            aifs_wind = aifs_18z.copy()
            missing = ~np.isfinite(aifs_18z).all(axis=-1)
            aifs_wind[missing] = aifs_12z[missing]
    elif aifs_12z is not None:
        aifs_wind = aifs_12z
    if data.get("ifs_ens", {}).get("local_wind_correction", False):
        blend_aifs = data["ifs_ens"].get("local_wind_aifs_blend", False)
        if blend_aifs and aifs_wind is None and blend_aifs not in ("laf", "laf_wale"):
            raise ValueError("Local wind AIFS blending requires debiased AIFS wind")
        ensemble_weather, weather_hash, local_audit = _local_wind_correction(
            data, grid, ensemble_weather, power, start, stop, 1, site_windows, weather_hash,
            aifs_wind=aifs_wind if blend_aifs else None,
            aifs_wind_12z=aifs_12z if blend_aifs in ("laf", "laf_wale") else None,
            aifs_wind_18z=aifs_18z if blend_aifs in ("laf", "laf_wale") else None)
        audit.update(local_audit)
    if upwind_features is not None:
        audit["_gfs_upwind_lag_features"] = upwind_features
    return power, weather, weather_hash, online, context, spatial, ensemble_weather, audit, observed_wind


def _available_output(path: Path) -> None:
    if path.is_symlink() or (path.exists() and (not path.is_dir() or any(path.iterdir()))):
        raise ValueError(f"Output already exists: {path}. Choose an empty --out-dir for this run.")


def _write_json(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _replay_forecast(cfg, source, power, data_hash, weather_hash):
    from windpower.fleet.experiment_comparison import _align, _fleet_forecast, _load_manifest

    manifest, registered = _load_manifest(source)
    if manifest.get("test_unlocked") or manifest["scored_splits"] != ["validation"]:
        raise ValueError("Evaluation replay requires a validation-only source")
    if any(cfg.document.get(key) != registered.document.get(key)
           for key in ("data", "task", "model", "features", "retrain_mode", "retrain_schedule")):
        raise ValueError("Evaluation replay must preserve its source modeling configuration")
    if (data_hash, weather_hash) != (manifest["data_sha256"], manifest["weather_sha256"]):
        raise ValueError("Local SCADA or GFS differs from the source run")
    first, stop = cfg.windows.splits(False)["validation"]
    turbines = cfg.document["data"]["turbines"]
    grid = prediction_grid(turbines, first, stop)
    actual, estimate = _align(source, "validation", grid, first, stop, len(turbines))
    period = slice((first - cfg.windows.train_start).days * STEPS_PER_DAY,
                   (stop - cfg.windows.train_start).days * STEPS_PER_DAY)
    if not np.array_equal(actual, power[period], equal_nan=True):
        raise ValueError("Frozen predictions are paired with different SCADA observations")
    values = np.full_like(power, np.nan)
    values[period] = estimate
    fleet = None
    if manifest.get("fleet_prediction_source"):
        fleet = np.full(len(power), np.nan)
        fleet[period] = _fleet_forecast(source, manifest, actual, estimate, "validation", first, stop)
    return DayAheadForecast(values, fleet, manifest["fits"]), manifest


def _shape_guard(power, weather, cfg, read_days):
    n_turbines = len(cfg.document["data"]["turbines"])
    if power.shape != (read_days * STEPS_PER_DAY, n_turbines):
        raise ValueError("SCADA shape differs from the registered calendar and turbines")
    if weather is not None and weather.shape != (read_days * 24, len(cfg.document["data"]["gfs"]["variables"])):
        raise ValueError("GFS shape differs from the registered calendar and variables")


def _numeric_digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<f8", order="C").tobytes()).hexdigest()


def _load_ultra_inputs(cfg, grid, left, right):
    data, model = cfg.document["data"], cfg.document["model"]
    weather, weather_hash = None, None
    params = model["params"]
    assimilate = params.get("nacelle_gfs_assimilation", False)
    mechanics = params.get("scada_pitch_rotor", False)
    graph = params.get("advection_graph_attn", False)
    ifs_rolling = data.get("ifs_ens_rolling_snapshot")
    options, audit = {}, {}
    if gfs := data.get("gfs"):
        horizons = np.asarray(ULTRA_LEADS) // STEP_MINUTES
        if assimilate:
            weather, weather_hash, gfs_reference = load_rolling_weather(
                gfs["snapshot"], grid, left, right, horizons, assimilation=True,
            )
        else:
            weather, weather_hash = load_rolling_weather(gfs["snapshot"], grid, left, right, horizons)
    if assimilate or mechanics:
        scada = data["scada"]
        fields = (("nacelle_wind_speed_ms",) if assimilate else ()) + (SCADA_MECHANICAL_COLUMNS if mechanics else ())
        observations, _ = read_scada_matrix(scada | {"turbines": data["turbines"]}, left, right, fields,
                                           all_partitions=scada["partition"] is None)
        physical = rolling_scada_physics(nacelle=observations[..., 0] if assimilate else None,
                                        mechanics=observations[..., -4:] if mechanics else None)
        if assimilate:
            physical["gfs_reference"] = gfs_reference
        if ifs_rolling is not None:
            extra, reference, source_hash, *direction = load_rolling_ifs(
                ifs_rolling, grid, left, right, horizons, weather, include_direction=graph,
                quantiles=params.get("ifs_quantiles", False),
            )
            physical["ifs_reference"] = reference
            if cfg.document.get("product", {}).get("lead_blend", {}).get("uncertainty_alpha_gate", False):
                issue_spread = extra[..., 3]
                finite = np.isfinite(issue_spread)
                counts = finite.sum(axis=-1)
                options["ifs_spread"] = np.divide(
                    np.where(finite, issue_spread, 0.).sum(axis=-1), counts,
                    out=np.full(len(issue_spread), np.nan), where=counts > 0)
            weather = np.concatenate((weather, extra), axis=-1)
            weather_hash = hashlib.sha256((weather_hash + source_hash).encode()).hexdigest()
            known = np.isfinite(extra[..., :4]).all(axis=-1)
            audit["ifs_ens_rolling_coverage"] = {
                "covered_targets": int(known.sum()), "expected_targets": known.size,
                "covered_references": int(np.isfinite(reference).sum()), "expected_references": len(known),
            }
            if data.get("ifs_ens_rolling_spatial", False):
                spatial, source_hash = load_rolling_ifs_spatial(ifs_rolling, grid, left, right, horizons)
                weather = np.concatenate((weather, spatial), axis=-1)
                weather_hash = hashlib.sha256((weather_hash + source_hash).encode()).hexdigest()
                present = np.isfinite(spatial).all(axis=-1)
                audit["ifs_ens_rolling_spatial_coverage"] = {
                    "covered_targets": int(present.sum()), "expected_targets": present.size,
                }
            if graph:
                wind, = direction
                delivery = os.environ.get("WINDPOWER_FLEET_DELIVERY")
                if not delivery:
                    raise ValueError("Set WINDPOWER_FLEET_DELIVERY to the verified fleet delivery for advection geometry")
                if not np.isfinite(wind).all():
                    raise ValueError("Advection graph requires IFS wind direction at every rolling issue")
                coordinates = confirmed_coordinates(Path(delivery), scada | {"turbines": data["turbines"]})
                relative = turbine_displacements_km(coordinates, data["turbines"])
                options["advection"] = (wind, relative)
                audit["advection_geometry_sha256"] = _numeric_digest(relative)
        if params.get("gefs_rolling", False):
            gefs_snapshot = data.get("gefs_ens_rolling_snapshot")
            if not gefs_snapshot:
                raise ValueError("GEFS rolling requires a pinned gefs_ens_rolling_snapshot")
            extra_gefs, reference_gefs, source_hash = load_rolling_gefs(
                gefs_snapshot, grid, left, right, horizons, weather,
            )
            physical["gefs_reference"] = reference_gefs
            weather = np.concatenate((weather, extra_gefs), axis=-1)
            weather_hash = hashlib.sha256((weather_hash + source_hash).encode()).hexdigest()
            known = np.isfinite(extra_gefs[..., :4]).all(axis=-1)
            audit["gefs_rolling_coverage"] = {
                "covered_targets": int(known.sum()), "expected_targets": known.size,
                "covered_references": int(np.isfinite(reference_gefs).sum()), "expected_references": len(known),
            }
        options["physical"] = physical
    if gfs and gfs.get("rolling_spatial", False):
        spatial, source_hash = load_rolling_gfs_spatial(gfs["snapshot"], grid, left, right, horizons)
        weather = np.concatenate((weather, spatial), axis=-1)
        weather_hash = hashlib.sha256((weather_hash + source_hash).encode()).hexdigest()
        known = np.isfinite(spatial).all(axis=-1)
        audit["gfs_rolling_spatial_coverage"] = {
            "covered_targets": int(known.sum()), "expected_targets": known.size,
        }
    if params.get("curtailment_gating_enabled", False):
        scada = data["scada"]
        train_end = datetime.combine(cfg.windows.train_end_exclusive, time.min)
        observations, _ = read_scada_matrix(
            scada | {"turbines": data["turbines"]}, left, train_end, ("nacelle_wind_speed_ms",),
            all_partitions=scada["partition"] is None,
        )
        options["training_nacelle"] = observations[..., 0]
    return weather, weather_hash, options, audit


def calibrate_ultra_residual(config_path, receipt, *, half_life_hours=36.):
    """Fit damping from new forward-fold predictions made wholly inside training."""
    started = perf_counter()
    cfg = parse_experiment_config(config_path.read_bytes())
    config = cfg.document
    if config["task"] != "ultra_short" or config["product"].get("online_residual_ema") or half_life_hours <= 0.:
        raise ValueError("Residual calibration needs an uncorrected ultra-short config and a positive half life")
    windows = cfg.windows
    left, right = (datetime.combine(day, time.min) for day in (windows.train_start, windows.train_end_exclusive))
    power, grid, _ = _load_power(config["data"], left, right, False)
    _shape_guard(power, None, cfg, (right - left).days)
    weather, weather_hash, options, _ = _load_ultra_inputs(cfg, grid, left, right)
    folds = training_oof_schedule(cfg, 42, 2)
    forecasts = fit_ultra_short(cfg, power, folds, weather=weather, **options)
    period = slice(folds[0].prediction.start, folds[-1].prediction.stop)
    capacity = training_capacity_kw(power[folds[0].training].sum(axis=1))
    estimates = np.stack([forecasts[lead].turbines_kw[period] for lead in ULTRA_LEADS])
    damping, diagnostics = fit_residual_damping(power[period], estimates, np.asarray(ULTRA_LEADS) // STEP_MINUTES,
                                                capacity, half_life_hours)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    _write_json(receipt, {
        "source_config_sha256": cfg.sha256, "forecast_sha256": _numeric_digest(estimates),
        "scada_sha256": _numeric_digest(power), "weather_sha256": weather_hash,
        "half_life_hours": half_life_hours, "damping": damping, "fleet_capacity_kw": capacity,
        "elapsed_seconds": perf_counter() - started,
        "train_end_exclusive": windows.train_end_exclusive.isoformat(),
        "folds": [{"fit_end_exclusive": (left + timedelta(minutes=STEP_MINUTES * fold.training.stop)).isoformat(),
                   "forecast_start": (left + timedelta(minutes=STEP_MINUTES * fold.prediction.start)).isoformat(),
                   "forecast_end_exclusive": (left + timedelta(minutes=STEP_MINUTES * fold.prediction.stop)).isoformat()}
                  for fold in folds],
        **diagnostics,
    })
    return receipt


def _replay_ultra_residual(cfg, source, power, data_hash):
    from windpower.fleet.experiment_comparison import _align, _load_manifest

    manifest, registered = _load_manifest(source)
    config = cfg.document
    if (manifest["scored_splits"] != ["validation"] or manifest["test_unlocked"]
            or manifest["data_sha256"] != data_hash or manifest.get("fleet_prediction_source")):
        raise ValueError("Residual replay needs a validation-only turbine panel on the same SCADA archive")
    options = config["product"]["online_residual_ema"]
    base = {key: value for key, value in config.items() if key not in {"experiment_id", "product"}}
    reference = {key: value for key, value in registered.document.items() if key not in {"experiment_id", "product"}}
    product = {key: value for key, value in config["product"].items() if key != "online_residual_ema"}
    if base != reference or product != registered.document["product"]:
        raise ValueError("Residual replay must preserve the source experiment settings")
    first, stop = cfg.windows.splits(False)["validation"]
    turbines = config["data"]["turbines"]
    begin = (first - cfg.windows.train_start).days * STEPS_PER_DAY
    period = slice(begin, begin + (stop - first).days * STEPS_PER_DAY)
    raw = []
    for lead in ULTRA_LEADS:
        grid = prediction_grid(turbines, first, stop, task="ultra_short", lead=lead)
        actual, predicted = _align(source, "validation", grid, first, stop, len(turbines), lead=lead)
        if not np.array_equal(actual, power[period], equal_nan=True):
            raise ValueError("Frozen rolling forecasts use different observations")
        raw.append(predicted)
    corrected = apply_residual_ema(power[period], np.stack(raw), np.asarray(ULTRA_LEADS) // STEP_MINUTES,
                                   manifest["training_capacity_kw"]["fleet_sum_kw"], options["half_life_hours"],
                                   options["damping"])
    records = [{"online_residual_ema": options, "network_fits": 0, "initial_state": "zero"}]
    forecasts = {}
    for lead, predicted in zip(ULTRA_LEADS, corrected, strict=True):
        panel = np.full_like(power, np.nan)
        panel[period] = predicted
        forecasts[lead] = DayAheadForecast(panel, None, records)
    return forecasts, manifest


def _equal_weight_forecasts(cfg, directory, power, data_hash):
    """Average matched validation panels before scoring, with no fitted weights."""
    from windpower.fleet.experiment_comparison import _align, _load_manifest

    config = cfg.document
    sources = config["product"]["equal_weight_sources"]
    product = {k: v for k, v in config["product"].items() if k != "equal_weight_sources"}
    first, stop = cfg.windows.splits(False)["validation"]
    begin = (first - cfg.windows.train_start).days * STEPS_PER_DAY
    period = slice(begin, begin + (stop - first).days * STEPS_PER_DAY)
    turbines = config["data"]["turbines"]
    records = []
    weather_hash = None
    for index, name in enumerate(sources):
        source = directory / name
        manifest, registered = _load_manifest(source)
        other = registered.document
        if (manifest["scored_splits"] != ["validation"] or manifest["test_unlocked"]
                or manifest["data_sha256"] != data_hash or manifest.get("fleet_prediction_source")
                or other["experiment_id"] != name or other["product"] != product
                or any(other.get(k) != config.get(k) for k in ("data", "task", "features", "retrain_mode",
                                                               "retrain_schedule", "evaluation"))
                or (index == 0 and other["model"] != config["model"])
                or (index > 0 and other["model"]["type"] != "rolling_tree")):
            raise ValueError("Blend needs matched validation-only network and tree runs")
        if index and manifest["weather_sha256"] != weather_hash:
            raise ValueError("Weather snapshots differ across blend members")
        weather_hash = manifest["weather_sha256"]
        with (source / "predictions.parquet").open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        records.append({"experiment_id": name, "config_sha256": registered.sha256,
                        "predictions_sha256": digest, "weight": 1 / len(sources)})
    forecasts = {}
    for lead in ULTRA_LEADS:
        grid = prediction_grid(turbines, first, stop, task="ultra_short", lead=lead)
        members = []
        for name in sources:
            actual, predicted = _align(directory / name, "validation", grid, first, stop, len(turbines), lead=lead)
            if not np.array_equal(actual, power[period], equal_nan=True):
                raise ValueError("Blend observations differ from SCADA")
            if members and not np.array_equal(np.isfinite(members[0]), np.isfinite(predicted)):
                raise ValueError("Blend members must use the same prediction mask")
            members.append(predicted)
        panel = np.full_like(power, np.nan)
        panel[period] = np.mean(members, axis=0)
        forecasts[lead] = DayAheadForecast(panel, None, [{"equal_weight_sources": records}])
    return forecasts, weather_hash


def _product_forecasts(cfg, read_end, directory):
    config = cfg.document
    task, data = config["task"], config["data"]
    start = cfg.windows.train_start
    left, right = datetime.combine(start, time.min), datetime.combine(read_end, time.min)
    make_schedule = RETRAIN_SCHEDULES[config["retrain_mode"]]
    read_days = (read_end - start).days
    replay = None
    model = config["model"]
    estimators = (model, *model.get("ensemble", {}).get("members", ()))
    use_online = config["features"]["groups"].get("scada_lowdim_state", False) or any(
        estimator["type"] == "day_transformer" and "memory_hours" in estimator["params"] for estimator in estimators
    )
    use_context = any(estimator["type"] in {"day_transformer", "day_tide"} or estimator.get("cycle_evolution")
                      for estimator in estimators)
    use_observed_wind = any(
        (estimator.get("training_cleaning") or {}).get("mode") == "availability_curve" for estimator in estimators)
    if task == "day_ahead":
        schedule = make_schedule(cfg, read_end)
        (power, weather, weather_hash, online, context, spatial, ensemble_weather, audit,
         observed_wind) = _load_day_ahead(
            data, left, right, use_online=use_online, use_context=use_context,
            site_windows=site_wind_schedule(cfg, schedule), use_observed_wind=use_observed_wind,
            gfs_upwind_lag=config["features"]["groups"].get("gfs_upwind_lag_features", False),
        )
        upwind_features = audit.pop("_gfs_upwind_lag_features", None) if audit else None
        _shape_guard(power, weather, cfg, read_days)
        status_panel = None
        status_audit = None
        status_estimators = (model, *model.get("ensemble", {}).get("members", ()))
        if any(estimator.get("scada_status_downweight") is not None for estimator in status_estimators):
            max_training_stop = max(window.training.stop for window in schedule)
            if max_training_stop <= 0:
                raise ValueError("SCADA status downweight requires non-empty training windows")
            status_end = left + timedelta(minutes=STEP_MINUTES * max_training_stop)
            scada = data["scada"]
            observations, _ = read_scada_matrix(
                scada | {"turbines": data["turbines"]}, left, status_end, SCADA_STATUS_FIELDS,
                all_partitions=scada["partition"] is None,
            )
            mask = scada_status_abnormal_mask(observations)
            if mask.ndim != 2 or mask.shape[1] != len(data["turbines"]):
                raise ValueError("SCADA status mask must align with registered turbines")
            status_panel = np.zeros((read_days * STEPS_PER_DAY, len(data["turbines"])), dtype=bool)
            if len(mask) > len(status_panel):
                raise ValueError("SCADA status observations exceed the registered time grid")
            status_panel[:len(mask)] = mask
            registered_stop = min((cfg.windows.train_end_exclusive - start).days * STEPS_PER_DAY, len(mask))
            status_factor = next(
                estimator["scada_status_downweight"] for estimator in status_estimators
                if estimator.get("scada_status_downweight") is not None)
            status_audit = {
                "loaded_start": left.isoformat(),
                "loaded_end_exclusive": status_end.isoformat(),
                "factor": float(status_factor),
                "abnormal_points": int(mask.sum()),
                "total_points": int(mask.size),
                "abnormal_share": float(mask.mean()) if mask.size else 0.,
                "registered_training_abnormal_points": int(mask[:registered_stop].sum()),
                "registered_training_total_points": int(mask[:registered_stop].size),
                "registered_training_abnormal_share": (
                    float(mask[:registered_stop].mean()) if registered_stop else 0.),
                "by_turbine": {
                    name: {"abnormal_points": int(mask[:, index].sum()),
                           "total_points": int(len(mask)),
                           "abnormal_share": float(mask[:, index].mean()) if len(mask) else 0.}
                    for index, name in enumerate(data["turbines"])
                },
            }
        if source := config["evaluation"].get("replay_from"):
            forecast, replay = _replay_forecast(cfg, directory / source, power, _numeric_digest(power), weather_hash)
        else:
            fit_kwargs = {"online": online, "observed_wind": observed_wind,
                          "sequence_weather": context, "spatial_weather": spatial, "ifs_weather": ensemble_weather}
            if upwind_features is not None:
                fit_kwargs["upwind_lag_features"] = upwind_features
            if status_panel is not None:
                fit_kwargs["status_abnormal"] = status_panel
            forecast = fit_day_ahead(cfg, power, weather, schedule, **fit_kwargs)
        if audit:
            forecast.fits[0].update(audit)
        if status_audit is not None:
            forecast.fits[0]["scada_status_downweight"] = status_audit
        forecasts = {0: forecast}
    else:
        power, grid, online = _load_power(data, left, right, use_online)
        _shape_guard(power, None, cfg, read_days)
        if task == "ultra_short":
            if "equal_weight_sources" in config["product"]:
                forecasts, weather_hash = _equal_weight_forecasts(cfg, directory, power, _numeric_digest(power))
            elif ema := config["product"].get("online_residual_ema"):
                forecasts, replay = _replay_ultra_residual(cfg, directory / ema["source_run"], power, _numeric_digest(power))
                weather_hash = replay["weather_sha256"]
            else:
                weather, weather_hash, options, audit = _load_ultra_inputs(cfg, grid, left, right)
                forecasts = fit_ultra_short(cfg, power, make_schedule(cfg, read_end), weather=weather, **options)
                if audit:
                    next(iter(forecasts.values())).fits[0].update(audit)
        else:
            forecasts, weather_digests = {}, {}
            gfs = data["gfs"]
            ifs = data.get("ifs_ens")
            for lead in MEDIUM_LEADS:
                weather, weather_digests[lead] = load_medium_gfs(
                    gfs["snapshot"], grid, left, right, cycle=gfs["cycle_utc"], lead_day=lead,
                    variables=gfs["variables"], allow_missing=gfs["allow_missing"],
                )
                _shape_guard(power, weather, cfg, read_days)
                context = None
                if use_context:
                    context, context_hash = load_gfs_day_context(
                        gfs["snapshot"], grid, start, read_end, cycle=gfs["cycle_utc"],
                        dual_cycle=gfs.get("dual_cycle", False), lead_day=lead,
                    )
                    weather_digests[lead] = hashlib.sha256((weather_digests[lead] + context_hash).encode()).hexdigest()
                spatial, weather_digests[lead] = _transformer_context(
                    gfs, grid, start, read_end, lead, weather_digests[lead],
                )
                ensemble_weather, weather_digests[lead], audit = _ensemble_context(
                    data, grid, start, read_end, lead, weather_digests[lead], gfs_context=context,
                )
                schedule = make_schedule(cfg, read_end, additional_gap_days=lead - 1)
                if (ensemble_weather is not None and ifs and ifs.get("local_wind_correction", False)
                        and lead in ifs["context_leads"]):
                    site_windows = site_wind_schedule(cfg, schedule, issue_days_before=lead)
                    ensemble_weather, weather_digests[lead], local_audit = _local_wind_correction(
                        data, grid, ensemble_weather, power, left, right, lead, site_windows,
                        weather_digests[lead])
                    audit = {**(audit or {}), **local_audit}
                forecasts[lead] = fit_day_ahead(cfg, power, weather, schedule, online=online, issue_days_before=lead,
                                                sequence_weather=context, spatial_weather=spatial,
                                                ifs_weather=ensemble_weather)
                if audit:
                    forecasts[lead].fits[0].update(audit)
            weather_hash = hashlib.sha256(json.dumps(weather_digests).encode()).hexdigest()
    return power, forecasts, weather_hash, online, _numeric_digest(power), replay


def _series_frame(grid, split, actual, forecast, lead, task):
    frame = grid.with_columns(
        pl.lit(split).alias("split"),
        pl.Series("actual_kw", actual, nan_to_null=True),
        pl.Series("prediction_kw", forecast, nan_to_null=True),
    )
    return frame if task == "day_ahead" else frame.with_columns(pl.lit(lead).alias("lead"))


def run_experiment(config_path: Path, out_dir: Path | None = None, *, unlock_test: bool = False) -> Path:
    started_at = datetime.now(UTC)
    timer = perf_counter()
    cfg = parse_experiment_config(config_path.read_bytes())
    config = cfg.document
    task = config["task"]
    mode = config["retrain_mode"]
    if mode not in RETRAIN_SCHEDULES:
        raise ValueError(f"Retrain mode {mode} is reserved by the schema; the scheduler supports static and expanding")
    out_dir = out_dir if out_dir is not None else Path("runs") / config["experiment_id"]
    _available_output(out_dir)
    commit = source_commit()
    replay_from = (config["evaluation"].get("replay_from")
                   or config.get("product", {}).get("online_residual_ema", {}).get("source_run"))
    if unlock_test and config.get("product", {}).get("equal_weight_sources"):
        raise ValueError("Frozen equal-weight comparisons are validation-only")
    if replay_from and (unlock_test or replay_from == config["experiment_id"]):
        raise ValueError("Evaluation replay requires a different validation-only experiment")

    splits = cfg.windows.splits(unlock_test)
    read_end = list(splits.values())[-1][1]
    start = cfg.windows.train_start
    data = config["data"]
    power, forecasts, weather_hash, online, data_hash, replay_manifest = _product_forecasts(cfg, read_end, out_dir.parent)
    turbines = data["turbines"]
    capacity_end = cfg.windows.train_end_exclusive
    if task == "medium_term":
        earliest_cutoff_day = cfg.windows.validation_start - timedelta(days=cfg.windows.gap_days + MEDIUM_LEADS[-1] - 1)
        capacity_end = min(capacity_end, earliest_cutoff_day)
    training = power[:(capacity_end - start).days * STEPS_PER_DAY]
    capacities = {
        "per_turbine": {name: training_capacity_kw(values) for name, values in zip(turbines, training.T, strict=True)},
        "fleet_sum_kw": training_capacity_kw(training.sum(axis=1)),
    }
    metrics, days, prediction_frames, fleet_frames = {}, [], [], []
    cycle = data.get("gfs", {}).get("cycle_utc", 18)
    ensemble = config["model"].get("ensemble")
    fleet_source = "ensemble" if ensemble else config["model"].get("fleet_head")
    for split, (first, stop) in splits.items():
        period = slice((first - start).days * STEPS_PER_DAY, (stop - start).days * STEPS_PER_DAY)
        actual, lead_metrics = power[period], {}
        for lead, forecast in forecasts.items():
            predicted = forecast.turbines_kw[period]
            fleet_estimate = forecast.fleet_kw[period] if forecast.fleet_kw is not None else None
            score, daily = score_experiment_split(actual, predicted, turbines, first, split, capacities,
                                                 config["evaluation"], cycle, fleet_forecast=fleet_estimate, task=task, lead=lead)
            if online_calibration := next(
                (record["ensemble_calibration"] for record in forecast.fits
                 if "online_aggregation" in record.get("ensemble_calibration", {})), None,
            ):
                score["online_ensemble_weights"] = online_calibration["online_aggregation"]
            days.extend(daily if task == "day_ahead" else [row | {"lead": lead} for row in daily])
            grid = prediction_grid(turbines, first, stop, task=task, lead=lead)
            prediction_frames.append(_series_frame(grid, split, actual.T.ravel(), predicted.T.ravel(), lead, task))
            if fleet_estimate is not None:
                score["fleet_sum"]["prediction_source"] = fleet_source
                grid = prediction_grid([FLEET_KEY], first, stop, task=task, lead=lead)
                fleet_frames.append(_series_frame(grid, split, actual.sum(axis=1), fleet_estimate, lead, task))
            lead_metrics[lead] = score
        if task == "day_ahead":
            metrics[split] = lead_metrics[0]
        elif task == "medium_term":
            metrics[split] = lead_metrics[4] | {"by_lead": lead_metrics, "primary_lead": 4}
        else:
            mean_power = np.mean([estimate.turbines_kw[period] for estimate in forecasts.values()], axis=0)
            average, daily = score_experiment_split(actual, mean_power, turbines, first, split, capacities,
                                                   config["evaluation"], cycle, task=task)
            days.extend(row | {"lead": 0} for row in daily)
            metrics[split] = average | {"by_lead": lead_metrics, "primary_lead": "mean_of_24_issuances"}
    manifest = {
        "artifact_version": ARTIFACT_VERSION, "experiment_id": config["experiment_id"], "task": task,
        "git_commit": commit, "config": config, "config_text": cfg.text, "config_sha256": cfg.sha256,
        "data_sha256": data_hash,
        "weather_sha256": weather_hash, "archive_sha256": data["scada"]["archive_sha256"],
        "read_end_exclusive": read_end.isoformat(), "scored_splits": list(splits), "test_unlocked": unlock_test,
        "rule_version": GX_RULE, "score_scope": SCORE_SCOPE, "official_site_accuracy": None,
        "timezone": SITE_TZ.key, "training_capacity_kw": capacities,
        "rated_power_kw": rating_metadata(turbines),
        "fits": forecasts[0].fits if task == "day_ahead" else (
            next(iter(forecasts.values())).fits if task == "ultra_short" else {
                lead: forecast.fits for lead, forecast in forecasts.items()
            }),
        "started_at_utc": started_at.isoformat(),
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            **{name: version(name) for name in ("numpy", "polars", "lightgbm", "scikit-learn", "psycopg")},
            "thread_env": {name: os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
        },
    }
    if online is not None:
        manifest["online_state_sha256"] = _numeric_digest(online)
    if task == "medium_term":
        manifest["capacity_train_end_exclusive"] = capacity_end.isoformat()
    if fleet_frames:
        manifest["fleet_prediction_source"] = fleet_source
    if config["model"]["type"] == "catboost" or config["model"]["params"].get("backend") == "catboost":
        manifest["environment"]["catboost"] = version("catboost")
    if config["model"]["type"] in {"day_torch", "day_transformer", "day_tide"}:
        manifest["environment"]["sequence"] = next(iter(forecasts.values())).fits[0]["sequence_runtime"]
    if replay_manifest is not None:
        with (out_dir.parent / replay_from / "predictions.parquet").open("rb") as predictions_file:
            frozen_digest = hashlib.file_digest(predictions_file, "sha256").hexdigest()
        manifest["replayed_from"] = {
            "experiment_id": replay_manifest["experiment_id"], "config_sha256": replay_manifest["config_sha256"],
            "predictions_sha256": frozen_digest,
        }
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".windpower-exp-", dir=out_dir.parent) as temporary:
        staging = Path(temporary) / "run"
        staging.mkdir()
        pl.concat(prediction_frames).write_parquet(staging / "predictions.parquet")
        if fleet_frames:
            pl.concat(fleet_frames).write_parquet(staging / "fleet_predictions.parquet")
        pl.DataFrame(days, infer_schema_length=None).write_csv(staging / "per_day.csv")
        _write_json(staging / "metrics.json", metrics)
        manifest["finished_at_utc"] = datetime.now(UTC).isoformat()
        manifest["elapsed_seconds"] = perf_counter() - timer
        _write_json(staging / "manifest.json", manifest)
        _available_output(out_dir)
        staging.rename(out_dir)
    return out_dir

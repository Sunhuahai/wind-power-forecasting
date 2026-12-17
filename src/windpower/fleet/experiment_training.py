"""Issue-safe D+1 designs and chronological experiment fit schedules."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, time, timedelta
from math import ceil

import numpy as np
from scipy.optimize import minimize_scalar

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.evaluation.guangxi import CAPACITY_FLOOR_FRACTION
from windpower.fleet.data import GFS_D1_EXTRA_FIELDS, GFS_WIND_VARIABLES, training_capacity_kw
from windpower.fleet.experiment_config import (
    ExperimentConfig, LOCAL_WIND_OOF_BLOCK_DAYS, LOCAL_WIND_OOF_FOLDS,
)
from windpower.fleet.features import (
    D1_CURVE_GROUPS, STEPS_PER_HOUR, boundary_layer_shear_gust, curve_inputs, cycle_evolution, daily_power_history,
    daily_weather_context, daily_wind_modes, day_context_padding, day_transformer_history, day_transformer_weather, design,
    feature_rows, scada_state_features,
)
from windpower.fleet.models import (
    DaySequenceModel, DayTideModel, DayTransformerModel, FleetResidualModel, LightGBMFleetModel, PhysicsCurveModel,
    WeightedCurveModel, TransformerTraining, WeightedTreeModel,
    blend_with_incumbent, fit_fleet_blend, fit_high_power_release, fleet_shared_denominator_weights,
    high_power_release_adjust, monotone_wind_speed_constraints, search_lightgbm, suspect_operation_weights,
)

from windpower.fleet.scada_memory import scada_memory
from windpower.fleet.temporal_weighting import temporal_sample_weight
from windpower.fleet.weather_regime import (
    daily_regime_descriptors, fit_regime_clusters, regime_probabilities,
)


@dataclass(frozen=True)
class FitWindow:
    training: slice
    inner_validation: slice | None
    prediction: slice


@dataclass(frozen=True)
class DayAheadForecast:
    turbines_kw: np.ndarray
    fleet_kw: np.ndarray | None
    fits: list[dict]
    oof_fleet_kw: np.ndarray | None = None


def _static_schedule(config: ExperimentConfig, read_end: date, *, additional_gap_days=0) -> tuple[FitWindow, ...]:
    windows = config.windows
    fit_end = (windows.train_end_exclusive - windows.train_start).days * STEPS_PER_DAY
    prediction = slice((windows.validation_start - windows.train_start).days * STEPS_PER_DAY,
                       (read_end - windows.train_start).days * STEPS_PER_DAY)
    fit_end = min(fit_end, prediction.start - (windows.gap_days + additional_gap_days) * STEPS_PER_DAY)
    return (_fit_window(config, fit_end, prediction),)


def _fit_window(config: ExperimentConfig, fit_end: int, prediction: slice) -> FitWindow:
    early = config.document["model"].get("early_stopping")
    if early is None:
        return FitWindow(slice(0, fit_end), None, prediction)
    inner_start = fit_end - early["inner_validation_days"] * STEPS_PER_DAY
    train_stop = inner_start - config.windows.gap_days * STEPS_PER_DAY
    return FitWindow(slice(0, train_stop), slice(inner_start, fit_end), prediction)


def _expanding_schedule(config: ExperimentConfig, read_end: date, *, additional_gap_days=0) -> tuple[FitWindow, ...]:
    windows = config.windows
    step = config.document["retrain_schedule"]["step_days"] * STEPS_PER_DAY
    gap = (windows.gap_days + additional_gap_days) * STEPS_PER_DAY
    first, stop, original_train_stop, test_start = (
        (day - windows.train_start).days * STEPS_PER_DAY
        for day in (windows.validation_start, read_end, windows.train_end_exclusive, windows.test_start)
    )
    schedule = []
    for left in range(first, stop, step):
        fit_end = min(original_train_stop if left == first else test_start, left - gap)
        window = _fit_window(config, fit_end, slice(left, min(left + step, stop)))
        if schedule and schedule[-1].training == window.training and schedule[-1].inner_validation == window.inner_validation:
            previous = schedule[-1]
            schedule[-1] = replace(previous, prediction=slice(previous.prediction.start, window.prediction.stop))
        else:
            schedule.append(window)
    return tuple(schedule)


# Each schedule yields chronological fit/forecast slices on the master target grid.
RETRAIN_SCHEDULES = {"static": _static_schedule, "expanding": _expanding_schedule}


def training_oof_schedule(config: ExperimentConfig, block_days: int, folds: int, *,
                          issue_days_before=1) -> tuple[FitWindow, ...]:
    windows = config.windows
    stop = (windows.train_end_exclusive - windows.train_start).days * STEPS_PER_DAY
    gap = (windows.gap_days + issue_days_before - 1) * STEPS_PER_DAY
    step = block_days * STEPS_PER_DAY
    if stop <= folds * step + gap:
        raise ValueError("Not enough initial training data for the requested chronological OOF blocks")
    result = tuple(_fit_window(config, left - gap, slice(left, left + step))
                   for left in range(stop - folds * step, stop, step))
    if any(window.training.stop <= window.training.start for window in result):
        raise ValueError("Early stopping leaves no training data in the first OOF fold")
    return result


def site_wind_schedule(config, outer, *, issue_days_before=1):
    """Build out-of-fold training features before the outer prediction blocks."""
    site = config.document["data"].get("ifs_ens", {}).get("site_wind_model")
    if not site:
        return ()
    step = config.document.get("retrain_schedule", {}).get("step_days", site.get("step_days"))
    if not step:
        raise ValueError("Site wind OOF folds require retrain_schedule or site step_days")
    return training_oof_schedule(config, step, site["folds"], issue_days_before=issue_days_before) + outer


@dataclass(frozen=True)
class FeaturePanel:
    base: np.ndarray
    history: np.ndarray
    history_days: int
    eligible: np.ndarray
    power: np.ndarray
    observed_wind: np.ndarray | None = None
    fleet_power: np.ndarray | None = None
    feature_names: tuple[str, ...] = ()
    status_abnormal: np.ndarray | None = None

    def at(self, positions: np.ndarray, identity: np.ndarray | None) -> np.ndarray:
        matrix = design(self.base, self.history, positions, self.history_days)
        if identity is not None:
            matrix = np.column_stack((matrix, np.broadcast_to(identity, (len(positions), len(identity)))))
        return matrix

    def matrix_feature_names(self, identity_width: int = 0) -> tuple[str, ...]:
        names = list(self.feature_names)
        if names and len(names) != self.base.shape[1]:
            raise ValueError("Feature names do not match the registered base feature matrix")
        if self.history_days:
            names.extend(f"power_history_{index}" for index in range(self.history_days * STEPS_PER_DAY))
        if identity_width:
            names.extend(f"turbine_identity_{index}" for index in range(identity_width))
        return tuple(names)

    def labeled(self, period: slice, identity: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        positions = self.label_positions(period)
        return self.at(positions, identity), self.power[positions]

    def label_positions(self, period: slice) -> np.ndarray:
        return period.start + np.flatnonzero(self.eligible[period] & np.isfinite(self.power[period]))


def _curve_feature_names(groups: dict) -> list[str]:
    names = []
    if groups.get("wind_speed") or groups.get("wind_direction_components"):
        if groups.get("wind_speed"):
            names.append("gfs_wind_speed")
        if groups.get("wind_direction_components"):
            names.extend(("gfs_wind_speed_sin_direction", "gfs_wind_speed_cos_direction"))
    if groups.get("power_lag_48h"):
        names.append("power_lag_48h")
    if groups.get("time_of_day"):
        names.extend(("time_of_day_sin", "time_of_day_cos"))
    return names


def _cycle_evolution_feature_names() -> list[str]:
    channels = ("u100", "v100", "speed100", "u80", "v80", "speed80", "gust", "speed100_minus_speed80")
    return ([f"gfs_12z_{name}" for name in channels]
            + [f"gfs_18z_minus_12z_{name}" for name in channels])


def _ensemble_input_feature_names(config: dict, width: int | None = None) -> list[str]:
    data = config["data"]
    ifs = data.get("ifs_ens", {})
    base: list[str] = []
    if ifs:
        base.extend(("ifs_ens_u", "ifs_ens_v", "ifs_ens_wind_speed", "ifs_ens_wind_spread",
                     "ifs_ens_wind_p10", "ifs_ens_wind_p90"))
        if ifs.get("spatial_context", False):
            base.extend(("ifs_ens_spatial_east_west_u", "ifs_ens_spatial_east_west_v",
                         "ifs_ens_spatial_north_south_u", "ifs_ens_spatial_north_south_v",
                         "ifs_ens_spatial_upwind_peak", "ifs_ens_spatial_spread"))
    if "gefs_ens" in data:
        base.extend(("gefs_ens_u", "gefs_ens_v", "gefs_ens_wind_speed", "gefs_ens_wind_spread",
                     "gefs_ens_wind_p10", "gefs_ens_wind_p90"))
    if ifs.get("cross_source_physics", False):
        base.extend(("cross_source_wind_mean", "cross_source_wind_delta", "cross_source_wind_delta_abs",
                     "cross_source_wind_agreement", "cross_source_wind_ifs_cubic"))
    operational: dict[str, list[str]] = {}
    for source in ("ifs_oper_12z", "aifs_single_12z", "aifs_single_18z"):
        if data.get(f"{source}_snapshot"):
            operational[source] = [f"{source}_u", f"{source}_v", f"{source}_wind_speed"]
    local: list[str] = []
    if ifs.get("local_wind_correction", False):
        site = ifs.get("site_wind_model")
        if not site:
            local.append("local_ifs_wind_speed")
        else:
            site_params = site.get("params", {})
            if site.get("type") == "flow":
                local.extend(("local_ifs_flow_quantile_0", "local_ifs_flow_quantile_1",
                              "local_ifs_flow_quantile_2"))
            else:
                local.append("local_ifs_wind_speed")
                if site_params.get("low_power_risk", False):
                    local.append("local_ifs_low_power_risk")
            if site_params.get("per_turbine_deviation", False) or site_params.get("deviation_only", False):
                local.extend(f"local_ifs_turbine_{turbine}_wind_speed" for turbine in data["turbines"])
            if site_params.get("flow_channels", False):
                local.extend(("local_ifs_flow_channel_0", "local_ifs_flow_channel_1",
                              "local_ifs_flow_channel_2"))
    if width is None:
        return [*base, *(name for group in operational.values() for name in group), *local]
    full = [*base, *(name for group in operational.values() for name in group), *local]
    if width == len(full):
        return full
    # Reference ensembles may strip the trailing local-wind outputs (and optionally 12Z channels).
    without_local = [*base, *(name for group in operational.values() for name in group)]
    if width == len(without_local):
        return without_local
    if width == len(base):
        return list(base)
    if width == len(base) + len(local):
        return [*base, *local]
    model = config.get("model", {})
    kept = list(operational)
    if model.get("drop_operational_12z", False):
        kept = []
    elif sources := model.get("drop_operational_12z_sources"):
        kept = [source for source in kept if source not in sources]
    kept_operational = [name for source in kept for name in operational[source]]
    for candidate in ([*base, *kept_operational, *local], [*base, *kept_operational]):
        if width == len(candidate):
            return candidate
    raise ValueError(f"IFS feature names layout does not match {width} input channels")


def _day_ahead_panel(power: np.ndarray, weather: np.ndarray, config: dict, online=None, *,
                     issue_days_before=1, evolution=None, ifs_core=None, observed_wind=None,
                     fleet_power=None, upwind_lag_features=None, status_abnormal=None,
                     weather_regime=None) -> FeaturePanel:
    fields = config["data"]["gfs"]["variables"]
    columns = {name: index for index, name in enumerate(fields)}
    groups = config["features"]["groups"]
    pbl = groups.get("boundary_layer_shear_gust", False)
    base = curve_inputs(
        power, weather, wind_columns=tuple(columns.get(name, 0) for name in GFS_WIND_VARIABLES),
        groups=tuple(name for name in D1_CURVE_GROUPS if groups[name]),
        power_lag=(issue_days_before + 1) * STEPS_PER_DAY,
    )
    names = _curve_feature_names(groups)
    if extra := groups.get("extra_weather"):
        hourly_extra = weather[:, [columns[name] for name in extra]]
        base = np.column_stack((base, np.repeat(hourly_extra, STEPS_PER_HOUR, axis=0)))
        names.extend(f"extra_weather_{name}" for name in extra)
    if evolution is not None:
        base = np.column_stack((base, evolution))
        names.extend(_cycle_evolution_feature_names())
    if ifs_core is not None:
        base = np.column_stack((base, ifs_core))
        names.extend(_ensemble_input_feature_names(config, ifs_core.shape[1]))
    if weather_regime is not None:
        regime = np.asarray(weather_regime, dtype=float)
        if regime.ndim != 2 or regime.shape != (len(power), 3):
            raise ValueError("Weather regime features must align with target rows and three clusters")
        base = np.column_stack((base, regime))
        names.extend(("weather_regime_0", "weather_regime_1", "weather_regime_2"))
    if groups.get("daily_weather_context"):
        context = daily_weather_context(*(weather[:, columns[name]] for name in (*GFS_WIND_VARIABLES,
                                                                                    *GFS_D1_EXTRA_FIELDS)))
        base = np.column_stack((base, context))
        names.extend(("daily_u80", "daily_v80", "daily_gust", "daily_speed_minus_80m", "daily_gust_minus_speed",
                      *(f"daily_wind_tendency_{lag}_{kind}" for lag in (1, 3, 6)
                        for kind in ("past", "future", "turn")),
                      "daily_wind_mean", "daily_wind_max", "daily_wind_std",
                      "daily_wind_q25", "daily_wind_q50", "daily_wind_q75"))
    if groups.get("scada_lowdim_state"):
        if online is None:
            raise ValueError("SCADA low-dimensional state requires generating_h observations")
        state = scada_state_features(power, online, weather[:, columns[GFS_WIND_VARIABLES[0]]],
                                     issue_days_before=issue_days_before)
        base = np.column_stack((base, state))
        names.extend(("scada_6h_mean", "scada_6h_median", "scada_6h_online_share",
                      "scada_24h_mean", "scada_24h_median", "scada_24h_online_share", "scada_residual_ema"))
    if pbl:
        speed, direction = (weather[:, columns[name]] for name in GFS_WIND_VARIABLES)
        radians = np.deg2rad(direction)
        extra = boundary_layer_shear_gust(speed, -speed * np.sin(radians), -speed * np.cos(radians),
                                          *(weather[:, columns[name]] for name in GFS_D1_EXTRA_FIELDS))
        base = np.column_stack((base, np.repeat(extra, STEPS_PER_HOUR, axis=0)))
        names.extend(("boundary_layer_speed80", "boundary_layer_shear_speed100_minus_speed80",
                      "boundary_layer_veer_cosine", "boundary_layer_gust",
                      "boundary_layer_gust_minus_speed100"))
    if upwind_lag_features is not None:
        days = len(power) // STEPS_PER_DAY
        if (upwind_lag_features.ndim != 3 or upwind_lag_features.shape != (days, 36, 2)
                or len(weather) != days * 24):
            raise ValueError("GFS upwind lag features must align to the daily 36-hour context")
        expanded = np.repeat(upwind_lag_features[:, 6:30, :], STEPS_PER_HOUR, axis=1).reshape(-1, 2)
        base = np.column_stack((base, expanded))
        names.extend(("gfs_upwind_lag1h_diff", "gfs_upwind_lag2h_diff"))
    if names and len(names) != base.shape[1]:
        raise ValueError(f"Feature name layout mismatch: {len(names)} names for {base.shape[1]} columns")

    allow_nan = config["features"]["missing_policy"] == "allow_feature_nan"
    eligible = feature_rows(base, allow_nan=allow_nan)
    if allow_nan:
        # Missing SCADA is admissible only when the issued weather is present.
        eligible &= np.repeat(_issued_weather_rows(weather, fields, pbl), STEPS_PER_HOUR)
        if groups.get("daily_weather_context"):
            eligible &= feature_rows(context)
    days = 0
    history = np.empty((0, 0), dtype=base.dtype)
    if settings := groups.get("history_window"):
        days = settings["days"]
        history, covered = daily_power_history(power, days, time.fromisoformat(settings["last_at"]),
                                                issue_days_before=issue_days_before)
        eligible &= np.repeat(covered & feature_rows(history, allow_nan=allow_nan), STEPS_PER_DAY)
    if status_abnormal is not None and len(status_abnormal) != len(power):
        raise ValueError("SCADA status mask must align with the target time grid")
    return FeaturePanel(base, history, days, eligible, power, observed_wind, fleet_power, tuple(names),
                        None if status_abnormal is None else np.asarray(status_abnormal, dtype=bool))


def _issued_weather_rows(weather, fields, pbl):
    if pbl:
        weather = weather[:, [fields.index(name) for name in GFS_WIND_VARIABLES]]
    return feature_rows(weather)


def _cleaning_multiplier(settings, panel, period, capacity):
    """Training-row weights; availability mode uses observed nacelle wind when the panel carries it."""
    cleaning = settings.get("training_cleaning")
    if not cleaning:
        return None
    positions = panel.label_positions(period)
    if cleaning.get("mode") == "availability_curve" and panel.observed_wind is not None:
        wind = panel.observed_wind[positions]
    else:
        wind = panel.at(positions, None)[:, 0]
    return suspect_operation_weights(wind, panel.power[positions], capacity, cleaning)


def _status_multiplier(settings, panel, period):
    """Training-only soft downweight for explicit SCADA fault/maintenance/high-wind idle rows."""
    factor = settings.get("scada_status_downweight")
    if factor is None:
        return None, 0
    if panel.status_abnormal is None:
        raise ValueError("SCADA status downweight requires observed training status bits")
    positions = panel.label_positions(period)
    mask = np.asarray(panel.status_abnormal[positions], dtype=bool)
    if mask.shape != positions.shape:
        raise ValueError("SCADA status mask must align with eligible training labels")
    return np.where(mask, float(factor), 1.), int(mask.sum())


def _fit_model(settings: dict, capacity_kw: float, train: tuple, inner: tuple | None, *, profile=None, multiplier=None,
               sample_weight=None, validation_sample_weight=None, temporal_weight=None,
               validation_temporal_weight=None, feature_names=None):
    if not len(train[1]) or (inner is not None and not len(inner[1])):
        raise ValueError("The selected training or inner validation window has no eligible labels")
    params = settings["params"]
    weighted = settings["weight_mode"] == "guangxi_inverse_denominator_squared"
    bounds = settings.get("prediction_bounds_kw")
    bounds = (bounds.get("min"), bounds.get("max")) if bounds else None
    if settings.get("clip_to_training_capacity"):
        bounds = (0., capacity_kw)
    cleaning = settings.get("training_cleaning")
    if multiplier is None and cleaning:
        multiplier = suspect_operation_weights(train[0][:, 0], train[1], capacity_kw, cleaning)
    if profile is not None and sample_weight is not None:
        raise ValueError("Explicit sample weights cannot be combined with weight search profiles")
    if settings["type"] == "lightgbm":
        early = settings.get("early_stopping")
        weights = {}
        if profile is not None:
            params = params | {key: profile[key] for key in ("objective", "reg_lambda", "n_estimators")}
            weights.update(weight_exponent=profile["exponent"], weight_floor=profile["floor"])
            early = None
        else:
            exponent = float(settings.get("weight_power", 2.0))
            floor = float(settings.get("weight_floor_ratio", CAPACITY_FLOOR_FRACTION))
            if exponent != 2.0:
                weights["weight_exponent"] = exponent
            if floor != CAPACITY_FLOOR_FRACTION:
                weights["weight_floor"] = floor
        if settings.get("monotone_wind_speed_constraints", False):
            if feature_names is None:
                raise ValueError("Monotone wind speed constraints require named LightGBM features")
            if len(feature_names) != train[0].shape[1]:
                raise ValueError("Monotone constraint feature names must align with the training design")
            constraints, constrained = monotone_wind_speed_constraints(feature_names)
            if not constrained:
                raise ValueError("Monotone wind speed constraints found no primary scalar wind speed feature")
            params = params | {"monotone_constraints": constraints}
        model = LightGBMFleetModel(params, capacity_kw=capacity_kw, weighted=weighted, prediction_bounds=bounds,
                                  early_stopping_rounds=early["rounds"] if early else None,
                                  hurdle_active_threshold_ratio=settings.get("hurdle_active_threshold_ratio"),
                                  **weights)
        model.downweighted_points_ = int(np.count_nonzero(multiplier < 1)) if multiplier is not None else 0
        extra = {}
        if sample_weight is not None:
            extra["sample_weight"] = sample_weight
        if validation_sample_weight is not None:
            extra["validation_sample_weight"] = validation_sample_weight
        if temporal_weight is not None:
            extra["temporal_weight"] = temporal_weight
        if validation_temporal_weight is not None:
            extra["validation_temporal_weight"] = validation_temporal_weight
        return model.fit(*train, validation=inner, training_multiplier=multiplier, **extra)
    if settings["type"] in {"catboost", "hist_gradient_boosting"}:
        if validation_sample_weight is not None or validation_temporal_weight is not None:
            raise ValueError("Validation sample weights are only supported by LightGBM")
        model = WeightedTreeModel(settings["type"], params, capacity_kw=capacity_kw, weighted=weighted,
                                  prediction_bounds=bounds)
        model.downweighted_points_ = int(np.count_nonzero(multiplier < 1)) if multiplier is not None else 0
        extra = {}
        if sample_weight is not None:
            extra["sample_weight"] = sample_weight
        if temporal_weight is not None:
            extra["temporal_weight"] = temporal_weight
        return model.fit(*train, training_multiplier=multiplier, **extra)
    if settings["type"] == "weighted_curve":
        model = WeightedCurveModel(params, exponent=2 if weighted else 0, prediction_bounds=bounds)
        return model.fit(*train, capacity_kw=capacity_kw)
    return PhysicsCurveModel(params, prediction_bounds=bounds).fit(*train)


def _fit_turbine_window(settings, panel, window, profile, *, origin=None):
    training = window.training
    if settings.get("weight_search"):
        past = slice(training.start, window.inner_validation.stop)
        if profile is None:
            capacity = training_capacity_kw(panel.power[training])
            train = panel.labeled(training, None)
            inner = panel.labeled(window.inner_validation, None)
            if not len(train[1]) or not len(inner[1]):
                raise ValueError("Weight search requires finite training and inner-fold labels")
            multiplier = _cleaning_multiplier(settings, panel, training, capacity)
            status_weight, _ = _status_multiplier(settings, panel, training)
            if status_weight is not None:
                multiplier = status_weight if multiplier is None else multiplier * status_weight
            profile = search_lightgbm(settings, capacity, train, inner, panel.label_positions(window.inner_validation),
                                      multiplier)
        training = past
    train = panel.labeled(training, None)
    inner = panel.labeled(window.inner_validation, None) if window.inner_validation and profile is None else None
    capacity = training_capacity_kw(panel.power[training])
    multiplier = _cleaning_multiplier(settings, panel, training, capacity)
    status_weight, status_count = _status_multiplier(settings, panel, training)
    if status_weight is not None:
        multiplier = status_weight if multiplier is None else multiplier * status_weight
    sample_weight = validation_sample_weight = None
    temporal_weight = validation_temporal_weight = None
    if settings.get("weight_scope", "turbine") == "fleet":
        if settings.get("weight_search"):
            raise ValueError("Fleet weight scope cannot be combined with weight search")
        if panel.fleet_power is None:
            raise ValueError("Fleet weight scope requires the aligned ten-turbine sum panel")
        fleet_capacity = training_capacity_kw(panel.fleet_power[training])
        train_positions = panel.label_positions(training)
        sample_weight = fleet_shared_denominator_weights(
            panel.power[train_positions], panel.fleet_power[train_positions], capacity, fleet_capacity,
        )
        if inner is not None:
            inner_positions = panel.label_positions(window.inner_validation)
            validation_sample_weight = fleet_shared_denominator_weights(
                panel.power[inner_positions], panel.fleet_power[inner_positions], capacity, fleet_capacity,
            )
    if temporal := settings.get("temporal_sample_weighting"):
        if origin is None:
            raise ValueError("Temporal sample weighting requires the registered training origin date")
        if settings["type"] not in {"lightgbm", "catboost", "hist_gradient_boosting"}:
            raise ValueError("Temporal sample weighting for tree models requires a tree estimator")
        cutoff = (training.stop - 1) // STEPS_PER_DAY
        train_positions = panel.label_positions(training)
        temporal_weight = temporal_sample_weight(
            train_positions // STEPS_PER_DAY, cutoff, origin, temporal,
        )
        if inner is not None:
            inner_positions = panel.label_positions(window.inner_validation)
            validation_temporal_weight = temporal_sample_weight(
                inner_positions // STEPS_PER_DAY, cutoff, origin, temporal,
            )
    extra = {}
    if temporal_weight is not None:
        extra["temporal_weight"] = temporal_weight
    if validation_temporal_weight is not None:
        extra["validation_temporal_weight"] = validation_temporal_weight
    if settings.get("monotone_wind_speed_constraints", False):
        extra["feature_names"] = panel.matrix_feature_names()
    model = _fit_model(settings, capacity, train, inner, profile=profile, multiplier=multiplier,
                       sample_weight=sample_weight,
                       validation_sample_weight=validation_sample_weight,
                       **extra)
    if settings.get("scada_status_downweight") is not None:
        model.scada_status_downweighted_points_ = status_count
        model.scada_status_training_points_ = len(train[1])
    if settings.get("hurdle_active_threshold_ratio") is not None:
        model.hurdle_observed_ = {
            "used": bool(getattr(model, "hurdle_used_", False)),
            "positive_share": getattr(model, "hurdle_positive_share_", None),
        }
    return model, len(train[1]), profile


def _fit_day_sequence(settings, panel, window, output, *, origin=None):
    def positions(period, eligible):
        day_starts = np.arange(period.start, period.stop, STEPS_PER_DAY)
        indices = day_starts[:, None] + np.arange(STEPS_PER_DAY)
        return indices[eligible[indices].all(axis=1)]

    def inputs(indices):
        matrix = panel.at(indices.ravel(), None)
        return matrix.reshape(len(indices), STEPS_PER_DAY, matrix.shape[1])

    train = positions(window.training, panel.eligible)
    labels = np.isfinite(panel.power[train])
    has_labels = labels.all(axis=1) if settings["type"] == "day_ridge" else labels.any(axis=1)
    train = train[has_labels]
    prediction = positions(window.prediction, panel.eligible)
    if not len(train):
        raise ValueError("Day-sequence fitting requires at least one eligible training day with SCADA")
    x, y = inputs(train), panel.power[train]
    capacity = training_capacity_kw(panel.power[window.training])
    cleaning = settings.get("training_cleaning")
    if cleaning and cleaning.get("mode") == "availability_curve" and panel.observed_wind is not None:
        multiplier = suspect_operation_weights(panel.observed_wind[train], y, capacity, cleaning)
    elif cleaning:
        multiplier = suspect_operation_weights(x[:, :, 0], y, capacity, cleaning)
    else:
        multiplier = np.ones_like(y)
    if temporal := settings.get("temporal_sample_weighting"):
        if origin is None:
            raise ValueError("Temporal sample weighting requires the registered training origin date")
        cutoff = (window.training.stop - 1) // STEPS_PER_DAY
        day_indices = train[:, 0] // STEPS_PER_DAY
        multiplier = multiplier * temporal_sample_weight(day_indices, cutoff, origin, temporal)[:, None]
    bounds = settings.get("prediction_bounds_kw")
    bounds = (bounds.get("min"), bounds.get("max")) if bounds else None
    if settings.get("clip_to_training_capacity"):
        bounds = (0., capacity)
    model = DaySequenceModel(settings["type"], settings["params"], capacity_kw=capacity,
                             weighted=settings["weight_mode"] != "uniform", prediction_bounds=bounds)
    model.fit(x, y, multiplier)
    if len(prediction):
        output[prediction] = model.predict(inputs(prediction))
    return model.training_points_, int(np.count_nonzero(multiplier < 1)), getattr(model, "runtime_", None)


def _predict_panel(model, panel: FeaturePanel, period: slice, identity, output: np.ndarray, *,
                   scale_kw=1., bounds_kw=None) -> None:
    eligible = period.start + np.flatnonzero(panel.eligible[period])
    # Bound the temporary raw history matrix even for long prediction periods.
    batch_size = 7 * STEPS_PER_DAY
    for offset in range(0, len(eligible), batch_size):
        positions = eligible[offset:offset + batch_size]
        values = model.predict(panel.at(positions, identity)) * scale_kw
        output[positions] = np.clip(values, *bounds_kw) if bounds_kw else values


def _pooled_examples(panels: list[FeaturePanel], identity: np.ndarray, period: slice, scales) -> tuple:
    features, labels = zip(*(panel.labeled(period, turbine_id)
                             for panel, turbine_id in zip(panels, identity, strict=True)), strict=True)
    return np.concatenate(features), np.concatenate([y / scale for y, scale in zip(labels, scales, strict=True)])


def _predict_pooled(settings, panels, power, window, forecasts, *, normalize: bool):
    scales = ([training_capacity_kw(panel.power[window.training]) for panel in panels]
              if normalize else [1.] * len(panels))
    capacity = 1. if normalize else training_capacity_kw(power[window.training])
    identity = np.eye(len(panels))
    train = _pooled_examples(panels, identity, window.training, scales)
    inner = _pooled_examples(panels, identity, window.inner_validation, scales) if window.inner_validation else None
    model_settings = settings
    fixed_bounds = settings.get("prediction_bounds_kw")
    if normalize and fixed_bounds:
        model_settings = {key: value for key, value in settings.items() if key != "prediction_bounds_kw"}
    multiplier = None
    cleaning = model_settings.get("training_cleaning")
    if cleaning and cleaning.get("mode") == "availability_curve" and all(
            panel.observed_wind is not None for panel in panels):
        multiplier = np.concatenate([
            _cleaning_multiplier(model_settings, panel, window.training, scale if normalize else capacity)
            for panel, scale in zip(panels, scales, strict=True)])
        if len(multiplier) != len(train[1]):
            raise ValueError("Pooled availability weights do not align with pooled training rows")
    extra = {}
    if model_settings.get("monotone_wind_speed_constraints", False):
        extra["feature_names"] = panels[0].matrix_feature_names(len(panels))
    model = _fit_model(model_settings, capacity, train, inner, multiplier=multiplier, **extra)
    for panel, turbine_id, output, scale in zip(panels, identity, forecasts.T, scales, strict=True):
        bounds = (fixed_bounds.get("min"), fixed_bounds.get("max")) if normalize and fixed_bounds else None
        _predict_panel(model, panel, window.prediction, turbine_id, output, scale_kw=scale, bounds_kw=bounds)
    return model, len(train[1]), scales


def _transformer_folds(window, gap_days, fraction, registered_days):
    first = window.training.start // STEPS_PER_DAY
    last = min(window.training.stop // STEPS_PER_DAY, registered_days)
    inner_start = last - ceil((last - first) * fraction)
    fit_stop = inner_start - gap_days
    if fit_stop <= first:
        raise ValueError("The Transformer needs a chronological inner fold and training gap")
    return slice(first, fit_stop), slice(inner_start, last)


def _transformer_training(period, available, power, speed, cleaning, observed_wind=None, *,
                          temporal=None, origin=None, status_days=None, status_downweight=None):
    days = period.start + np.flatnonzero(available[period])
    past = power[period]
    if not len(days):
        raise ValueError("No eligible weather and SCADA in the Transformer fitting window")
    capacity = np.array([training_capacity_kw(column) for column in past.transpose(1, 0, 2)])
    fleet_capacity = training_capacity_kw(past.sum(axis=1))
    observed = power[days]
    if cleaning and cleaning.get("mode") == "availability_curve" and observed_wind is not None:
        turbine_weights = suspect_operation_weights(observed_wind[days], observed, capacity[:, None], cleaning)
        fleet_weights = suspect_operation_weights(
            observed_wind[days].mean(axis=1), observed.sum(axis=1), fleet_capacity, cleaning)
    elif cleaning:
        turbine_weights = suspect_operation_weights(speed[days, None, :], observed, capacity[:, None], cleaning)
        fleet_weights = suspect_operation_weights(speed[days], observed.sum(axis=1), fleet_capacity, cleaning)
    else:
        turbine_weights, fleet_weights = np.ones_like(observed), np.ones_like(observed[:, 0])
    status_points = 0
    status_total = 0
    if status_downweight is not None:
        if status_days is None:
            raise ValueError("SCADA status downweight requires observed training status bits")
        abnormal = np.asarray(status_days[days], dtype=bool)
        if abnormal.shape != observed.shape:
            raise ValueError("SCADA status mask must align with the Transformer training grid")
        status_total = int(np.count_nonzero(np.isfinite(observed)))
        status_points = int(np.count_nonzero(abnormal & np.isfinite(observed)))
        factor = np.where(abnormal, float(status_downweight), 1.)
        turbine_weights = turbine_weights * factor
        fleet_factor = np.where(abnormal.all(axis=1), float(status_downweight), 1.)
        fleet_weights = fleet_weights * fleet_factor
    if temporal:
        if origin is None:
            raise ValueError("Temporal sample weighting requires the registered training origin date")
        cutoff = int(period.stop - 1)
        day_weights = temporal_sample_weight(days, cutoff, origin, temporal)
        turbine_weights = turbine_weights * day_weights[:, None, None]
        fleet_weights = fleet_weights * day_weights[:, None]
    return TransformerTraining(days, capacity, fleet_capacity, turbine_weights, fleet_weights,
                               status_points, status_total)


def _gfs_context_width(config):
    gfs = config.document["data"].get("gfs", {})
    width = 0
    if 1 in gfs.get("spatial_context_leads", ()):
        width += 6
    if 1 in gfs.get("laf_context_leads", ()):
        width += 13
    if 1 in gfs.get("density_context_leads", ()):
        width += 4
    return width


def _transformer_turbine_channels(config, weather_width, sequence_width):
    """Locate per-turbine local wind channels in the concatenated Transformer weather input."""
    base, operational, local = _ifs_channel_layout(config)
    if weather_width <= sequence_width:
        return (), weather_width
    model = config.document["model"]
    data = config.document["data"]
    order = [source for source in ("ifs_oper_12z", "aifs_single_12z", "aifs_single_18z") if data.get(f"{source}_snapshot")]
    kept = list(order)
    if model.get("drop_operational_12z", False):
        kept = []
    elif sources := model.get("drop_operational_12z_sources"):
        kept = [source for source in kept if source not in sources]
    if bypass := model.get("pointwise_bypass_12z", False):
        wanted = set(order) if bypass is True else set(bypass)
        kept = [source for source in kept if source not in wanted]
    operational_kept = 3 * len(kept)
    extra = weather_width - sequence_width - _gfs_context_width(config)
    has_local = False
    if local > 0 and extra == base + operational_kept + local:
        has_local = True
    elif extra == base + operational_kept:
        has_local = False
    else:
        raise ValueError("Transformer FiLM channel layout does not match concatenated weather inputs")
    if not has_local:
        return (), weather_width
    site_model = data.get("ifs_ens", {}).get("site_wind_model", {})
    params = site_model.get("params", {})
    if not (params.get("per_turbine_deviation", False) or params.get("deviation_only", False)):
        return (), weather_width
    start = 3 if site_model.get("type") == "flow" else (2 if params.get("low_power_risk", False) else 1)
    turbines = len(data["turbines"])
    if start + turbines > local:
        return (), weather_width
    local_start = weather_width - local + start
    return tuple(range(local_start, local_start + turbines)), weather_width


def _fit_day_transformer(config, power, weather, sequence_weather, schedule, issue_days_before, online,
                         spatial_weather, *, observed_wind=None, bypass_weather=None, status_abnormal=None):
    if sequence_weather is None:
        raise ValueError("Day Transformer requires issued GFS context")
    windows = config.windows
    settings = config.document["model"]
    raw_power = power.reshape(-1, STEPS_PER_DAY, power.shape[1]).transpose(0, 2, 1)
    status_downweight = settings.get("scada_status_downweight")
    status_days = None
    if status_downweight is not None:
        if status_abnormal is None:
            raise ValueError("SCADA status downweight requires observed training status bits")
        mask = np.asarray(status_abnormal, dtype=bool)
        if mask.ndim != 2 or mask.shape[1] != power.shape[1] or len(mask) > len(power):
            raise ValueError("SCADA status mask must align with the target time grid")
        if len(mask) < len(power):
            mask = np.vstack((mask, np.zeros((len(power) - len(mask), mask.shape[1]), dtype=bool)))
        status_days = mask.reshape(-1, STEPS_PER_DAY, mask.shape[1]).transpose(0, 2, 1)
    if settings["type"] != "day_transformer" and settings["params"].get("exogenous_cross_attention", False):
        raise ValueError("Exogenous cross attention is registered only for Day Transformer")
    bypass_target = None
    if bypass_weather is not None:
        if bypass_weather.ndim != 3 or bypass_weather.shape[1] != 36 or len(bypass_weather) != len(raw_power):
            raise ValueError("Pointwise bypass weather must align to the 36-hour daily transformer grid")
        bypass_target = bypass_weather[:, 6:30]
    actual_days = np.isfinite(raw_power).any(axis=(1, 2))
    padding = day_context_padding(sequence_weather)
    pbl = config.document["features"]["groups"].get("boundary_layer_shear_gust", False)
    fields = config.document["data"]["gfs"]["variables"]
    weather_days = _issued_weather_rows(weather, fields, pbl).reshape(-1, 24).all(axis=1) & ~padding[:, 6:30].any(axis=1)
    weather_inputs = day_transformer_weather(sequence_weather, windows.train_start, pbl=pbl)
    sequence_width = weather_inputs.shape[-1]
    if spatial_weather is not None:
        weather_inputs = np.concatenate((weather_inputs, spatial_weather), axis=-1)
    transformer_params = settings["params"]
    if transformer_params.get("turbine_wind_film", False):
        turbine_channels, raw_weather_channels = _transformer_turbine_channels(
            config, weather_inputs.shape[-1], sequence_width)
        transformer_params = transformer_params | {
            "turbine_channels": turbine_channels, "raw_weather_channels": raw_weather_channels,
        }
    history = day_transformer_history(power, lag_steps=(issue_days_before + 1) * STEPS_PER_DAY,
                                      issue_days_before=issue_days_before)
    memory = None
    if hours := settings["params"].get("memory_hours"):
        if online is None:
            raise ValueError("Transformer memory requires generating_h observations")
        wind_index = config.document["data"]["gfs"]["variables"].index(GFS_WIND_VARIABLES[0])
        memory = scada_memory(power, online, weather[:, wind_index], hours=hours, issue_days_before=issue_days_before)
    speed = np.repeat(weather_inputs[:, 6:30, 2], STEPS_PER_HOUR, axis=1)
    observed_days = None
    if observed_wind is not None:
        if len(observed_wind) % STEPS_PER_DAY:
            raise ValueError("Observed nacelle wind must align to the daily grid")
        observed_days = observed_wind.reshape(-1, STEPS_PER_DAY, observed_wind.shape[1]).transpose(0, 2, 1)
    forecast = np.full_like(raw_power, np.nan)
    fits = []
    stop_profiles = {}
    registered_days = (windows.train_end_exclusive - windows.train_start).days
    available = weather_days & actual_days
    cleaning = settings.get("training_cleaning")
    temporal = settings.get("temporal_sample_weighting")

    def iso(index):
        return (windows.train_start + timedelta(days=index)).isoformat()

    for window in schedule:
        fit, inner = _transformer_folds(window, windows.gap_days + issue_days_before - 1,
                                        settings["params"]["inner_fraction"], registered_days)
        profile_key = (fit.start, fit.stop, inner.start, inner.stop)
        early_stop = stop_profiles.get(profile_key)
        selection = _transformer_training(fit, available, raw_power, speed, cleaning,
                                          observed_days, temporal=temporal,
                                          origin=windows.train_start,
                                          status_days=status_days,
                                          status_downweight=status_downweight) if early_stop is None else None
        inner_days = inner.start + np.flatnonzero(available[inner])
        predict_slice = slice(window.prediction.start // STEPS_PER_DAY, window.prediction.stop // STEPS_PER_DAY)
        predict_days = predict_slice.start + np.flatnonzero(weather_days[predict_slice])
        if not len(inner_days):
            raise ValueError("No eligible weather and labels in the Transformer training or early-stopping fold")
        refit_slice = slice(window.training.start // STEPS_PER_DAY, window.training.stop // STEPS_PER_DAY)
        refit = _transformer_training(refit_slice, available, raw_power, speed, cleaning, observed_days,
                                      temporal=temporal, origin=windows.train_start,
                                      status_days=status_days, status_downweight=status_downweight)
        model = DayTideModel(transformer_params) if settings["type"] == "day_tide" else DayTransformerModel(transformer_params)
        predict_kwargs = {"selection": selection, "inner": inner_days, "early_stop": early_stop,
                          "memory": memory}
        if bypass_target is not None:
            predict_kwargs["bypass"] = bypass_target
        estimates, runtime = model.fit_predict(
            weather_inputs, padding, history, raw_power, refit, predict_days, **predict_kwargs,
        )
        stop_profiles[profile_key] = runtime["seeds"]
        forecast[predict_days] = estimates
        parameters_key = "tide_parameters" if settings["type"] == "day_tide" else "transformer_parameters"
        fits.append({
            "train_end_exclusive": iso(refit_slice.stop), "early_stop_fit_end_exclusive": iso(fit.stop),
            "inner_start": iso(inner.start), "inner_end_exclusive": iso(inner.stop),
            "forecast_start": iso(predict_slice.start), "forecast_end_exclusive": iso(predict_slice.stop),
            "eligible_training_days": len(refit.days), "eligible_inner_days": len(inner_days),
            "turbine_capacity_kw": refit.capacity.tolist(), "fleet_capacity_kw": refit.fleet_capacity,
            "downweighted_training_points": int(np.count_nonzero(refit.turbine_weight < 1)),
            "downweighted_fleet_points": int(np.count_nonzero(refit.fleet_weight < 1)),
            **({"scada_status_downweighted_points": refit.scada_status_downweighted_points,
                "scada_status_training_points": refit.scada_status_training_points}
               if status_downweight is not None else {}),
            "bypass_channels": int(bypass_target.shape[-1]) if bypass_target is not None else 0,
            parameters_key: runtime.get("parameters"),
            "sequence_runtime": runtime,
        })
    return DayAheadForecast(forecast.transpose(0, 2, 1).reshape(power.shape), None, fits)


def blend_local_wind(reference, corrected, capacity_kw, mode, *, oof_share=None):
    """Back off the corrected branch at low *predicted* fleet power, not observed power."""
    if reference.shape != corrected.shape or reference.ndim != 2:
        raise ValueError("Expected matching time-by-turbine forecasts")
    if isinstance(mode, dict):
        if (set(mode) != {"night_share", "day_share"}
                or any(not np.isfinite(mode[key]) or not 0. <= mode[key] <= 1.
                       for key in ("night_share", "day_share"))):
            raise ValueError("Expected a registered blend with night_share and day_share in [0, 1]")
        # Dense day-ahead panels start at Beijing midnight: 00:00–06:00 are the first six hours.
        hours = (np.arange(len(reference)) // STEPS_PER_HOUR) % 24
        share = np.where(hours < 6, mode["night_share"], mode["day_share"]).astype(float)[:, None]
        return reference + share * (corrected - reference)
    if mode == "oof":
        if oof_share is None or not np.isfinite(oof_share) or not 0. <= oof_share <= 1.:
            raise ValueError("Expected a fitted OOF blend share in [0, 1]")
        return reference + float(oof_share) * (corrected - reference)
    if mode not in ("equal", "power_ramp") or not np.isfinite(capacity_kw) or capacity_kw <= 0:
        raise ValueError("Expected a registered blend and a positive training capacity")
    share = .5
    if mode == "power_ramp":
        share *= np.clip(reference.sum(axis=1, keepdims=True) / (.2 * capacity_kw), 0., 1.)
    return reference + share * (corrected - reference)


def fit_local_wind_share(reference, corrected, actual, capacity_kw, period):
    """Choose a frozen correction share on complete training OOF days by GX mean accuracy."""
    if reference.shape != corrected.shape or reference.shape != actual.shape or reference.ndim != 2:
        raise ValueError("Expected matching time-by-turbine forecasts and targets")
    if not np.isfinite(capacity_kw) or capacity_kw <= 0:
        raise ValueError("Expected a positive training capacity")
    if (period.start < 0 or period.stop > len(actual) or period.start >= period.stop
            or period.start % STEPS_PER_DAY or period.stop % STEPS_PER_DAY):
        raise ValueError("OOF blend fitting needs complete aligned days")
    reference_days = reference[period].sum(axis=1).reshape(-1, STEPS_PER_DAY)
    corrected_days = corrected[period].sum(axis=1).reshape(-1, STEPS_PER_DAY)
    actual_days = actual[period].sum(axis=1).reshape(-1, STEPS_PER_DAY)
    complete = (np.isfinite(actual_days).all(axis=1)
                & np.isfinite(reference_days).all(axis=1)
                & np.isfinite(corrected_days).all(axis=1))
    complete_days = int(complete.sum())
    if not complete_days:
        raise ValueError("No complete training OOF days for local wind blend share")
    denominator = np.maximum(actual_days[complete], CAPACITY_FLOOR_FRACTION * capacity_kw)
    reference_error = (reference_days[complete] - actual_days[complete]) / denominator
    correction_delta = (corrected_days[complete] - reference_days[complete]) / denominator
    quadratic = np.mean(correction_delta ** 2, axis=1)
    linear = 2. * np.mean(reference_error * correction_delta, axis=1)
    constant = np.mean(reference_error ** 2, axis=1)

    def accuracy(share):
        mse = quadratic * share ** 2 + linear * share + constant
        return float(np.mean(1. - np.sqrt(np.maximum(mse, 0.))))

    grid = np.linspace(.5, 1., 501)
    mse = (quadratic[:, None] * grid[None, :] ** 2 + linear[:, None] * grid[None, :]
           + constant[:, None])
    scores = np.mean(1. - np.sqrt(np.maximum(mse, 0.)), axis=0)
    best = int(np.argmax(scores))
    low, high = grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)]
    refined = minimize_scalar(lambda share: -accuracy(share), bounds=(low, high), method="bounded",
                              options={"xatol": 1e-7})
    share = float(np.clip(refined.x, .5, 1.)) if refined.success else float(grid[best])
    if accuracy(share) < scores[best]:
        share = float(grid[best])
    return share, {
        "share": share, "share_bounds": [.5, 1.], "complete_days": complete_days,
        "objective": "gx_day_ahead_proxy_accuracy",
        "oof_mean_daily_accuracy": accuracy(share),
        "reference_mean_daily_accuracy": accuracy(0.),
        "corrected_mean_daily_accuracy": accuracy(1.),
    }


def _registered_training_capacity(power: np.ndarray, config: ExperimentConfig) -> float:
    days = (config.windows.train_end_exclusive - config.windows.train_start).days
    return training_capacity_kw(power[:days * STEPS_PER_DAY].sum(axis=1))


def _apply_high_power_release(config, power, forecast, oof_fleet_kw, capacity_kw):
    settings = config.document["model"]
    if not settings.get("high_power_release_calibration", False):
        return forecast
    if oof_fleet_kw is None:
        raise ValueError("High-power release calibration requires training OOF predictions")
    beta, fit = fit_high_power_release(power.sum(axis=1), oof_fleet_kw, capacity_kw)
    turbines = forecast.turbines_kw
    fleet_sum = turbines.sum(axis=1)
    adjusted = high_power_release_adjust(fleet_sum, capacity_kw, beta, fit["threshold_ratio"])
    active = np.isfinite(fleet_sum) & (fleet_sum > fit["threshold_ratio"] * capacity_kw)
    scale = np.ones_like(fleet_sum)
    np.divide(adjusted, fleet_sum, out=scale, where=active)
    calibrated = turbines.copy()
    calibrated[active] = turbines[active] * scale[active, None]
    fleet = None if forecast.fleet_kw is None else forecast.fleet_kw * scale
    fits = [dict(record) for record in forecast.fits]
    fits[0]["high_power_release_calibration"] = fit | {"fleet_capacity_kw": float(capacity_kw)}
    return DayAheadForecast(calibrated, fleet, fits, forecast.oof_fleet_kw)


def _training_oof_forecast(config, power, weather, *, online, issue_days_before, sequence_weather,
                           spatial_weather, ifs_weather, observed_wind, bypass_weather,
                           upwind_lag_features, status_abnormal):
    stripped = {key: value for key, value in config.document["model"].items()
                if key != "high_power_release_calibration"}
    base = replace(config, document=config.document | {"model": stripped})
    folds = training_oof_schedule(config, 42, 2, issue_days_before=issue_days_before)
    return fit_day_ahead(
        base, power, weather, folds, online=online, issue_days_before=issue_days_before,
        sequence_weather=sequence_weather, spatial_weather=spatial_weather, ifs_weather=ifs_weather,
        observed_wind=observed_wind, bypass_weather=bypass_weather,
        upwind_lag_features=upwind_lag_features, status_abnormal=status_abnormal,
    )


def fit_day_ahead(
    config: ExperimentConfig, power: np.ndarray, weather: np.ndarray, schedule: tuple[FitWindow, ...],
    *, online=None, issue_days_before=1, sequence_weather=None, spatial_weather=None, ifs_weather=None,
    observed_wind=None, bypass_weather=None, upwind_lag_features=None, status_abnormal=None,
) -> DayAheadForecast:
    document = config.document
    turbines = document["data"]["turbines"]
    settings = document["model"]
    upwind_kwargs = {"upwind_lag_features": upwind_lag_features} if upwind_lag_features is not None else {}
    status_kwargs = {"status_abnormal": status_abnormal} if status_abnormal is not None else {}
    if settings.get("ensemble"):
        result = (_fit_ensemble(config, power, weather, schedule, online, issue_days_before, sequence_weather,
                                spatial_weather, ifs_weather, observed_wind=observed_wind,
                                **status_kwargs)
                  if upwind_lag_features is None else
                  _fit_ensemble(config, power, weather, schedule, online, issue_days_before, sequence_weather,
                                spatial_weather, ifs_weather, observed_wind=observed_wind,
                                **status_kwargs, upwind_lag_features=upwind_lag_features))
        ifs = document["data"].get("ifs_ens", {})
        mode = ifs.get("local_wind_blend")
        if not mode or ifs_weather is None:
            if settings.get("high_power_release_calibration", False):
                capacity = _registered_training_capacity(power, config)
                result = _apply_high_power_release(
                    config, power, result, result.oof_fleet_kw, capacity)
            return result
        # Remove all site outputs for a clean reference when the risk head is enabled.
        site_model = ifs.get("site_wind_model", {})
        site_params = site_model.get("params", {})
        channels = (3 if site_model.get("type") == "flow"
                    else (2 if site_params.get("low_power_risk") else 1)) + (
            len(turbines) if site_params.get("per_turbine_deviation") or site_params.get("deviation_only") else 0) + (
            3 if site_params.get("flow_channels") else 0)
        drop_channels = channels
        reference_drop_operational = bool(ifs.get("reference_drop_operational", False))
        if reference_drop_operational:
            operational = sum(3 for source in ("ifs_oper_12z", "aifs_single_12z", "aifs_single_18z")
                              if document["data"].get(f"{source}_snapshot"))
            if operational == 0 or ifs_weather.shape[-1] <= channels + operational:
                raise ValueError("Dropping operational 12Z from the reference requires pinned 12Z channels")
            drop_channels += operational
        reference_weather = (ifs_weather[..., :ifs_weather.shape[-1] - drop_channels]
                             if drop_channels else ifs_weather)
        reference = (_fit_ensemble(config, power, weather, schedule, online, issue_days_before, sequence_weather,
                                   spatial_weather, reference_weather, observed_wind=observed_wind,
                                   **status_kwargs)
                     if upwind_lag_features is None else
                     _fit_ensemble(config, power, weather, schedule, online, issue_days_before, sequence_weather,
                                   spatial_weather, reference_weather, observed_wind=observed_wind,
                                   **status_kwargs, upwind_lag_features=upwind_lag_features))
        if reference.fleet_kw is not None or result.fleet_kw is not None:
            raise ValueError("Local wind blending requires turbine-sum forecasts")
        capacity = training_capacity_kw(power[schedule[0].training].sum(axis=1))
        audit = {
            "mode": mode, "capacity_kw": capacity,
            "reference_drop_operational": reference_drop_operational,
            "reference_channels": int(reference_weather.shape[-1]),
            "reference_fits": reference.fits,
        }
        if mode == "oof":
            oof_schedule = training_oof_schedule(config, LOCAL_WIND_OOF_BLOCK_DAYS, LOCAL_WIND_OOF_FOLDS,
                                                 issue_days_before=issue_days_before)
            reference_oof = (_fit_ensemble(config, power, weather, oof_schedule, online, issue_days_before,
                                           sequence_weather, spatial_weather, reference_weather,
                                           observed_wind=observed_wind, **status_kwargs)
                             if upwind_lag_features is None else
                             _fit_ensemble(config, power, weather, oof_schedule, online, issue_days_before,
                                           sequence_weather, spatial_weather, reference_weather,
                                           observed_wind=observed_wind, **status_kwargs,
                                           **upwind_kwargs))
            corrected_oof = (_fit_ensemble(config, power, weather, oof_schedule, online, issue_days_before,
                                           sequence_weather, spatial_weather, ifs_weather,
                                           observed_wind=observed_wind, **status_kwargs)
                             if upwind_lag_features is None else
                             _fit_ensemble(config, power, weather, oof_schedule, online, issue_days_before,
                                           sequence_weather, spatial_weather, ifs_weather,
                                           observed_wind=observed_wind, **status_kwargs,
                                           **upwind_kwargs))
            oof_period = slice(oof_schedule[0].prediction.start, oof_schedule[-1].prediction.stop)
            oof_share, oof_fit = fit_local_wind_share(
                reference_oof.turbines_kw, corrected_oof.turbines_kw, power, capacity, oof_period,
            )
            blended = blend_local_wind(reference.turbines_kw, result.turbines_kw, capacity, mode,
                                       oof_share=oof_share)
            origin = config.windows.train_start

            def iso(index):
                return (origin + timedelta(days=index // STEPS_PER_DAY)).isoformat()

            audit["oof_share"] = oof_share
            audit["oof_fit"] = oof_fit | {
                "block_days": LOCAL_WIND_OOF_BLOCK_DAYS, "folds": LOCAL_WIND_OOF_FOLDS,
                "oof_start": iso(oof_period.start), "oof_end_exclusive": iso(oof_period.stop),
                "fold_records": [{
                    "training_stop_exclusive": iso(fold.training.stop),
                    "prediction_start": iso(fold.prediction.start),
                    "prediction_end_exclusive": iso(fold.prediction.stop),
                } for fold in oof_schedule],
            }
        else:
            blended = blend_local_wind(reference.turbines_kw, result.turbines_kw, capacity, mode)
        result.fits[0]["local_wind_blend"] = audit
        forecast = DayAheadForecast(blended, None, result.fits)
        if settings.get("high_power_release_calibration", False):
            if reference.oof_fleet_kw is None or result.oof_fleet_kw is None:
                raise ValueError("High-power release calibration requires training OOF predictions")
            oof_blended = blend_local_wind(
                reference.oof_fleet_kw[:, None], result.oof_fleet_kw[:, None], capacity, mode,
                oof_share=oof_share if mode == "oof" else None)[:, 0]
            capacity_kw = _registered_training_capacity(power, config)
            forecast = _apply_high_power_release(config, power, forecast, oof_blended, capacity_kw)
        return forecast
    if settings.get("drop_operational_12z", False) or settings.get("drop_operational_12z_sources"):
        ifs_weather = _drop_operational_12z_channels(config, ifs_weather)
    if settings["type"] in {"day_transformer", "day_tide"}:
        if settings.get("pointwise_bypass_12z") and bypass_weather is None and ifs_weather is not None:
            if settings["type"] != "day_transformer":
                raise ValueError("Pointwise bypass 12Z is registered only for the Day Transformer")
            ifs_weather, bypass_weather = _split_operational_12z_bypass(config, ifs_weather)
        if ifs_weather is not None:
            spatial_weather = (ifs_weather if spatial_weather is None
                               else np.concatenate((spatial_weather, ifs_weather), axis=-1))
        if bypass_weather is None:
            return _fit_day_transformer(config, power, weather, sequence_weather, schedule, issue_days_before,
                                        online, spatial_weather, observed_wind=observed_wind, **status_kwargs)
        return _fit_day_transformer(config, power, weather, sequence_weather, schedule, issue_days_before,
                                    online, spatial_weather, observed_wind=observed_wind,
                                    bypass_weather=bypass_weather, **status_kwargs)
    forecasts = np.full_like(power, np.nan)
    fit_records = []
    profiles = {}
    online_by_turbine = online.T if online is not None else [None] * len(turbines)
    status_by_turbine = status_abnormal.T if status_abnormal is not None else [None] * len(turbines)
    evolution = None
    if settings.get("cycle_evolution"):
        hourly = cycle_evolution(sequence_weather)[:, 6:30]
        evolution = np.repeat(hourly.reshape(-1, hourly.shape[-1]), STEPS_PER_HOUR, axis=0)
    ifs_core = None
    if ifs_weather is not None:
        hourly = ifs_weather[:, 6:30]
        ifs_core = np.repeat(hourly.reshape(-1, hourly.shape[-1]), STEPS_PER_HOUR, axis=0)
    observed_by_turbine = observed_wind.T if observed_wind is not None else [None] * len(turbines)
    # Missing-skipping row sum: any absent turbine makes the fleet sum unavailable for that slot.
    complete_fleet_power = power.sum(axis=1)
    regime_enabled = bool(settings.get("weather_regime_features", False))
    regime_descriptors = None
    if regime_enabled and ifs_weather is None:
        # Medium-term non-D+4 leads have no registered IFS context; keep them unchanged.
        regime_enabled = False
    if regime_enabled:
        regime_descriptors = daily_regime_descriptors(
            ifs_weather, weather, document["data"]["gfs"]["variables"])

    def build_panels(regime: np.ndarray | None = None):
        built = [_day_ahead_panel(values, weather, document, flags, issue_days_before=issue_days_before,
                                  evolution=evolution, ifs_core=ifs_core, observed_wind=observed,
                                  fleet_power=complete_fleet_power, upwind_lag_features=upwind_lag_features,
                                  status_abnormal=status, weather_regime=regime)
                 for values, flags, observed, status in zip(
                     power.T, online_by_turbine, observed_by_turbine, status_by_turbine, strict=True)]
        direct = None
        if settings.get("fleet_head") == "direct":
            direct = _day_ahead_panel(
                power.sum(axis=1), weather, document,
                None if online is None else online.mean(axis=1), issue_days_before=issue_days_before,
                observed_wind=None if observed_wind is None else observed_wind.mean(axis=1),
                fleet_power=complete_fleet_power, upwind_lag_features=upwind_lag_features,
                weather_regime=regime)
        return built, direct

    panels, fleet_panel = (None, None) if regime_enabled else build_panels()
    fleet = None
    if settings.get("fleet_head") == "direct":
        fleet = np.full(len(power), np.nan)
    origin = config.windows.train_start
    window_kwargs = {"origin": origin} if settings.get("temporal_sample_weighting") else {}
    monotone_features = None
    for window in schedule:
        current_regime = None
        if regime_enabled:
            day_positions = np.arange(len(regime_descriptors)) * STEPS_PER_DAY
            training_mask = ((day_positions >= window.training.start)
                             & (day_positions + STEPS_PER_DAY <= window.training.stop))
            state = fit_regime_clusters(regime_descriptors, training_mask)
            probabilities = regime_probabilities(regime_descriptors, state)
            panels, fleet_panel = build_panels(np.repeat(probabilities, STEPS_PER_DAY, axis=0))
            current_regime = {key: value for key, value in state.items() if not key.startswith("_")}
        if (monotone_features is None and settings["type"] == "lightgbm"
                and settings.get("monotone_wind_speed_constraints", False)):
            name_width = len(panels)
            _, monotone_features = monotone_wind_speed_constraints(
                panels[0].matrix_feature_names(
                    name_width if settings["scope"] in {"pooled", "pooled_normalized"} else 0)
            )
            print("monotone_wind_speed_constraints +1: " + ", ".join(monotone_features), flush=True)
        sizes = {}
        downweighted = {}
        status_downweighted = {}
        hurdle_records = {}
        sequence_runtime = None
        normalized_scales = None
        if settings["scope"] in {"pooled", "pooled_normalized"}:
            normalized = settings["scope"] == "pooled_normalized"
            model, sizes["pooled"], scales = _predict_pooled(settings, panels, power, window, forecasts,
                                                            normalize=normalized)
            downweighted["pooled"] = model.downweighted_points_ if settings.get("training_cleaning") else 0
            if normalized:
                normalized_scales = dict(zip(turbines, scales, strict=True))
        else:
            for turbine, panel, output in zip(turbines, panels, forecasts.T, strict=True):
                try:
                    if settings["type"] in {"day_torch", "day_ridge"}:
                        sizes[turbine], downweighted[turbine], sequence_runtime = _fit_day_sequence(
                            settings, panel, window, output, **window_kwargs,
                        )
                        continue
                    model, size, profile = _fit_turbine_window(settings, panel, window, profiles.get(turbine),
                                                                **window_kwargs)
                    _predict_panel(model, panel, window.prediction, None, output)
                    sizes[turbine] = size
                    if profile is not None:
                        profiles[turbine] = profile
                    if settings.get("training_cleaning") or settings.get("scada_status_downweight") is not None:
                        downweighted[turbine] = model.downweighted_points_
                    if hasattr(model, "scada_status_downweighted_points_"):
                        status_downweighted[turbine] = {
                            "downweighted": model.scada_status_downweighted_points_,
                            "training_points": model.scada_status_training_points_,
                        }
                    if hasattr(model, "hurdle_observed_"):
                        hurdle_records[turbine] = model.hurdle_observed_
                except ValueError as exc:
                    raise ValueError(f"{turbine}: {exc}") from exc
        if fleet_panel is not None:
            model, sizes["fleet_direct"], profile = _fit_turbine_window(settings, fleet_panel, window,
                                                                        profiles.get("fleet_direct"), **window_kwargs)
            _predict_panel(model, fleet_panel, window.prediction, None, fleet)
            if profile is not None:
                profiles["fleet_direct"] = profile
            if settings.get("training_cleaning") or settings.get("scada_status_downweight") is not None:
                downweighted["fleet_direct"] = model.downweighted_points_
        fit_end = window.inner_validation.stop if settings.get("weight_search") else window.training.stop
        fit_records.append({"training_points": sizes,
                            "train_end_exclusive": (config.windows.train_start
                                                    + timedelta(days=fit_end // STEPS_PER_DAY)).isoformat()})
        if profiles:
            fit_records[-1]["weight_search_profiles"] = dict(profiles)
        if normalized_scales is not None:
            fit_records[-1]["pooled_target_scale_kw"] = normalized_scales
        if sequence_runtime is not None:
            fit_records[-1]["sequence_runtime"] = sequence_runtime
        if settings.get("training_cleaning") or settings.get("scada_status_downweight") is not None:
            fit_records[-1]["downweighted_training_points"] = downweighted
        if status_downweighted:
            fit_records[-1]["scada_status_downweighted_points"] = status_downweighted
        if hurdle_records:
            fit_records[-1]["hurdle_gx_stage"] = hurdle_records
        if current_regime is not None:
            fit_records[-1]["weather_regime"] = current_regime
        if monotone_features is not None:
            fit_records[-1]["monotone_wind_speed_constraints"] = list(monotone_features)
    if settings.get("fleet_head") == "reconcile":
        fleet, calibration = _reconcile_fleet(config, power, weather, forecasts, online)
        fit_records[0]["fleet_calibration"] = calibration
    forecast = DayAheadForecast(forecasts, fleet, fit_records)
    if settings.get("high_power_release_calibration", False):
        oof = _training_oof_forecast(
            config, power, weather, online=online, issue_days_before=issue_days_before,
            sequence_weather=sequence_weather, spatial_weather=spatial_weather, ifs_weather=ifs_weather,
            observed_wind=observed_wind, bypass_weather=bypass_weather,
            upwind_lag_features=upwind_lag_features, status_abnormal=status_abnormal)
        oof_fleet = oof.fleet_kw if oof.fleet_kw is not None else oof.turbines_kw.sum(axis=1)
        capacity = _registered_training_capacity(power, config)
        forecast = _apply_high_power_release(config, power, forecast, oof_fleet, capacity)
    return forecast


def _reconcile_fleet(config, power, weather, forecast, online):
    document = config.document
    model = {key: value for key, value in document["model"].items() if key not in {"fleet_head", "reconcile"}}
    base = replace(config, document=document | {"model": model})
    settings = document["model"]["reconcile"]
    folds = training_oof_schedule(base, settings["block_days"], settings["folds"])
    oof = fit_day_ahead(base, power, weather, folds, online=online).turbines_kw
    speed_column = document["data"]["gfs"]["variables"].index(GFS_WIND_VARIABLES[0])
    context = np.repeat(daily_wind_modes(weather[:, speed_column]), STEPS_PER_DAY, axis=0)
    actual = power.sum(axis=1)
    training = slice(folds[0].prediction.start, folds[-1].prediction.stop)
    capacity = training_capacity_kw(actual[:training.stop])
    calibrator = FleetResidualModel(settings["ridge_alpha"], capacity)
    calibrator.fit(np.column_stack((oof[training].sum(axis=1), context[training])), actual[training])
    corrected = calibrator.predict(np.column_stack((forecast.sum(axis=1), context)))
    origin = config.windows.train_start
    return corrected, {
        "training_points": calibrator.training_points_,
        "oof_dates": [[(origin + timedelta(days=position // STEPS_PER_DAY)).isoformat()
                       for position in (fold.training.stop, fold.prediction.start, fold.prediction.stop)] for fold in folds],
    }


def _ifs_channel_layout(config):
    """Return base ENS/spatial/GFS, operational 12Z, and local-wind channel counts."""
    document = config.document
    data = document["data"]
    ifs = data.get("ifs_ens", {})
    base = 6 + (6 if ifs.get("spatial_context", False) else 0)
    if "gefs_ens" in data:
        base += 6
    if ifs.get("cross_source_physics", False):
        base += 5
    operational = 3 * sum(1 for source in ("ifs_oper_12z", "aifs_single_12z", "aifs_single_18z")
                          if data.get(f"{source}_snapshot"))
    site_model = ifs.get("site_wind_model", {})
    params = site_model.get("params", {})
    local = 0
    if ifs.get("local_wind_correction", False):
        local = (3 if site_model.get("type") == "flow" else (2 if params.get("low_power_risk") else 1)) + (
            len(data["turbines"]) if params.get("per_turbine_deviation") or params.get("deviation_only") else 0) + (
            3 if params.get("flow_channels") else 0)
    return base, operational, local


def _drop_operational_12z_channels(config, ifs_weather):
    """Remove only the operational 12Z slice, keeping ENS/spatial and local-wind channels."""
    if ifs_weather is None:
        raise ValueError("Dropping operational 12Z requires aligned IFS weather channels")
    base, operational, local = _ifs_channel_layout(config)
    if operational <= 0:
        raise ValueError("Dropping operational 12Z requires pinned operational 12Z input")
    total = ifs_weather.shape[-1]
    model = config.document["model"]
    data = config.document["data"]
    sources = model.get("drop_operational_12z_sources")
    if sources is None and not model.get("drop_operational_12z", False):
        # Direct layout checks may pass the top-level config instead of a member config.
        members = model.get("ensemble", {}).get("members", ())
        flagged = [member for member in members if "drop_operational_12z_sources" in member]
        if len(flagged) == 1 and not flagged[0].get("drop_operational_12z", False):
            sources = flagged[0]["drop_operational_12z_sources"]
    if model.get("drop_operational_12z", False) and sources:
        raise ValueError("drop_operational_12z and drop_operational_12z_sources are mutually exclusive")
    if sources:
        if total not in (base + operational + local, base + operational):
            raise ValueError("IFS weather channel layout does not match operational 12Z slicing")
        order = [source for source in ("ifs_oper_12z", "aifs_single_12z", "aifs_single_18z")
                 if data.get(f"{source}_snapshot")]
        unknown = [source for source in sources if source not in order]
        if unknown:
            raise ValueError(f"Dropping operational 12Z sources requires pinned 12Z channels: {unknown}")
        wanted = set(sources)
        pieces = [ifs_weather[..., :base]]
        offset = base
        for source in order:
            if source not in wanted:
                pieces.append(ifs_weather[..., offset:offset + 3])
            offset += 3
        if total == base + operational + local:
            pieces.append(ifs_weather[..., base + operational:])
        return np.concatenate(pieces, axis=-1)
    if total == base + operational + local:
        return np.concatenate((ifs_weather[..., :base], ifs_weather[..., base + operational:]), axis=-1)
    if total == base + operational:
        return ifs_weather[..., :base]
    if total == base:
        return ifs_weather
    raise ValueError("IFS weather channel layout does not match operational 12Z slicing")


def _split_operational_12z_bypass(config, ifs_weather):
    """Isolate all operational 12Z from the trunk and return selected sources for the pointwise bypass."""
    if ifs_weather is None:
        raise ValueError("Pointwise bypass requires aligned IFS weather channels")
    base, operational, local = _ifs_channel_layout(config)
    if operational <= 0:
        raise ValueError("Pointwise bypass requires pinned operational 12Z input")
    total = ifs_weather.shape[-1]
    if total not in (base + operational + local, base + operational):
        raise ValueError("IFS weather channel layout does not match pointwise bypass slicing")
    model = config.document["model"]
    data = config.document["data"]
    if "pointwise_bypass_12z" not in model:
        members = model.get("ensemble", {}).get("members", ())
        flagged = [member for member in members if "pointwise_bypass_12z" in member]
        if len(flagged) == 1:
            model = flagged[0]
    requested = model.get("pointwise_bypass_12z", False)
    order = [source for source in ("ifs_oper_12z", "aifs_single_12z", "aifs_single_18z")
             if data.get(f"{source}_snapshot")]
    if requested is True:
        wanted = set(order)
    elif isinstance(requested, list) and requested:
        unknown = [source for source in requested if source not in order]
        if unknown:
            raise ValueError(f"Pointwise bypass sources require pinned 12Z channels: {unknown}")
        wanted = set(requested)
    else:
        raise ValueError("Pointwise bypass expects true or a non-empty source list")
    trunk = [ifs_weather[..., :base]]
    if total == base + operational + local:
        trunk.append(ifs_weather[..., base + operational:])
    main = np.concatenate(trunk, axis=-1) if len(trunk) > 1 else ifs_weather[..., :base]
    bypass_parts = []
    offset = base
    for source in order:
        if source in wanted:
            bypass_parts.append(ifs_weather[..., offset:offset + 3])
        offset += 3
    return main, np.concatenate(bypass_parts, axis=-1)


def _member_fleet_series(result: DayAheadForecast) -> np.ndarray:
    return result.turbines_kw.sum(axis=1) if result.fleet_kw is None else result.fleet_kw


def _weighted_member_blend(predictions: np.ndarray, step_weights: np.ndarray) -> np.ndarray:
    """Blend member predictions with per-step weights, keeping incumbent coverage."""
    weights = step_weights.reshape(
        (len(step_weights),) + (1,) * (predictions.ndim - 2) + (predictions.shape[-1],),
    )
    available = np.isfinite(predictions)
    effective = np.where(available, weights, 0.)
    total = effective.sum(axis=-1)
    combined = (np.where(available, predictions, 0.) * effective).sum(axis=-1)
    incumbent = predictions[..., 0]
    return np.divide(combined, total, out=incumbent.copy(), where=np.isfinite(incumbent) & (total > 0))


def _without_weather_slicing(config: ExperimentConfig) -> ExperimentConfig:
    """Members already receive sliced weather from ``_fit_ensemble``."""
    model = config.document["model"]
    if not (model.get("drop_operational_12z", False) or model.get("drop_operational_12z_sources")):
        return config
    stripped = {key: value for key, value in model.items()
                if key not in {"drop_operational_12z", "drop_operational_12z_sources"}}
    return replace(config, document=config.document | {"model": stripped})


def _fit_ensemble(config, power, weather, schedule, online, issue_days_before, sequence_weather, spatial_weather,
                  ifs_weather, *, observed_wind=None, upwind_lag_features=None, status_abnormal=None):
    settings = config.document["model"]["ensemble"]
    upwind_kwargs = {"upwind_lag_features": upwind_lag_features} if upwind_lag_features is not None else {}
    status_kwargs = {"status_abnormal": status_abnormal} if status_abnormal is not None else {}
    incumbent = {key: value for key, value in config.document["model"].items() if key != "ensemble"}
    members = [replace(config, document=config.document | {"model": model})
               for model in [incumbent, *settings["members"]]]
    members = [replace(member, document=member.document | {"model": {
        key: value for key, value in member.document["model"].items()
        if key != "high_power_release_calibration"}})
        for member in members]
    fit_members = [_without_weather_slicing(member) for member in members]
    member_weather, member_bypass = [], []
    for member in members:
        member_model = member.document["model"]
        if member_model.get("pointwise_bypass_12z"):
            main, bypass = _split_operational_12z_bypass(member, ifs_weather)
            member_weather.append(main)
            member_bypass.append(bypass)
        elif (member_model.get("drop_operational_12z", False)
              or member_model.get("drop_operational_12z_sources")):
            member_weather.append(_drop_operational_12z_channels(member, ifs_weather))
            member_bypass.append(None)
        else:
            member_weather.append(ifs_weather)
            member_bypass.append(None)
    release_calibration = bool(config.document["model"].get("high_power_release_calibration", False))
    online_settings = settings.get("online_aggregation")
    oof_fleet_full = None
    if online_settings is not None:
        if release_calibration:
            raise ValueError("High-power release calibration needs static ensemble weights and training OOF folds")
        active = list(range(len(members)))
        calibration = None
    else:
        fixed = settings.get("fixed_weights")
        frozen = None
        if fixed is not None:
            weights = np.asarray(fixed, dtype=float)
            calibration = {"weights": weights.tolist(),
                           "weight_source": settings.get("weight_source", "fixed_weights")}
        else:
            frozen = (settings["frozen_weights_by_lead"][str(issue_days_before)]
                      if "frozen_weights_by_lead" in settings else settings.get("frozen_weights"))
            if frozen is not None:
                weights = np.asarray(frozen)
                calibration = {"weights": weights.tolist(), "weight_source": settings["weight_source"]}
        if fixed is None and frozen is None or release_calibration:
            holdout = training_oof_schedule(members[0], settings["block_days"], settings["folds"],
                                           issue_days_before=issue_days_before)
            first, stop = holdout[0].prediction.start, holdout[-1].prediction.stop
            oof_period = slice(first, stop)
            oof_estimates, metadata = [], []
            for index, member in enumerate(members):
                folds = training_oof_schedule(member, settings["block_days"], settings["folds"],
                                              issue_days_before=issue_days_before)
                bypass_kwargs = ({"bypass_weather": member_bypass[index]}
                                 if member_bypass[index] is not None else {})
                result = fit_day_ahead(fit_members[index], power, weather, folds, online=online,
                                       sequence_weather=sequence_weather,
                                       issue_days_before=issue_days_before, spatial_weather=spatial_weather,
                                       ifs_weather=member_weather[index], observed_wind=observed_wind,
                                       **bypass_kwargs, **upwind_kwargs, **status_kwargs)
                aggregate = _member_fleet_series(result)
                oof_estimates.append(aggregate[oof_period])
                metadata.append({"type": member.document["model"]["type"], "fits": result.fits})
            labels = power.sum(axis=1)
            if fixed is None and frozen is None:
                min_member_weight = float(settings.get("min_member_weight", 0.0))
                weights, complete_days = fit_fleet_blend(labels[oof_period], np.column_stack(oof_estimates),
                                                        training_capacity_kw(labels[:stop]),
                                                        min_member_weight=min_member_weight)
                origin = config.windows.train_start
                calibration = {
                    "weights": weights.tolist(), "weight_source": "training_oof_fit_fleet_blend",
                    "min_member_weight": min_member_weight,
                    "common_oof_complete_days": complete_days, "member_oof_fits": metadata,
                    "oof_start": (origin + timedelta(days=first // STEPS_PER_DAY)).isoformat(),
                    "oof_end_exclusive": (origin + timedelta(days=stop // STEPS_PER_DAY)).isoformat(),
                }
            if release_calibration:
                oof_blended = blend_with_incumbent(oof_estimates, weights)
                oof_fleet_full = np.full(len(power), np.nan)
                oof_fleet_full[oof_period] = oof_blended
        active = [index for index in range(len(members)) if index == 0 or weights[index] > 0]
    forecast = {index: fit_day_ahead(
                    fit_members[index], power, weather, schedule, online=online,
                    issue_days_before=issue_days_before, sequence_weather=sequence_weather,
                    spatial_weather=spatial_weather, ifs_weather=member_weather[index],
                    observed_wind=observed_wind,
                    **({"bypass_weather": member_bypass[index]}
                       if member_bypass[index] is not None else {}), **upwind_kwargs, **status_kwargs)
                for index in active}
    if online_settings is not None:
        from windpower.fleet.online_ensemble import online_expert_blend

        first, stop = schedule[0].prediction.start, schedule[-1].prediction.stop
        if first >= stop or (stop - first) % STEPS_PER_DAY:
            raise ValueError("Online aggregation requires complete aligned target days")
        days = (stop - first) // STEPS_PER_DAY
        labels = power.sum(axis=1)
        train_stop = (config.windows.train_end_exclusive - config.windows.train_start).days * STEPS_PER_DAY
        capacity = training_capacity_kw(labels[:train_stop])
        member_estimates = np.column_stack([
            _member_fleet_series(forecast[index])[first:stop] for index in active
        ])
        aggregation = online_expert_blend(
            labels[first:stop].reshape(days, STEPS_PER_DAY),
            member_estimates.reshape(days, STEPS_PER_DAY, len(active)),
            capacity, mode=online_settings["mode"],
            parameters={key: value for key, value in online_settings.items() if key != "mode"},
            issue_days_before=issue_days_before,
        )
        step_weights = np.repeat(aggregation.weights_by_day, STEPS_PER_DAY, axis=0)
        turbine_members = np.stack(
            [forecast[index].turbines_kw[first:stop] for index in active], axis=-1,
        )
        blended = np.full_like(power, np.nan)
        blended[first:stop] = _weighted_member_blend(turbine_members, step_weights)
        fleet = None
        if any(result.fleet_kw is not None for result in forecast.values()):
            fleet = np.full(len(power), np.nan)
            fleet[first:stop] = aggregation.blended
        calibration = {
            "weights": aggregation.weights_by_day[-1].tolist(),
            "weight_source": online_settings["mode"],
            "online_aggregation": aggregation.audit,
        }
    else:
        blended = blend_with_incumbent([forecast[index].turbines_kw for index in active], weights[active])
        fleet = None
        if any(result.fleet_kw is not None for result in forecast.values()):
            estimates = [_member_fleet_series(result) for result in forecast.values()]
            fleet = blend_with_incumbent(estimates, weights[active])
    fits = forecast[0].fits
    fits[0]["ensemble_calibration"] = calibration | {"member_final_fits": {
        str(index): fit.fits for index, fit in forecast.items() if index != 0
    }}
    return DayAheadForecast(blended, fleet, fits, oof_fleet_full)

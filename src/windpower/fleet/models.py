"""Fleet model interfaces and the registered D+1 estimators."""
from __future__ import annotations

from abc import ABC, abstractmethod
from itertools import product
import json
import os
from dataclasses import dataclass
from pathlib import Path
from subprocess import CalledProcessError, run
from tempfile import TemporaryDirectory

import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping
from scipy.optimize import minimize
from scipy.special import ndtr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from windpower.data.scada_grid import STEPS_PER_DAY
from windpower.evaluation.guangxi import CAPACITY_FLOOR_FRACTION
from windpower.evaluation.scada_scores import basic_metrics
from windpower.fleet.features import POWER_LAG, STEPS_PER_HOUR, curve_inputs, feature_rows
from windpower.fleet.sequence_network import train_network
from windpower.fleet.tide_network import train_tide
from windpower.fleet.transformer_network import train_rolling_transformer, train_transformer
from windpower.models.physics import PhysicsCurve

MODELS = ("weighted_curve", "physics_curve", "lightgbm")


class BaseFleetModel(ABC):
    """Fit on caller-selected training data and predict power in kW."""

    def __init__(self, *, prediction_bounds: tuple[float | None, float | None] | None = None):
        self.prediction_bounds = prediction_bounds

    @abstractmethod
    def fit(self, features: np.ndarray, power: np.ndarray) -> BaseFleetModel:
        """Fit the estimator and return self."""

    @abstractmethod
    def predict(self, features: np.ndarray) -> np.ndarray:
        """Return one prediction per feature row."""

    def _postprocess(self, prediction: np.ndarray) -> np.ndarray:
        if self.prediction_bounds is None:
            return prediction
        return np.clip(prediction, *self.prediction_bounds)


def inverse_denominator_weights(
    reference: np.ndarray, capacity_kw: float, exponent: float = 2, floor: float = CAPACITY_FLOOR_FRACTION,
) -> np.ndarray:
    """Use mean-one weights based on the Guangxi denominator and training capacity."""
    denominator = np.maximum(reference / capacity_kw, floor)
    weights = denominator ** (-exponent)
    return weights / weights.mean()


HIGH_POWER_RELEASE_THRESHOLD_RATIO = 0.35
HIGH_POWER_RELEASE_BETA_GRID = tuple(round(0.01 * index, 2) for index in range(36))


def high_power_release_adjust(
    prediction: np.ndarray, capacity_kw: float, beta: float,
    threshold_ratio: float = HIGH_POWER_RELEASE_THRESHOLD_RATIO,
) -> np.ndarray:
    """Release predicted high-power output above ``threshold_ratio * capacity``.

    Rows at or below the threshold are returned bit-for-bit unchanged;
    rows above it add ``beta * (prediction - threshold)`` and clip to capacity.
    """
    values = np.asarray(prediction, dtype=float)
    if not np.isfinite(capacity_kw) or capacity_kw <= 0:
        raise ValueError("High-power release needs a positive capacity")
    if (isinstance(beta, bool) or not isinstance(beta, (int, float))
            or not np.isfinite(beta) or beta < 0.):
        raise ValueError("High-power release beta must be a finite nonnegative number")
    if (isinstance(threshold_ratio, bool) or not isinstance(threshold_ratio, (int, float))
            or not np.isfinite(threshold_ratio) or not 0. < float(threshold_ratio) < 1.):
        raise ValueError("High-power release threshold ratio must be within (0, 1)")
    threshold = float(threshold_ratio) * float(capacity_kw)
    adjusted = values.copy()
    active = np.isfinite(values) & (values > threshold)
    adjusted[active] = np.clip(
        values[active] + float(beta) * (values[active] - threshold), 0., float(capacity_kw),
    )
    return adjusted


def fit_high_power_release(
    actual: np.ndarray, prediction: np.ndarray, capacity_kw: float, *,
    threshold_ratio: float = HIGH_POWER_RELEASE_THRESHOLD_RATIO,
    beta_grid=HIGH_POWER_RELEASE_BETA_GRID,
) -> tuple[float, dict]:
    """Choose one scalar beta on complete training OOF days by GX mean accuracy."""
    if not np.isfinite(capacity_kw) or capacity_kw <= 0:
        raise ValueError("High-power release needs a positive training capacity")
    actual = np.asarray(actual, dtype=float).reshape(-1, STEPS_PER_DAY)
    prediction = np.asarray(prediction, dtype=float).reshape(-1, STEPS_PER_DAY)
    if actual.shape != prediction.shape:
        raise ValueError("OOF labels and predictions must share the daily grid")
    complete = np.isfinite(actual).all(axis=1) & np.isfinite(prediction).all(axis=1)
    complete_days = int(complete.sum())
    if not complete_days:
        raise ValueError("No complete training OOF days for high-power release calibration")
    labels = actual[complete]
    values = prediction[complete]
    denominator = np.maximum(labels, CAPACITY_FLOOR_FRACTION * capacity_kw)
    grid = sorted({float(beta) for beta in beta_grid})
    if not grid or any(beta < 0. for beta in grid):
        raise ValueError("High-power release beta grid must be nonnegative")
    scores = []
    for beta in grid:
        adjusted = high_power_release_adjust(values, capacity_kw, beta, threshold_ratio)
        mse = np.mean(((adjusted - labels) / denominator) ** 2, axis=1)
        scores.append(float(np.mean(1. - np.sqrt(mse))))
    best_index = int(np.argmax(scores))
    best_beta = float(grid[best_index])
    return best_beta, {
        "beta": best_beta,
        "threshold_ratio": float(threshold_ratio),
        "beta_bounds": [float(min(grid)), float(max(grid))],
        "complete_oof_days": complete_days,
        "oof_mean_daily_accuracy": scores[best_index],
        "oof_mean_daily_accuracy_beta0": scores[grid.index(0.0)] if 0.0 in grid else None,
        "objective": "gx_day_ahead_proxy_accuracy",
    }


def fleet_shared_denominator_weights(
    power: np.ndarray, fleet_power: np.ndarray, capacity_kw: float, fleet_capacity_kw: float,
    exponent: float = 2, floor: float = CAPACITY_FLOOR_FRACTION,
) -> np.ndarray:
    """Share the fleet-sum Guangxi denominator across turbines, falling back per row.

    Rows where every turbine is present use ``max(S_t / C_f, floor) ** -exponent``;
    rows where the fleet sum is unavailable keep the turbine's own denominator
    weight. The returned vector is mean-normalized to match the turbine scope.
    """
    power = np.asarray(power, dtype=float)
    fleet_power = np.asarray(fleet_power, dtype=float)
    if power.shape != fleet_power.shape:
        raise ValueError("Fleet power must align with turbine power")
    if not np.isfinite(capacity_kw) or capacity_kw <= 0:
        raise ValueError("A positive turbine training capacity is required")
    if not np.isfinite(fleet_capacity_kw) or fleet_capacity_kw <= 0:
        raise ValueError("A positive fleet training capacity is required")
    if power.size == 0:
        raise ValueError("Fleet weights require at least one training row")
    complete = np.isfinite(fleet_power) & np.isfinite(power)
    own = np.maximum(power / capacity_kw, floor) ** (-exponent)
    fleet = np.maximum(fleet_power / fleet_capacity_kw, floor) ** (-exponent)
    weights = np.where(complete, fleet, own)
    if not np.isfinite(weights).all() or weights.mean() <= 0:
        raise ValueError("Fleet weights require finite nonnegative training power")
    return weights / weights.mean()


PRIMARY_SCALAR_WIND_SPEED_FEATURES = frozenset({
    "gfs_wind_speed",
    "ifs_ens_wind_speed",
    "gefs_ens_wind_speed",
    "ifs_oper_12z_wind_speed",
    "aifs_single_12z_wind_speed",
    "aifs_single_18z_wind_speed",
    "local_ifs_wind_speed",
})


def is_primary_scalar_wind_speed(name: str) -> bool:
    """Match only exact main scalar wind-speed channels, never u/v, spread or differences."""
    if name in PRIMARY_SCALAR_WIND_SPEED_FEATURES:
        return True
    return name.startswith("local_ifs_turbine_") and name.endswith("_wind_speed")


def monotone_wind_speed_constraints(feature_names) -> tuple[list[int], list[str]]:
    """Build LightGBM monotone constraints (+1 only for primary scalar wind speed columns)."""
    names = list(feature_names)
    if len(names) != len(set(names)):
        raise ValueError("Monotone constraints require unique feature names")
    constraints = []
    selected = []
    for name in names:
        if is_primary_scalar_wind_speed(name):
            constraints.append(1)
            selected.append(name)
        else:
            constraints.append(0)
    return constraints, selected


def suspect_operation_weights(wind, power, capacity_kw: float, settings: dict) -> np.ndarray:
    """Downweight suspected curtailed/outage examples in the caller's training data.

    Default mode is the registered binary rule. ``availability_curve`` mode fits a
    healthy power-curve envelope on the passed training rows only and grades
    weights by the deficit below that envelope.
    """
    if settings.get("mode") == "availability_curve":
        from windpower.fleet.curtailment import curtailment_weights, fit_healthy_power_curve

        wind_full = np.broadcast_to(np.asarray(wind, dtype=float), np.shape(power))
        quantile = settings.get("quantile", .85)
        kwargs = {"threshold": settings.get("threshold", .20),
                  "alpha": settings.get("decay_alpha", 6.),
                  "minimum": settings.get("minimum_weight", .20)}
        capacity = np.asarray(capacity_kw, dtype=float)
        if capacity.size > 1:
            if power.ndim != 3 or capacity.size != power.shape[1]:
                raise ValueError("Per-turbine availability weights require (days, turbines, points) power")
            columns = []
            for index, limit in enumerate(capacity.ravel()):
                curve = fit_healthy_power_curve(wind_full[:, index], power[:, index], float(limit),
                                                quantile=quantile)
                columns.append(curtailment_weights(wind_full[:, index], power[:, index], float(limit), curve,
                                                   **kwargs))
            return np.stack(columns, axis=1)
        curve = fit_healthy_power_curve(wind_full, power, float(capacity), quantile=quantile)
        return curtailment_weights(wind_full, power, float(capacity), curve, **kwargs)
    affected = (wind >= settings["minimum_wind_ms"]) & (power <= capacity_kw * settings["maximum_power_fraction"])
    return np.where(affected, settings["weight_factor"], 1.)


def _run_sequence_worker(python, script, config, arrays):
    with TemporaryDirectory(prefix="windpower-sequence-") as temporary:
        source = Path(temporary) / "training.npz"
        destination = Path(temporary) / "result.npz"
        np.savez(source, **arrays, config=json.dumps(config))
        try:
            run([python, Path(__file__).with_name(script), source, destination], check=True)
        except (OSError, CalledProcessError) as exc:
            raise ValueError(f"Training in the configured PyTorch environment failed: {exc}") from exc
        with np.load(destination, allow_pickle=False) as data:
            return dict(data)


class WeightedCurveModel(BaseFleetModel):
    """Ridge regression over spline wind speed and the remaining linear features."""

    def __init__(self, settings: dict, *, exponent: float = 2, prediction_bounds=None):
        super().__init__(prediction_bounds=prediction_bounds)
        self.exponent = exponent
        self.spline = SplineTransformer(
            n_knots=settings["curve_quantile_knots"], degree=settings["curve_degree"],
            knots="quantile", extrapolation="constant", include_bias=False,
        )
        self.scaler = StandardScaler()
        self.regressor = Ridge(alpha=settings["ridge_alpha"])

    def fit(
        self, features: np.ndarray, power: np.ndarray, *, policy_reference=None, capacity_kw: float | None = None,
    ) -> WeightedCurveModel:
        """Fit on finite rows; an optional policy reference supplies weights."""
        reference = power if policy_reference is None else policy_reference
        train = feature_rows(features) & np.isfinite(power) & np.isfinite(reference)
        if not train.any():
            raise ValueError("No usable training rows or forecast inputs")
        capacity = np.max(reference[np.isfinite(reference)]) if capacity_kw is None else capacity_kw
        if capacity <= 0:
            raise ValueError("A positive training capacity proxy is required")
        self.training_points_ = int(train.sum())
        x_train = features[train]
        design = np.column_stack((self.spline.fit_transform(x_train[:, :1]), x_train[:, 1:]))
        design = self.scaler.fit_transform(design)
        weights = inverse_denominator_weights(reference[train], capacity, self.exponent)
        self.regressor.fit(design, power[train], sample_weight=weights)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        available = feature_rows(features)
        forecast = np.full(len(features), np.nan)
        if available.any():
            usable = features[available]
            design = np.column_stack((self.spline.transform(usable[:, :1]), usable[:, 1:]))
            forecast[available] = self.regressor.predict(self.scaler.transform(design))
        return self._postprocess(forecast)


class PhysicsCurveModel(BaseFleetModel):
    """Effective cubic curve over the wind speed in the first feature column."""

    def __init__(self, settings: dict, *, prediction_bounds=None):
        super().__init__(prediction_bounds=prediction_bounds)
        self.settings = settings

    def fit(self, features: np.ndarray, power: np.ndarray) -> PhysicsCurveModel:
        self.scale_kw_ = float(np.max(power, initial=0))
        if self.scale_kw_ <= 0:
            raise ValueError("Each turbine needs positive power in its training data")
        self.curve_ = PhysicsCurve.fit(
            features[:, 0], power / self.scale_kw_, self.settings, allow_negative_labels=True,
        )
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        speed = features[:, 0]
        available = np.isfinite(speed)
        prediction = np.full(len(speed), np.nan)
        prediction[available] = self.scale_kw_ * self.curve_.predict(speed[available])
        return self._postprocess(prediction)

    def parameters(self) -> dict:
        return {
            **self.curve_.parameters(), "plateau_kw": self.curve_.plateau * self.scale_kw_,
        }


class LightGBMFleetModel(BaseFleetModel):
    """Denominator-weighted LightGBM with native missing feature handling.

    When ``hurdle_active_threshold_ratio`` is enabled, an auxiliary binary
    classifier learns the active probability above the threshold and the GX
    regressor is fitted only on active rows. The final prediction is the product
    ``P(active | x) * clip(mu_positive(x), 0, capacity)``. Degenerate training
    folds fall back to the original single-stage regressor.
    """

    HURDLE_MIN_CLASS_SAMPLES = 10

    def __init__(
        self, settings: dict, *, capacity_kw: float, prediction_threads: int = 1,
        early_stopping_rounds: int | None = None, prediction_bounds=None,
        weighted: bool = True, weight_exponent: float = 2, weight_floor: float = CAPACITY_FLOOR_FRACTION,
        hurdle_active_threshold_ratio: float | None = None,
    ):
        super().__init__(prediction_bounds=prediction_bounds)
        if hurdle_active_threshold_ratio is not None:
            if (isinstance(hurdle_active_threshold_ratio, bool)
                    or not isinstance(hurdle_active_threshold_ratio, (int, float, np.integer, np.floating))
                    or not np.isfinite(hurdle_active_threshold_ratio)
                    or not 0. < float(hurdle_active_threshold_ratio) < 1.):
                raise ValueError("hurdle_active_threshold_ratio must be null or within (0, 1)")
            hurdle_active_threshold_ratio = float(hurdle_active_threshold_ratio)
        self.settings = settings
        self.capacity_kw = capacity_kw
        self.prediction_threads = prediction_threads
        self.early_stopping_rounds = early_stopping_rounds
        self.weighted = weighted
        self.weight_exponent = weight_exponent
        self.weight_floor = weight_floor
        self.hurdle_active_threshold_ratio = hurdle_active_threshold_ratio

    def _resolve_weights(self, power, sample_weight, temporal_weight, training_multiplier):
        if sample_weight is not None:
            if not self.weighted:
                raise ValueError("Explicit sample weights require a weighted model")
            weights = np.asarray(sample_weight, dtype=float)
            if weights.shape != power.shape or not np.isfinite(weights).all() or weights.mean() <= 0:
                raise ValueError("Training sample weights must match labels and be finite and positive")
        else:
            weights = self._weights(power) if self.weighted else None
        if temporal_weight is not None:
            temporal = np.asarray(temporal_weight, dtype=float)
            if temporal.shape != power.shape or not np.isfinite(temporal).all() or temporal.mean() <= 0:
                raise ValueError("Temporal sample weights must match labels and be finite and positive")
            weights = temporal if weights is None else weights * temporal
            weights = weights / weights.mean()
        if training_multiplier is not None:
            weights = training_multiplier if weights is None else weights * training_multiplier
            weights = weights / weights.mean()
        return weights

    def fit(
        self, features: np.ndarray, power: np.ndarray, *,
        validation: tuple[np.ndarray, np.ndarray] | None = None,
        training_multiplier: np.ndarray | None = None,
        validation_metric=None,
        sample_weight: np.ndarray | None = None,
        validation_sample_weight: np.ndarray | None = None,
        temporal_weight: np.ndarray | None = None,
        validation_temporal_weight: np.ndarray | None = None,
    ) -> LightGBMFleetModel:
        """Use a caller-supplied later inner fold when early stopping is enabled."""
        options = {}
        if self.early_stopping_rounds is not None:
            if self.early_stopping_rounds <= 0 or validation is None:
                raise ValueError("Early stopping needs positive rounds and an inner validation fold")
            validation_x, validation_y = validation
            options = {
                "eval_X": validation_x, "eval_y": validation_y,
                "callbacks": [early_stopping(self.early_stopping_rounds, verbose=False)],
            }
            if self.weighted or validation_temporal_weight is not None:
                if validation_sample_weight is not None:
                    eval_weights = np.asarray(validation_sample_weight, dtype=float)
                elif self.weighted:
                    eval_weights = self._weights(validation_y)
                else:
                    eval_weights = np.ones_like(validation_y, dtype=float)
                if validation_temporal_weight is not None:
                    temporal = np.asarray(validation_temporal_weight, dtype=float)
                    if (temporal.shape != validation_y.shape or not np.isfinite(temporal).all()
                            or temporal.mean() <= 0):
                        raise ValueError("Validation temporal weights must match validation labels and be positive")
                    eval_weights = eval_weights * temporal
                if (eval_weights.shape != validation_y.shape or not np.isfinite(eval_weights).all()
                        or eval_weights.mean() <= 0):
                    raise ValueError("Validation sample weights must match validation labels")
                options["eval_sample_weight"] = [eval_weights / eval_weights.mean()]
            if validation_metric is not None:
                options["eval_metric"] = validation_metric
        weights = self._resolve_weights(power, sample_weight, temporal_weight, training_multiplier)
        self.classifier_booster_ = None
        self.hurdle_used_ = False
        self.hurdle_positive_share_ = None
        threshold = self.hurdle_active_threshold_ratio
        active = None
        if threshold is not None:
            active = np.asarray(power, dtype=float) >= threshold * self.capacity_kw
            positives = int(np.count_nonzero(active))
            negatives = int(len(active) - positives)
            self.hurdle_positive_share_ = float(positives / len(active)) if len(active) else 0.
            self.hurdle_used_ = bool(
                positives >= self.HURDLE_MIN_CLASS_SAMPLES and negatives >= self.HURDLE_MIN_CLASS_SAMPLES)
        if self.hurdle_used_:
            classifier_settings = dict(self.settings) | {"objective": "binary", "metric": "None"}
            classifier = LGBMClassifier(**classifier_settings)
            classifier_options = dict(options)
            if "eval_y" in classifier_options:
                classifier_options["eval_y"] = (
                    np.asarray(classifier_options["eval_y"], dtype=float) >= threshold * self.capacity_kw).astype(int)
            if "eval_X" in classifier_options:
                classifier_options["eval_metric"] = "binary_logloss"
            classifier.fit(features, active.astype(int), sample_weight=weights, **classifier_options)
            self.classifier_booster_ = classifier.booster_
            positive_power = np.asarray(power, dtype=float)[active]
            positive_weights = None if weights is None else np.asarray(weights, dtype=float)[active]
            if positive_weights is not None:
                positive_weights = positive_weights / positive_weights.mean()
            regressor_options = {}
            if options:
                validation_x, validation_y = validation
                validation_active = np.asarray(validation_y, dtype=float) >= threshold * self.capacity_kw
                if validation_active.sum() >= 2:
                    regressor_options = {
                        "eval_X": validation_x[validation_active],
                        "eval_y": np.asarray(validation_y, dtype=float)[validation_active],
                        "callbacks": list(options["callbacks"]),
                    }
                    if "eval_sample_weight" in options:
                        eval_weight = np.asarray(options["eval_sample_weight"][0], dtype=float)[validation_active]
                        regressor_options["eval_sample_weight"] = [eval_weight / eval_weight.mean()]
                    if "eval_metric" in options:
                        regressor_options["eval_metric"] = validation_metric
            model = LGBMRegressor(**self.settings)
            model.fit(features[active], positive_power, sample_weight=positive_weights, **regressor_options)
            self.booster_ = model.booster_
            return self
        model = LGBMRegressor(**self.settings)
        model.fit(features, power, sample_weight=weights, **options)
        self.booster_ = model.booster_
        return self

    def _weights(self, power):
        return inverse_denominator_weights(power, self.capacity_kw, self.weight_exponent, self.weight_floor)

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.hurdle_active_threshold_ratio is not None and self.classifier_booster_ is not None:
            probability = self.classifier_booster_.predict(features, num_threads=self.prediction_threads)
            positive_mean = self.booster_.predict(features, num_threads=self.prediction_threads)
            prediction = probability * np.clip(positive_mean, 0., self.capacity_kw)
            return self._postprocess(prediction)
        return self._postprocess(self.booster_.predict(features, num_threads=self.prediction_threads))


class FleetResidualModel:
    """A regularized correction fitted only to out-of-fold fleet residuals."""

    def __init__(self, alpha: float, capacity_kw: float):
        self.capacity_kw = capacity_kw
        self.regressor = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, design, target):
        eligible = feature_rows(design) & np.isfinite(target)
        if not eligible.any():
            raise ValueError("No complete weather and out-of-fold fleet residual pairs")
        rows, labels = design[eligible], target[eligible]
        self.training_points_ = len(labels)
        self.regressor.fit(rows, labels - rows[:, 0],
                           ridge__sample_weight=inverse_denominator_weights(labels, self.capacity_kw))
        return self

    def predict(self, design):
        # Keep the original prediction when an incomplete weather day has no correction.
        forecast = design[:, 0].copy()
        usable = feature_rows(design)
        if usable.any():
            forecast[usable] += self.regressor.predict(design[usable])
        return forecast


class WeightedTreeModel(BaseFleetModel):
    """Apply the fleet training weights to an alternative missing-aware tree estimator."""

    def __init__(self, kind, settings, *, capacity_kw, weighted, prediction_bounds=None):
        super().__init__(prediction_bounds=prediction_bounds)
        self.capacity_kw = capacity_kw
        self.weighted = weighted
        if kind == "catboost":
            from catboost import CatBoostRegressor

            self.estimator = CatBoostRegressor(**(settings | {"allow_writing_files": False, "thread_count": 1}))
        else:
            self.estimator = HistGradientBoostingRegressor(**(settings | {"early_stopping": False}))

    def fit(self, features, power, *, training_multiplier=None, sample_weight=None, temporal_weight=None):
        if sample_weight is not None:
            if not self.weighted:
                raise ValueError("Explicit sample weights require a weighted model")
            weights = np.asarray(sample_weight, dtype=float)
            if weights.shape != power.shape or not np.isfinite(weights).all() or weights.mean() <= 0:
                raise ValueError("Training sample weights must match labels and be finite and positive")
        else:
            weights = inverse_denominator_weights(power, self.capacity_kw) if self.weighted else None
        if temporal_weight is not None:
            temporal = np.asarray(temporal_weight, dtype=float)
            if temporal.shape != power.shape or not np.isfinite(temporal).all() or temporal.mean() <= 0:
                raise ValueError("Temporal sample weights must match labels and be finite and positive")
            weights = temporal if weights is None else weights * temporal
            weights = weights / weights.mean()
        if training_multiplier is not None:
            weights = training_multiplier if weights is None else weights * training_multiplier
            weights = weights / weights.mean()
        self.estimator.fit(features, power, sample_weight=weights)
        return self

    def predict(self, features):
        return self._postprocess(self.estimator.predict(features))


class DaySequenceModel:
    """Map a full issued day of inputs to a native 144-point power curve."""

    def __init__(self, kind, params, *, capacity_kw, weighted, prediction_bounds=None):
        self.kind = kind
        self.params = params
        self.capacity_kw = capacity_kw
        self.weighted = weighted
        self.prediction_bounds = prediction_bounds

    def _inputs(self, features):
        available = np.isfinite(features)
        standardized = np.where(available, (features - self.center_) / self.scale_, 0.)
        design = np.concatenate((standardized, (~available).astype(float)), axis=2)
        return design.astype(np.float32).reshape(len(features), -1)

    def fit(self, features, power, multiplier):
        finite = np.isfinite(features)
        count = np.maximum(finite.sum(axis=(0, 1)), 1)
        self.center_ = np.where(finite, features, 0.).sum(axis=(0, 1)) / count
        variance = np.where(finite, (features - self.center_) ** 2, 0.).sum(axis=(0, 1)) / count
        self.scale_ = np.where(variance > 0, np.sqrt(variance), 1.)
        x = self._inputs(features)
        y = power / self.capacity_kw
        if self.kind == "day_ridge":
            complete = np.isfinite(y).all(axis=1)
            if not complete.any():
                raise ValueError("Day Ridge requires at least one complete training power curve")
            weights = (np.maximum(y[complete], CAPACITY_FLOOR_FRACTION) ** -2
                       if self.weighted else np.ones_like(y[complete]))
            weights = (weights * multiplier[complete]).mean(axis=1)
            self.estimator = Ridge(alpha=self.params["alpha"]).fit(x[complete], y[complete], sample_weight=weights)
            self.training_points_ = int(complete.sum()) * STEPS_PER_DAY
        else:
            self._fit_network(x, y, multiplier)
            self.training_points_ = int(np.count_nonzero(np.isfinite(y)))
        return self

    def _fit_network(self, x, y, multiplier):
        python = os.environ.get("WINDPOWER_TORCH_PYTHON")
        if not python:
            self.layers_, self.runtime_ = train_network(x, y, multiplier, self.params, self.weighted)
            return

        data = _run_sequence_worker(python, "sequence_network.py", {"params": self.params, "weighted": self.weighted},
                                    {"x": x, "y": y, "multiplier": multiplier})
        self.layers_ = [data[f"arr_{index}"] for index in range(4)]
        self.runtime_ = json.loads(data["runtime"].item())

    def predict(self, features):
        x = self._inputs(features)
        if self.kind == "day_ridge":
            result = self.estimator.predict(x) * self.capacity_kw
        else:
            weight1, bias1, weight2, bias2 = self.layers_
            hidden = x @ weight1.T + bias1
            hidden *= ndtr(hidden)
            result = (hidden @ weight2.T + bias2).astype(float) * self.capacity_kw
        return np.clip(result, *self.prediction_bounds) if self.prediction_bounds else result


def _masked_standardizer(training, axes):
    finite = np.isfinite(training)
    counts = np.maximum(finite.sum(axis=axes, keepdims=True), 1)
    center = np.where(finite, training, 0.).sum(axis=axes, keepdims=True) / counts
    variance = np.where(finite, (training - center) ** 2, 0.).sum(axis=axes, keepdims=True) / counts
    scale = np.where(variance > 1e-12, np.sqrt(variance), 1.)

    def transform(values):
        valid = np.isfinite(values)
        standardized = np.where(valid, (values - center) / scale, 0.)
        return np.concatenate((standardized, valid), axis=-1).astype(np.float32)

    return transform


def fit_rolling_transformer(settings, features, labels, forecast_features, capacity):
    transform = _masked_standardizer(features, (0,))
    arrays = {
        "x": transform(features), "future": transform(forecast_features), "labels": (labels / capacity).astype(np.float32),
    }
    if python := os.environ.get("WINDPOWER_TORCH_PYTHON"):
        result = _run_sequence_worker(python, "transformer_network.py", settings | {"rolling": True}, arrays)
        predictions, runtime = result["predictions"], json.loads(result["runtime"].item())
    else:
        predictions, runtime = train_rolling_transformer(arrays, settings)
    return predictions * capacity, runtime


@dataclass(frozen=True)
class TransformerTraining:
    days: np.ndarray
    capacity: np.ndarray
    fleet_capacity: float
    turbine_weight: np.ndarray
    fleet_weight: np.ndarray
    scada_status_downweighted_points: int = 0
    scada_status_training_points: int = 0


class DayTransformerModel:
    """Fit and predict joint turbine curves within one runtime invocation."""

    network_script = "transformer_network.py"

    def __init__(self, settings):
        self.settings = settings

    def fit_predict(self, weather, padding, history, power, refit, prediction, *, selection, inner,
                    early_stop=None, memory=None, bypass=None):
        arrays = {}

        def pack(stage, training, forecast_name, forecast_days):
            to_weather = _masked_standardizer(weather[training.days], (0, 1))
            to_history = _masked_standardizer(history[training.days], (0, 1, 3))
            to_memory = _masked_standardizer(memory[training.days], (0, 1)) if memory is not None else None
            to_bypass = _masked_standardizer(bypass[training.days], (0, 1)) if bypass is not None else None
            bypass_channels = bypass.shape[-1] if bypass is not None else 0
            for split, indices in ((stage, training.days), (forecast_name, forecast_days)):
                arrays[f"{split}_weather"] = to_weather(weather[indices])
                arrays[f"{split}_padding"] = padding[indices]
                arrays[f"{split}_history"] = to_history(history[indices])
                if to_bypass is not None:
                    values = to_bypass(bypass[indices])
                    arrays[f"{split}_bypass"] = values[..., :bypass_channels].astype(np.float32)
                    arrays[f"{split}_bypass_mask"] = values[..., bypass_channels:] > .5
                if to_memory is not None:
                    arrays[f"{split}_memory"] = to_memory(memory[indices])
                    arrays[f"{split}_memory_padding"] = ~np.isfinite(memory[indices]).any(axis=-1)
            arrays[f"{stage}_power"] = power[training.days].astype(np.float32)
            arrays[f"{stage}_capacity"] = training.capacity.astype(np.float32)
            arrays[f"{stage}_fleet_capacity"] = np.asarray(training.fleet_capacity, dtype=np.float32)
            arrays[f"{stage}_turbine_weight"] = training.turbine_weight.astype(np.float32)
            arrays[f"{stage}_fleet_weight"] = training.fleet_weight.astype(np.float32)

        pack("refit", refit, "predict", prediction)
        if early_stop is None:
            pack("train", selection, "inner", inner)
            arrays["inner_power"] = power[inner].astype(np.float32)
        settings = self.settings | {"early_stop": early_stop}
        if python := os.environ.get("WINDPOWER_TORCH_PYTHON"):
            result = _run_sequence_worker(python, self.network_script, settings, arrays)
            return result["predictions"], json.loads(result["runtime"].item())
        try:
            return self._train(arrays, settings)
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            raise ValueError("Set WINDPOWER_TORCH_PYTHON to a compatible Python with PyTorch") from exc

    def _train(self, arrays, settings):
        return train_transformer(arrays, settings)


class DayTideModel(DayTransformerModel):
    """Attention-free TiDE D+1 encoder-decoder sharing the DayTransformer data contract."""

    network_script = "tide_network.py"

    def _train(self, arrays, settings):
        return train_tide(arrays, settings)


def fit_fleet_blend(actual, predictions, capacity_kw, min_member_weight=0.0):
    """Fit nonnegative sum-to-one weights on common complete OOF days."""
    if (isinstance(min_member_weight, bool) or not isinstance(min_member_weight, (int, float, np.floating, np.integer))
            or not np.isfinite(min_member_weight) or not 0.0 <= min_member_weight <= 0.5):
        raise ValueError("min_member_weight must be a finite number within [0.0, 0.5]")
    min_member_weight = float(min_member_weight)
    actual = actual.reshape(-1, STEPS_PER_DAY)
    predictions = predictions.reshape(*actual.shape, -1)
    complete = np.isfinite(actual).all(axis=1) & np.isfinite(predictions).all(axis=(1, 2))
    if not complete.any():
        raise ValueError("No common complete training OOF days for ensemble weights")
    target = actual[complete]
    errors = ((predictions[complete] - target[:, :, None])
              / np.maximum(target, CAPACITY_FLOOR_FRACTION * capacity_kw)[:, :, None])
    n_members = predictions.shape[-1]

    def loss(weights):
        residual = errors @ weights
        rmse = np.sqrt(np.mean(residual ** 2, axis=1) + 1e-12)
        gradient = ((errors * residual[:, :, None]).mean(axis=1) / rmse[:, None]).mean(axis=0)
        return rmse.mean(), gradient

    result = minimize(loss, np.full(n_members, 1. / n_members), method="SLSQP", jac=True,
                      bounds=[(min_member_weight, 1. - min_member_weight)] * n_members,
                      constraints=[{"type": "eq", "fun": lambda weights: weights.sum() - 1.}],
                      options={"ftol": 1e-10})
    if not result.success:
        raise ValueError(f"Could not fit OOF ensemble weights: {result.message}")
    if min_member_weight > 0.:
        values = np.clip(result.x, min_member_weight, 1. - min_member_weight)
    else:
        values = np.maximum(result.x, 0.)
    return values / values.sum(), int(complete.sum())


def blend_with_incumbent(predictions, weights):
    """Blend available members on incumbent rows, retaining its coverage."""
    prediction = np.stack(predictions, axis=-1)
    available = np.isfinite(prediction)
    total = available @ weights
    combined = np.where(available, prediction, 0.) @ weights
    incumbent = prediction[..., 0]
    return np.divide(combined, total, out=incumbent.copy(), where=np.isfinite(incumbent) & (total > 0))


def search_lightgbm(settings, capacity_kw, train, inner, inner_positions, multiplier) -> dict:
    """Select one loss/weight profile on a chronological training-only holdout."""
    search = settings["weight_search"]
    _, groups, counts = np.unique(inner_positions // STEPS_PER_DAY, return_inverse=True, return_counts=True)
    complete_days = counts == STEPS_PER_DAY
    denominator = np.maximum(inner[1], CAPACITY_FLOOR_FRACTION * capacity_kw)

    def daily_error(y, prediction):
        squared = ((prediction - y) / denominator) ** 2
        errors = np.sqrt(np.bincount(groups, weights=squared) / counts)
        selected = errors[complete_days] if complete_days.any() else errors
        return "gx_daily_error", float(selected.mean()), False

    def fit(exponent, floor, objective, regularization):
        params = settings["params"] | {"objective": objective, "reg_lambda": regularization, "metric": "None"}
        tree = LightGBMFleetModel(params, capacity_kw=capacity_kw, weight_exponent=exponent,
                                 weight_floor=floor, early_stopping_rounds=settings["early_stopping"]["rounds"])
        tree.fit(*train, validation=inner, training_multiplier=multiplier, validation_metric=daily_error)
        score = daily_error(inner[1], tree.predict(inner[0]))[1]
        return score, {"exponent": exponent, "floor": floor, "objective": objective,
                       "reg_lambda": regularization, "n_estimators": int(tree.booster_.best_iteration)}

    original = settings["params"]["reg_lambda"]
    scores = [fit(exponent, floor, objective, original)
              for exponent, floor, objective in product(search["exponents"], search["floors"], search["objectives"])
              if exponent != 0 or floor == search["floors"][0]]
    best = min(scores, key=lambda pair: pair[0])[1]
    scores.extend(fit(best["exponent"], best["floor"], best["objective"], strength)
                  for strength in search["regularization"] if strength != original)
    return min(scores, key=lambda pair: pair[0])[1]


def fit_curves(inputs, power, fit_stop, eval_start, eval_end, exponents, protocol, *, policy_reference=None,
               include_training=False):
    if not 0 < fit_stop <= eval_start < eval_end <= len(inputs) or len(power) != len(inputs):
        raise ValueError("Invalid fit and evaluation boundaries")
    if not feature_rows(inputs[eval_start:eval_end]).any():
        raise ValueError("No usable training rows or forecast inputs")
    reference = None if policy_reference is None else policy_reference[:fit_stop]
    predict_start = 0 if include_training else eval_start
    predictions = {}
    training_points = 0
    for exponent in exponents:
        model = WeightedCurveModel(protocol, exponent=exponent)
        model.fit(inputs[:fit_stop], power[:fit_stop], policy_reference=reference)
        predictions[exponent] = model.predict(inputs[predict_start:eval_end])
        training_points = model.training_points_
    return predictions, training_points


def fit_weighted_tree(features, y, capacity, params):
    return LightGBMFleetModel(params, capacity_kw=capacity).fit(features, y).booster_


def fit_tree(context, power, train, left, right, capacity, params, *, allow_nan=False):
    model = LightGBMFleetModel(params, capacity_kw=capacity)
    model.fit(context[:len(train)][train], power[:len(train)][train])
    inputs = context[left:right]
    usable = feature_rows(inputs, allow_nan=allow_nan)
    forecast = np.full(right - left, np.nan)
    forecast[usable] = model.predict(inputs[usable])
    return forecast


def score(grid, weather, split, *, fit_stop=None):
    if fit_stop is None:
        fit_stop = split
    if not 0 < fit_stop <= split:
        raise ValueError("Training must end at or before validation")
    target = np.arange(POWER_LAG, len(grid))
    speed, direction = weather[target // STEPS_PER_HOUR, :2].T
    phase = 2 * np.pi * (target % STEPS_PER_DAY) / STEPS_PER_DAY
    angle = np.deg2rad(direction)
    history, actual = grid[target - POWER_LAG], grid[target]
    control = np.column_stack((history, np.sin(phase), np.cos(phase)))
    features = np.column_stack((control, speed, speed**2, speed*np.sin(angle), speed*np.cos(angle)))
    eligible = np.isfinite(actual) & np.isfinite(history)
    paired = eligible & np.isfinite(features).all(axis=1)
    train = paired & (target < fit_stop)
    validation = paired & (target >= split)
    if not train.any() or not validation.any():
        raise ValueError("No paired training or validation points")

    scoreable_input = (target >= split) & np.isfinite(features).all(axis=1)
    result = {}
    predictions = {}
    for name, inputs in (("history", control), ("history_forecast", features)):
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(inputs[train], actual[train])
        prediction = np.full(len(grid) - split, np.nan)
        prediction[target[scoreable_input] - split] = model.predict(inputs[scoreable_input])
        predictions[name] = prediction
        result[name] = basic_metrics(actual[validation], prediction[target[validation] - split])
    metrics = dict(train_points=int(train.sum()), validation_points=int(validation.sum()),
                   validation_power_pairs=int((eligible & (target >= split)).sum()), models=result)
    return metrics, predictions


def fit_turbine(power, weather, cutoff, left, curve_settings, physics_settings, tree_settings, *, score_training=False):
    inputs = curve_inputs(power, weather)
    train = feature_rows(inputs[:cutoff]) & np.isfinite(power[:cutoff])
    scale = float(np.max(power[:cutoff][train], initial=0))
    if scale <= 0:
        raise ValueError("Each turbine needs positive power in its training data")
    weighted_curve = np.full(len(power) - left, np.nan)
    lightgbm = np.full_like(weighted_curve, np.nan)
    if feature_rows(inputs[left:]).any():
        weighted, _ = fit_curves(inputs, power, cutoff, left, len(power), [2], curve_settings,
                                 include_training=score_training)
        weighted_curve = weighted[2][left:] if score_training else weighted[2]
        predict_start = 0 if score_training else left
        training_power = power[:cutoff]
        capacity = float(training_power[np.isfinite(training_power)].max())
        tree = fit_tree(inputs, power, train, predict_start, len(power), capacity, tree_settings)
        lightgbm = tree[left-predict_start:]
        if not np.array_equal(np.isfinite(lightgbm), np.isfinite(weighted_curve)):
            raise ValueError("LightGBM and the weighted curve must predict the same targets")
    elif score_training:
        raise ValueError("No usable forecast inputs to evaluate the fitted weighted curve")
    training_inputs, training_actual = inputs[:cutoff][train], power[:cutoff][train]
    physical = PhysicsCurveModel(physics_settings).fit(training_inputs, training_actual)
    curve = physical.predict(inputs[left:])
    fit = {
        "training_points": int(train.sum()), "training_max_kw": scale,
        **physical.parameters(),
    }
    if score_training:
        fit["training_errors_kw"] = {
            "weighted_curve": basic_metrics(power[:cutoff][train], weighted[2][:cutoff][train]),
            "physics_curve": basic_metrics(training_actual, physical.predict(training_inputs)),
            "lightgbm": basic_metrics(power[:cutoff][train], tree[:cutoff][train]),
        }
    return {"weighted_curve": weighted_curve, "physics_curve": curve, "lightgbm": lightgbm}, fit

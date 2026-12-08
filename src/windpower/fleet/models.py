"""Fleet model interfaces and the registered D+1 estimators."""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

import numpy as np
from lightgbm import LGBMRegressor, early_stopping
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from windpower.data.scada_grid import STEP, STEPS_PER_DAY
from windpower.evaluation.guangxi import CAPACITY_FLOOR_FRACTION
from windpower.evaluation.scada_scores import basic_metrics
from windpower.fleet.evaluation import score_fleet_policy_proxy
from windpower.fleet.features import POWER_LAG, STEPS_PER_HOUR, curve_inputs, feature_rows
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


def inverse_denominator_weights(reference: np.ndarray, capacity_kw: float, exponent: float = 2) -> np.ndarray:
    """Use mean-one weights based on the Guangxi denominator and training capacity."""
    denominator = np.maximum(reference / capacity_kw, CAPACITY_FLOOR_FRACTION)
    weights = denominator ** (-exponent)
    return weights / weights.mean()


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

    def fit(self, features: np.ndarray, power: np.ndarray, *, policy_reference=None) -> WeightedCurveModel:
        """Fit on finite rows; an optional policy reference supplies weights."""
        reference = power if policy_reference is None else policy_reference
        train = feature_rows(features) & np.isfinite(power) & np.isfinite(reference)
        if not train.any():
            raise ValueError("No usable training rows or forecast inputs")
        capacity = np.max(reference[np.isfinite(reference)])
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
    """Denominator-weighted LightGBM with native missing feature handling."""

    def __init__(
        self, settings: dict, *, capacity_kw: float, prediction_threads: int = 1,
        early_stopping_rounds: int | None = None, prediction_bounds=None,
    ):
        super().__init__(prediction_bounds=prediction_bounds)
        self.settings = settings
        self.capacity_kw = capacity_kw
        self.prediction_threads = prediction_threads
        self.early_stopping_rounds = early_stopping_rounds

    def fit(
        self, features: np.ndarray, power: np.ndarray, *,
        validation: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> LightGBMFleetModel:
        """Use a caller-supplied later inner fold when early stopping is enabled."""
        options = {}
        if self.early_stopping_rounds is not None:
            if self.early_stopping_rounds <= 0 or validation is None:
                raise ValueError("Early stopping needs positive rounds and an inner validation fold")
            validation_x, validation_y = validation
            options = {
                "eval_set": [(validation_x, validation_y)],
                "eval_sample_weight": [inverse_denominator_weights(validation_y, self.capacity_kw)],
                "callbacks": [early_stopping(self.early_stopping_rounds, verbose=False)],
            }
        model = LGBMRegressor(**self.settings)
        model.fit(features, power, sample_weight=inverse_denominator_weights(power, self.capacity_kw), **options)
        self.booster_ = model.booster_
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self._postprocess(self.booster_.predict(features, num_threads=self.prediction_threads))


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

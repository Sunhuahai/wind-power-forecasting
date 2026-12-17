"""Forecast-only weather regime features for the medium-term LightGBM branch."""
from __future__ import annotations

import numpy as np

from windpower.fleet.data import GFS_WIND_VARIABLES

WEATHER_REGIME_CLUSTERS = 3
WEATHER_REGIME_SEED = 20261203
WEATHER_REGIME_SOFTMAX_SCALE = 2.0
WEATHER_REGIME_FEATURE_NAMES = (
    "regime_ifs_speed",
    "regime_ifs_u",
    "regime_ifs_v",
    "regime_ifs_spread",
    "regime_ifs_spatial_gradient",
    "regime_gfs_ifs_speed_diff",
)


def daily_regime_descriptors(ifs_weather: np.ndarray, gfs_weather: np.ndarray,
                             gfs_variables: tuple[str, ...] | list[str]) -> np.ndarray:
    """Build six daily issued-forecast descriptors on each target day's 24 hours.

    ``ifs_weather`` is the aligned 36-hour daily context whose first twelve
    channels are the six IFS ENS point statistics followed by six 3x3 spatial
    features.  ``gfs_weather`` is the aligned daily GFS lead forecast.  No SCADA
    observations or labels are accepted by this function.
    """
    if ifs_weather.ndim != 3 or ifs_weather.shape[1] != 36 or ifs_weather.shape[2] < 12:
        raise ValueError("Weather regime descriptors require issued IFS context with 3x3 spatial channels")
    days = len(ifs_weather)
    target = ifs_weather[:, 6:30]
    with np.errstate(invalid="ignore"):
        speed = np.nanmean(target[:, :, 2], axis=1)
        u = np.nanmean(target[:, :, 0], axis=1)
        v = np.nanmean(target[:, :, 1], axis=1)
        spread = np.nanmean(target[:, :, 3], axis=1)
        gradient = np.sqrt(target[:, :, 6] ** 2 + target[:, :, 7] ** 2
                           + target[:, :, 8] ** 2 + target[:, :, 9] ** 2)
        gradient = np.nanmean(gradient, axis=1)
    if gfs_weather.ndim != 2 or len(gfs_weather) != days * 24:
        raise ValueError("Weather regime descriptors require daily GFS weather aligned to the IFS context")
    speed_name = GFS_WIND_VARIABLES[0]
    if speed_name not in gfs_variables:
        raise ValueError("Weather regime descriptors require the issued GFS wind speed variable")
    speed_column = list(gfs_variables).index(speed_name)
    gfs_speed = np.nanmean(gfs_weather.reshape(days, 24, len(gfs_variables))[:, :, speed_column], axis=1)
    return np.column_stack((speed, u, v, spread, gradient, speed - gfs_speed)).astype(float)


def _standardizer(train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(train, axis=0)
        scale = np.nanstd(train, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
    return mean, scale


def _normalize(descriptors: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    normalized = (descriptors - mean) / scale
    return np.where(np.isfinite(normalized), normalized, 0.0)


def fit_regime_clusters(descriptors: np.ndarray, training_mask: np.ndarray, *,
                        clusters: int = WEATHER_REGIME_CLUSTERS,
                        seed: int = WEATHER_REGIME_SEED) -> dict:
    """Fit standardization and K-Means centers using forecast descriptors on training days only."""
    from sklearn.cluster import KMeans

    if descriptors.ndim != 2 or descriptors.shape[1] != len(WEATHER_REGIME_FEATURE_NAMES):
        raise ValueError("Weather regime descriptors must be daily with six forecast features")
    mask = np.asarray(training_mask, dtype=bool)
    if mask.shape != (len(descriptors),):
        raise ValueError("Weather regime training mask must align with the registered days")
    if int(mask.sum()) < clusters:
        raise ValueError("Weather regime K-Means needs at least as many training days as clusters")
    train = descriptors[mask]
    mean, scale = _standardizer(train)
    normalized = _normalize(train, mean, scale)
    model = KMeans(n_clusters=clusters, random_state=seed, n_init=10)
    model.fit(normalized)
    centers = np.asarray(model.cluster_centers_, dtype=float)
    return {
        "clusters": int(clusters), "seed": int(seed),
        "softmax_scale": WEATHER_REGIME_SOFTMAX_SCALE,
        "training_days": int(mask.sum()),
        "feature_names": list(WEATHER_REGIME_FEATURE_NAMES),
        "feature_mean": mean.tolist(), "feature_std": scale.tolist(),
        "centers": centers.tolist(),
        "cluster_counts": np.bincount(model.labels_, minlength=clusters).astype(int).tolist(),
        "_mean": mean, "_scale": scale, "_centers": centers,
    }


def regime_probabilities(descriptors: np.ndarray, state: dict, *,
                         softmax_scale: float = WEATHER_REGIME_SOFTMAX_SCALE) -> np.ndarray:
    """Map daily descriptors to frozen-center soft regime probabilities."""
    mean = state.get("_mean", np.asarray(state["feature_mean"], dtype=float))
    scale = state.get("_scale", np.asarray(state["feature_std"], dtype=float))
    centers = state.get("_centers", np.asarray(state["centers"], dtype=float))
    normalized = _normalize(np.asarray(descriptors, dtype=float), mean, scale)
    distance = np.sum((normalized[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
    logits = -distance / float(softmax_scale)
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(axis=1, keepdims=True)


def weather_regime_probabilities(ifs_weather: np.ndarray, gfs_weather: np.ndarray,
                                 gfs_variables: tuple[str, ...] | list[str],
                                 training_mask: np.ndarray, *,
                                 clusters: int = WEATHER_REGIME_CLUSTERS,
                                 seed: int = WEATHER_REGIME_SEED) -> tuple[np.ndarray, dict]:
    """Fit frozen training-window clusters and return per-target-day regime probabilities."""
    descriptors = daily_regime_descriptors(ifs_weather, gfs_weather, gfs_variables)
    state = fit_regime_clusters(descriptors, training_mask, clusters=clusters, seed=seed)
    probabilities = regime_probabilities(descriptors, state)
    record = {key: value for key, value in state.items() if not key.startswith("_")}
    return probabilities, record

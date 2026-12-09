"""Training-only power-curve residual weights for the registered ten machines."""
from __future__ import annotations

import numpy as np


# Nominal kW from the turbine model designations in the training SCADA delivery.
# These values are used only for the gating curve, not for the model or scoring capacity.
TURBINE_NOMINAL_KW = {
    "F01": 5270, "F02": 5270, "F05": 5270, "F06": 5270, "F08": 5000,
    "F11": 5270, "F12": 5000, "F13": 5270, "F14": 5270, "F15": 5270,
}
WIND_EDGES = np.arange(0., 25.5, .5)
WIND_CENTERS = WIND_EDGES[:-1] + .25


def fit_healthy_power_curve(wind, power, capacity, *, quantile=.85):
    """Fit a monotone envelope from populated bins of one turbine's training slice."""
    valid = np.isfinite(power) & (wind >= WIND_EDGES[0]) & (wind <= WIND_EDGES[-1])
    bins = np.minimum(np.searchsorted(WIND_EDGES, wind[valid], side="right") - 1, len(WIND_CENTERS) - 1)
    order = np.argsort(bins, kind="stable")
    values = power[valid][order]
    cuts = np.r_[0, np.cumsum(np.bincount(bins, minlength=len(WIND_CENTERS)))]
    dense = np.flatnonzero(np.diff(cuts) >= 30)
    if not len(dense):
        return np.empty(0)
    envelope = np.array([np.quantile(values[cuts[k]:cuts[k + 1]], quantile) for k in dense])
    envelope = np.clip(np.maximum.accumulate(envelope), 0., capacity)
    return np.interp(WIND_CENTERS, WIND_CENTERS[dense], envelope)


def curtailment_weights(wind, power, capacity, curve, *, threshold=.20, alpha=6., minimum=.20):
    """Use neutral weights wherever a reliable comparison cannot be made."""
    weights = np.ones(power.shape, dtype=np.float32)
    if len(curve):
        valid = np.isfinite(power) & (wind >= WIND_EDGES[0]) & (wind <= WIND_EDGES[-1])
        healthy = np.interp(wind[valid], WIND_CENTERS, curve)
        excess = np.maximum(0., healthy - power[valid]) / capacity - threshold
        gated = np.maximum(minimum, np.exp(-alpha * np.maximum(0., excess)))
        weights[valid] = np.where(healthy >= .15 * capacity, gated, 1.)
    return weights

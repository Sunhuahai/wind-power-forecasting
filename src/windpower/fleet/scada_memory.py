"""Hourly power, operating state and causal GFS residual memory."""
from __future__ import annotations

import numpy as np

from windpower.data.scada_grid import STEP_MINUTES, STEPS_PER_DAY
from windpower.fleet.features import STEPS_PER_HOUR

SCADA_MEMORY_CUTOFF_MINUTES = 8 * 60 + 30


def scada_memory(power, online, hourly_wind, *, hours, issue_days_before=1):
    """End each 72h memory on the issue day's 08:30 observed sample.

    Compute the expected power at the issued GFS speed from the preceding
    28 days of paired historical observations, before the memory begins.
    """
    days = len(power) // STEPS_PER_DAY
    stop = ((np.arange(days) - issue_days_before) * STEPS_PER_DAY
            + SCADA_MEMORY_CUTOFF_MINUTES // STEP_MINUTES + 1)
    width = hours * STEPS_PER_HOUR
    positions = stop[:, None] - width + np.arange(width)
    on_grid = positions >= 0
    indices = np.maximum(positions, 0)
    states = [np.where(on_grid[..., None], source[indices], np.nan) for source in (power, online)]
    wind = np.repeat(hourly_wind, STEPS_PER_HOUR)
    bins = np.where(np.isfinite(wind), np.clip(np.nan_to_num(wind) // 2, 0, 12), 13).astype(int)
    residuals = np.full_like(states[0], np.nan)
    for day, left in enumerate(positions[:, 0]):
        if left <= 0:
            continue
        ref = slice(max(0, left - 28 * STEPS_PER_DAY), left)
        recent = bins[indices[day]]
        for turbine, measured in enumerate(power[ref].T):
            known = np.isfinite(measured) & (bins[ref] != 13)
            labels = bins[ref][known]
            count = np.bincount(labels, minlength=14)
            totals = np.bincount(labels, measured[known], minlength=14)
            mean = np.divide(totals, count, out=np.full(14, np.nan), where=count >= STEPS_PER_HOUR)
            residuals[day, :, turbine] = states[0][day, :, turbine] - mean[recent]

    def hourly(values):
        chunks = values.reshape(days, hours, STEPS_PER_HOUR, power.shape[1])
        present = np.isfinite(chunks)
        count = present.sum(axis=2)
        return np.divide(np.where(present, chunks, 0.).sum(axis=2), count, out=np.full(count.shape, np.nan),
                         where=count >= STEPS_PER_HOUR // 2)

    return np.concatenate([hourly(values) for values in (*states, residuals)], axis=-1)

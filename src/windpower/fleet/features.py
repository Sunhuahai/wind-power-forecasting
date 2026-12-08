"""Construct fleet features while keeping row eligibility separate."""
from __future__ import annotations

from datetime import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from windpower.data.scada_grid import STEP_MINUTES, STEPS_PER_DAY
from windpower.fleet.data import D1_CUTOFF

STEPS_PER_HOUR = 60 // STEP_MINUTES
POWER_LAG = 2 * STEPS_PER_DAY
D1_CURVE_GROUPS = ("wind_speed", "wind_direction_components", "power_lag_48h", "time_of_day")


def feature_rows(features: np.ndarray, *, allow_nan: bool = False) -> np.ndarray:
    """Return a row mask without filling or dropping any feature values."""
    return (~np.isinf(features) if allow_nan else np.isfinite(features)).all(axis=1)


def _paired_windows(grid, start_index, end_index, lags, horizon):
    issue = np.arange(max(start_index, STEPS_PER_DAY), end_index - horizon)
    known = np.isfinite(grid)
    missing_prefix = np.concatenate(([0], np.cumsum(~known)))
    complete_history = missing_prefix[issue] == missing_prefix[issue - STEPS_PER_DAY]
    targets = issue[:, None] + np.arange(1, horizon + 1)
    valid = complete_history & known[targets].all(axis=1)
    features = grid[issue[valid, None] - np.asarray(lags)]
    return features, grid[targets[valid]], int(issue.size)


def curve_inputs(
    power: np.ndarray, weather: np.ndarray, *, wind_columns: tuple[int, int] = (0, 1),
    groups: tuple[str, ...] = D1_CURVE_GROUPS,
) -> np.ndarray:
    """Build the selected groups in the registered feature order, retaining NaNs."""
    targets = np.arange(len(power))
    hourly_targets = targets // STEPS_PER_HOUR
    columns = []
    if "wind_speed" in groups or "wind_direction_components" in groups:
        speed = weather[hourly_targets, wind_columns[0]]
        if "wind_speed" in groups:
            columns.append(speed)
        if "wind_direction_components" in groups:
            angle = np.deg2rad(weather[hourly_targets, wind_columns[1]])
            columns.extend((speed * np.sin(angle), speed * np.cos(angle)))
    if "power_lag_48h" in groups:
        history = np.full(len(power), np.nan)
        history[POWER_LAG:] = power[:-POWER_LAG]
        columns.append(history)
    if "time_of_day" in groups:
        phase = 2 * np.pi * (targets % STEPS_PER_DAY) / STEPS_PER_DAY
        columns.extend((np.sin(phase), np.cos(phase)))
    return np.column_stack(columns) if columns else np.empty((len(power), 0))


def daily_power_history(
    power: np.ndarray, days: int, last_at: time, *, scada_cutoff: time = D1_CUTOFF,
) -> tuple[np.ndarray, np.ndarray]:
    """One history row per target day, ending at the previous day's SCADA cutoff."""
    minute = last_at.hour * 60 + last_at.minute
    if minute % STEP_MINUTES or last_at.second or last_at.microsecond or last_at.tzinfo is not None:
        raise ValueError("Last SCADA time must be a local ten-minute timestamp")
    if scada_cutoff.tzinfo is not None or last_at > scada_cutoff:
        raise ValueError("Last SCADA observation cannot be after the local cutoff")
    if days < 0:
        raise ValueError("History days must be nonnegative")
    n_days = len(power) // STEPS_PER_DAY
    if days == 0:
        return np.empty((n_days, 0), dtype=power.dtype), np.ones(n_days, dtype=bool)
    width = days * STEPS_PER_DAY
    first = (np.arange(n_days) - 1) * STEPS_PER_DAY + minute // STEP_MINUTES - width + 1
    covered = first >= 0
    history = np.full((len(first), width), np.nan, dtype=power.dtype)
    if covered.any():
        history[covered] = sliding_window_view(power, width)[first[covered]]
    return history, covered


def daily_weather_context(speed, direction, u80, v80, gust) -> np.ndarray:
    """Derive hourly weather context using only the target day's issued run."""
    days = speed.reshape(-1, 24)
    angles = direction.reshape(-1, 24)
    columns = [u80, v80, gust, speed - np.hypot(u80, v80), gust - speed]
    hours = np.arange(24)
    for lag in (1, 3, 6):
        left = np.maximum(hours - lag, 0)
        right = np.minimum(hours + lag, 23)
        past = (days - days[:, left]) / np.maximum(hours - left, 1)
        future = (days[:, right] - days) / np.maximum(right - hours, 1)
        turn = (angles[:, right] - angles[:, left] + 180) % 360 - 180
        columns.extend((past.ravel(), future.ravel(), turn.ravel()))
    stats = (days.mean(axis=1), days.max(axis=1), days.std(axis=1), *np.quantile(days, [.25, .5, .75], axis=1))
    columns.extend(np.repeat(value, 24) for value in stats)
    return np.repeat(np.column_stack(columns), STEPS_PER_HOUR, axis=0)


def design(base: np.ndarray, history: np.ndarray, positions: np.ndarray, days: int) -> np.ndarray:
    """Append the selected history window to caller-selected rows, including NaNs."""
    width = days * STEPS_PER_DAY
    matrix = np.empty((len(positions), base.shape[1] + width), dtype=base.dtype)
    matrix[:, :base.shape[1]] = base[positions]
    if width:
        matrix[:, base.shape[1]:] = history[positions // STEPS_PER_DAY, -width:]
    return matrix


def make_inputs(power, weather, extra_weather, cfg):
    base = curve_inputs(power, weather)
    speed = weather[:, 0]
    near_surface, gust = extra_weather.T
    hourly_day = speed.reshape(-1, 24)
    earlier = np.column_stack((hourly_day[:, :1], hourly_day[:, :-1]))
    later = np.column_stack((hourly_day[:, 1:], hourly_day[:, -1:]))
    tendency = later - earlier
    contrasts = np.column_stack((speed - near_surface, gust - speed, tendency.ravel()))
    contrasts[~np.isfinite(contrasts)] = 0

    clock = cfg["recent_power"]
    last = (clock["hour"] * 60 + clock["last_source_minute"]) // STEP_MINUTES
    windows = power.reshape(-1, STEPS_PER_DAY)[:-1, last - clock["lookback_steps"] + 1:last + 1]
    recent = np.full(len(hourly_day), np.nan)
    for day, window in enumerate(windows, start=1):
        available = window[np.isfinite(window)]
        if len(available) >= clock["minimum_observations"]:
            recent[day] = np.median(available)
    context = np.column_stack((
        base, np.repeat(contrasts, STEPS_PER_HOUR, axis=0), np.repeat(recent, STEPS_PER_DAY),
    ))
    return base, context


def prior_state(power, observed, windows):
    source = np.column_stack((power, observed))
    daily = np.full((len(power) // STEPS_PER_DAY, len(windows) * (source.shape[1] + 2)), np.nan)
    for day in range(1, len(daily)):
        stop = (day - 1) * STEPS_PER_DAY + 52  # Include source 08:30, leave 15 min to issue.
        next_column = 0
        for width in windows:
            recent = source[max(0, stop - width):stop]
            for column, series in enumerate(recent.T):
                measured = series[np.isfinite(series)]
                if len(measured) >= width // 3:
                    daily[day, next_column + column] = measured.mean()
                    if column < 2:
                        daily[day, next_column + source.shape[1] + column] = measured.std()
            next_column += source.shape[1] + 2
    return np.repeat(daily, STEPS_PER_DAY, axis=0)


def model_inputs(context, extra, gfs, power, state, cfg):
    daily_gfs = gfs[:, 0].reshape(-1, 24)
    gfs_angle = np.deg2rad(gfs[:, 1])
    gfs_features = np.column_stack((
        gfs[:, 0], gfs[:, 0] * np.sin(gfs_angle), gfs[:, 0] * np.cos(gfs_angle),
        np.repeat(daily_gfs.mean(axis=1), 24), np.repeat(daily_gfs.std(axis=1), 24),
    ))
    with_state = np.column_stack((
        context, np.repeat(extra[:, 2:], STEPS_PER_HOUR, axis=0),
        prior_state(power, state, cfg["state_windows"]),
    ))
    dual_weather = np.column_stack((with_state, np.repeat(gfs_features, STEPS_PER_HOUR, axis=0)))
    return with_state, dual_weather


def fill_context(inputs, base, train, cutoff):
    filled = inputs.copy()
    for column in filled[:, base.shape[1]:].T:
        train_values = column[:cutoff][train]
        train_values = train_values[np.isfinite(train_values)]
        column[~np.isfinite(column)] = np.median(train_values) if len(train_values) else 0.0
    return filled


def wind_features(hourly):
    """Use each height's speed and its two direction components."""
    components = []
    for speed, direction in zip(hourly[:, ::2].T, hourly[:, 1::2].T, strict=True):
        angle = np.deg2rad(direction)
        components.extend((speed, speed*np.sin(angle), speed*np.cos(angle)))
    return np.repeat(np.column_stack(components), STEPS_PER_HOUR, axis=0)

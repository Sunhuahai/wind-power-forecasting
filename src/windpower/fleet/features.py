"""Construct fleet features while keeping row eligibility separate."""
from __future__ import annotations

from datetime import time

import numpy as np

from windpower.data.quality_scada import RULES
from numpy.lib.stride_tricks import sliding_window_view

from windpower.data.scada_grid import STEP_MINUTES, STEPS_PER_DAY
from windpower.fleet.data import D1_CUTOFF, GFS_CONTEXT_HOURS


def physical_interval(values, bounds):
    lo, hi = bounds
    return np.where(np.isfinite(values) & (values >= lo) & (values <= hi), values, np.nan)


def rolling_scada_physics(nacelle=None, mechanics=None):
    features = {}
    if nacelle is not None:
        features["nacelle"] = physical_interval(nacelle, RULES["wind_speed_physical_ms"])
    if mechanics is not None:
        pitch = physical_interval(mechanics[..., :3], RULES["pitch_canonical_deg"])
        count = np.isfinite(pitch).sum(axis=-1)
        features["pitch_mean"] = np.divide(np.nansum(pitch, axis=-1), count,
                                           out=np.full(count.shape, np.nan), where=count > 0)
        features["rotor_rpm"] = physical_interval(mechanics[..., 3], (0., np.inf))
    if any(not np.isfinite(values).any(axis=0).all() for values in features.values()):
        raise ValueError("Each registered turbine must have valid rolling SCADA for every requested channel")
    return features

STEPS_PER_HOUR = 60 // STEP_MINUTES
POWER_LAG = 2 * STEPS_PER_DAY
D1_CURVE_GROUPS = ("wind_speed", "wind_direction_components", "power_lag_48h", "time_of_day")


def _wind_channels(raw):
    u100, v100, u80, v80, gust = raw.transpose(2, 0, 1)
    speed100, speed80 = np.hypot(u100, v100), np.hypot(u80, v80)
    return np.stack((u100, v100, speed100, u80, v80, speed80, gust, speed100 - speed80), axis=-1)


def boundary_layer_shear_gust(speed100, u100, v100, u80, v80, gust):
    """Return 80 m speed, speed shear, veer cosine, gust, and gust excess."""
    speed80 = np.hypot(u80, v80)
    denominator = speed100 * speed80
    veer = np.divide(u100 * u80 + v100 * v80, denominator,
                     out=np.full(speed80.shape, np.nan), where=denominator > 0.)
    return np.stack((speed80, speed100 - speed80, veer, gust, gust - speed100), axis=-1)


def day_context_padding(raw: np.ndarray) -> np.ndarray:
    """Core-hour availability follows 18Z, with a causal older run usable for the prefix."""
    missing = ~np.isfinite(raw[..., :2]).all(axis=-1)
    if raw.shape[-1] == 10:
        missing[:, :6] &= ~np.isfinite(raw[:, :6, 5:7]).all(axis=-1)
    return missing


def fleet_hourly_wind(nacelle):
    """Keep a fleet hour only when every turbine has all six physical observations."""
    if nacelle.ndim != 2 or len(nacelle) % STEPS_PER_DAY or not nacelle.shape[1]:
        raise ValueError("Expected complete daily grids of ten-minute turbine observations")
    observed = physical_interval(nacelle, RULES["wind_speed_physical_ms"])
    return observed.reshape(-1, 24, STEPS_PER_HOUR, nacelle.shape[1]).mean(axis=(2, 3))


DIURNAL_KERNEL_WINDOW_DAYS = 28
DIURNAL_KERNEL_BANDWIDTH_MS = 2.0
DIURNAL_KERNEL_PHASE_STRENGTH = 2.0


def local_ifs_wind(ifs, nacelle, *, issue_days_before=1, kernel="hard"):
    """Adjust ENS speed with prior fleet wind errors under similar forecast vectors.

    Use only the 24 target hours of each historical forecast, never its
    overlapping context. Each local day gets one fixed history at issue time:
    D-1 08:45 for day-ahead and D-L 08:45 for medium lead day L.
    """
    days = len(ifs)
    if (ifs.shape != (days, len(GFS_CONTEXT_HOURS), 6)
            or len(nacelle) != days * STEPS_PER_DAY or type(issue_days_before) is not int
            or issue_days_before < 1):
        raise ValueError("Expected aligned daily IFS contexts, 10-minute nacelle winds and issue lead")
    if kernel not in ("hard", "diurnal_gaussian"):
        raise ValueError("Expected local wind kernel 'hard' or 'diurnal_gaussian'")
    hourly = fleet_hourly_wind(nacelle).ravel()
    history = ifs[:, 6:30, :3].reshape(-1, 3)
    residual = hourly - history[:, 2]
    corrected = np.full((*ifs.shape[:2], 1), np.nan)
    if kernel == "diurnal_gaussian":
        query_hours = np.asarray(GFS_CONTEXT_HOURS) % 24
        bandwidth = DIURNAL_KERNEL_BANDWIDTH_MS
        strength = DIURNAL_KERNEL_PHASE_STRENGTH
    for day in range(issue_days_before, days):
        # [07:00, 08:00) is the last full hour before the 08:45 local issue cutoff.
        end = (day - issue_days_before) * 24 + D1_CUTOFF.hour
        past = slice(max(0, end - 28 * 24), end)
        if kernel == "hard":
            delta = ifs[day, :, None, :2] - history[None, past, :2]
            similar = (np.square(delta).sum(axis=-1) <= 2.0 ** 2) & np.isfinite(residual[past])
            count = similar.sum(axis=1)
            total = np.where(similar, residual[past], 0.).sum(axis=1)
            bias = np.divide(total, count, out=np.full(total.shape, np.nan), where=count >= 6)
        else:
            past_residual = residual[past]
            valid = np.isfinite(past_residual)
            bias = np.zeros(len(query_hours))
            if valid.any():
                delta = ifs[day, :, None, :2] - history[None, past, :2]
                squared = np.square(delta).sum(axis=-1)
                past_hours = np.arange(past.start, past.stop) % 24
                log_w = (-squared / (2.0 * bandwidth ** 2)
                         + strength * (np.cos(2.0 * np.pi * (query_hours[:, None] - past_hours[None, :]) / 24.0) - 1.0))
                usable = valid[None, :] & np.isfinite(log_w)
                log_ok = np.where(usable, log_w, -np.inf)
                maximum = log_ok.max(axis=1)
                rows = np.isfinite(maximum)
                safe_maximum = np.where(rows, maximum, 0.0)
                with np.errstate(under="ignore"):
                    weights = np.where(usable, np.exp(np.where(usable, log_w, 0.0) - safe_maximum[:, None]), 0.0)
                values = np.where(valid, past_residual, 0.0)
                total = weights.sum(axis=1)
                np.divide((weights * values[None, :]).sum(axis=1), total, out=bias,
                          where=rows & (total > 0.0))
        corrected[day, :, 0] = np.maximum(0., ifs[day, :, 2] + bias)
    return corrected


def cross_source_wind(gfs, ifs, gefs=None):
    """Physical interactions of aligned 100 m winds on the same target hours."""
    def direction(u, v):
        uv = np.stack((u, v), axis=-1)
        speed = np.hypot(u, v)[..., None]
        return np.divide(uv, speed, out=np.full_like(uv, np.nan), where=speed > 0.)

    def cubic_mean(speed, spread):
        return speed**3 + 3. * speed * spread**2

    gfs_speed = np.hypot(gfs[..., 0], gfs[..., 1])
    iu, iv, ispeed, ispread = np.moveaxis(ifs[..., :4], -1, 0)
    ifs_direction = direction(iu, iv)
    ifs_cubic = cubic_mean(ispeed, ispread)
    if gefs is None:
        delta = ispeed - gfs_speed
        agreement = (direction(gfs[..., 0], gfs[..., 1]) * ifs_direction).sum(axis=-1)
        return np.stack(((gfs_speed + ispeed) / 2., delta, np.abs(delta), agreement, ifs_cubic), axis=-1)
    gu, gv, gspeed, gspread = np.moveaxis(gefs[..., :4], -1, 0)
    speeds = np.stack((gfs_speed, ispeed, gspeed), axis=-1)
    agreement = (ifs_direction * direction(gu, gv)).sum(axis=-1)
    return np.stack((speeds.mean(axis=-1), speeds.std(axis=-1), agreement, ifs_cubic,
                     cubic_mean(gspeed, gspread)), axis=-1)


def cycle_evolution(raw: np.ndarray) -> np.ndarray:
    """Aligned 12Z weather and true 18Z minus 12Z evolution; absent pairs stay missing."""
    if raw.shape[-1] != 10:
        raise ValueError("Cycle evolution requires aligned 18Z and 12Z context")
    older = _wind_channels(raw[..., 5:])
    newer = _wind_channels(raw[..., :5])
    return np.concatenate((older, newer - older), axis=-1)


def day_transformer_weather(raw: np.ndarray, first, *, pbl=False) -> np.ndarray:
    """Build issued weather channels and local-clock features on the context grid."""
    primary = _wind_channels(raw[..., :5])
    evolution = None
    if raw.shape[-1] == 10:
        evolution = cycle_evolution(raw)
        older_prefix = evolution[:, :6, :primary.shape[-1]]
        primary[:, :6] = np.where(np.isfinite(primary[:, :6]), primary[:, :6], older_prefix)
    if pbl:
        u100, v100, u80, v80, gust = raw[..., :5].transpose(2, 0, 1)
        shear_gust = boundary_layer_shear_gust(np.hypot(u100, v100), u100, v100, u80, v80, gust)
        primary = np.concatenate((primary, shear_gust[..., [4, 2]]), axis=-1)
    hours = np.arange(len(raw))[:, None] * 24 + np.asarray(GFS_CONTEXT_HOURS)
    dates = (np.datetime64(first, "h") + hours.astype("timedelta64[h]")).astype("datetime64[D]")
    year = dates.astype("datetime64[Y]")
    first_day = year.astype("datetime64[D]")
    next_year = (year + np.timedelta64(1, "Y")).astype("datetime64[D]")
    year_phase = 2 * np.pi * (dates - first_day) / (next_year - first_day)
    day_phase = 2 * np.pi * (hours % 24) / 24
    calendar = np.stack((np.sin(day_phase), np.cos(day_phase), np.sin(year_phase), np.cos(year_phase)), axis=-1)
    return (np.concatenate((primary, calendar), axis=-1) if evolution is None
            else np.concatenate((primary, calendar, evolution), axis=-1))


def day_transformer_history(power: np.ndarray, *, lag_steps: int = POWER_LAG, issue_days_before=1) -> np.ndarray:
    """Align prior SCADA to requested target slots while enforcing the product's issue cutoff."""
    targets = np.arange(len(power))
    observed = targets - lag_steps
    last_slot = (D1_CUTOFF.hour * 60 + D1_CUTOFF.minute) // STEP_MINUTES
    cutoff = (targets // STEPS_PER_DAY - issue_days_before) * STEPS_PER_DAY + last_slot
    visible = (observed >= 0) & (observed < len(power)) & (observed <= cutoff)
    history = np.full_like(power, np.nan, dtype=float)
    history[visible] = power[observed[visible]]
    return history.reshape(-1, 24, STEPS_PER_HOUR, power.shape[1]).transpose(0, 1, 3, 2)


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
    power_lag: int = POWER_LAG,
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
        history[power_lag:] = power[:-power_lag]
        columns.append(history)
    if "time_of_day" in groups:
        phase = 2 * np.pi * (targets % STEPS_PER_DAY) / STEPS_PER_DAY
        columns.extend((np.sin(phase), np.cos(phase)))
    return np.column_stack(columns) if columns else np.empty((len(power), 0))


def daily_power_history(
    power: np.ndarray, days: int, last_at: time, *, scada_cutoff: time = D1_CUTOFF,
    issue_days_before: int = 1,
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
    first = (np.arange(n_days) - issue_days_before) * STEPS_PER_DAY + minute // STEP_MINUTES - width + 1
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
    columns.extend(np.repeat(value, 24) for value in daily_wind_modes(speed).T)
    return np.repeat(np.column_stack(columns), STEPS_PER_HOUR, axis=0)


def daily_wind_modes(hourly_speed) -> np.ndarray:
    days = hourly_speed.reshape(-1, 24)
    return np.column_stack((days.mean(axis=1), days.max(axis=1), days.std(axis=1),
                            *np.quantile(days, [.25, .5, .75], axis=1)))


def scada_state_features(power, online, hourly_speed, *, issue_days_before=1) -> np.ndarray:
    """Use only observations through 08:30 on the corresponding issue day."""
    slots = np.arange(len(power))
    speed = np.repeat(hourly_speed, STEPS_PER_HOUR)
    speed_bin = np.full(len(power), -1, dtype=int)
    finite_wind = np.isfinite(speed)
    speed_bin[finite_wind] = np.clip((speed[finite_wind] // 2).astype(int), 0, 12)
    have_pair = finite_wind & np.isfinite(power)
    result = np.full((len(power), 7), np.nan)
    last_visible = (8 * 60 + 30) // STEP_MINUTES
    for day_start in range(issue_days_before * STEPS_PER_DAY, len(power), STEPS_PER_DAY):
        end = day_start - issue_days_before * STEPS_PER_DAY + last_visible + 1
        target = slice(day_start, day_start + STEPS_PER_DAY)
        for offset, width in enumerate((6 * STEPS_PER_HOUR, STEPS_PER_DAY)):
            history = slice(max(0, end - width), end)
            measured, flags = power[history], online[history]
            measured, flags = measured[np.isfinite(measured)], flags[np.isfinite(flags)]
            if len(measured) >= width // 3:
                result[target, offset * 3:offset * 3 + 2] = measured.mean(), np.median(measured)
            if len(flags) >= width // 3:
                result[target, offset * 3 + 2] = flags.mean()

        recent_start = max(0, end - 7 * STEPS_PER_DAY)
        reference = slice(max(0, recent_start - 28 * STEPS_PER_DAY), recent_start)
        known = have_pair[reference]
        bins = speed_bin[reference][known]
        counts = np.bincount(bins, minlength=13)
        means = np.divide(np.bincount(bins, power[reference][known], minlength=13), counts,
                          out=np.full(13, np.nan), where=counts >= STEPS_PER_HOUR)
        recent = slice(recent_start, end)
        visible = have_pair[recent]
        recent_bins = speed_bin[recent][visible]
        residual = power[recent][visible] - means[recent_bins]
        usable = np.isfinite(residual)
        decay = np.exp2((slots[recent][visible][usable] - end + 1) / (3 * STEPS_PER_DAY))
        labels = recent_bins[usable]
        total = np.bincount(labels, decay, minlength=13)
        weighted = np.bincount(labels, decay * residual[usable], minlength=13)
        ema = np.divide(weighted, total, out=np.full(13, np.nan), where=total > 0)
        result[target, -1] = np.r_[ema, np.nan][speed_bin[target]]
    return result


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

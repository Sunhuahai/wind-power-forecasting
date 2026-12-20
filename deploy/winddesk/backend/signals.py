"""Fourth edition inference rules. All time series end at the selected issue."""
from dataclasses import dataclass, field
from typing import Dict
import numpy as np
import pandas as pd
TURBINES: list[str] = ["F01", "F02", "F05", "F06", "F08",
                       "F11", "F12", "F13", "F14", "F15"]
RATED_KW: Dict[str, float] = {t: (5000.0 if t in ("F08", "F12") else 5270.0)
                              for t in TURBINES}
@dataclass
class CurtailParams:
    """限电候选识别参数（规则证据强度，非真实标签）。"""
    peer_p_min: float = 0.15          # 参与横向对比的最低出力比例
    peer_dev_ratio: float = 0.25      # 低于同型机组中位数的比例阈值
    farm_wide_frac: float = 0.60      # 全场同时偏离的最低机组占比
    curve_deficit_ratio: float = 0.25 # 相对经验功率曲线的缺失比例
    curve_ws_min: float = 4.0         # 曲线法最低风速
    plateau_win: int = 6              # 平台识别窗口（6×15min=1.5h）
    plateau_std_ratio: float = 0.02   # 平台功率波动上限（占额定）
    plateau_p_lo: float = 0.05
    plateau_p_hi: float = 0.85
    plateau_ws_range: float = 1.0     # 平台期间风速变化下限
    pitch_active_min: float = 4.0     # 主动变桨下限（度）
    pitch_feather: float = 75.0       # 顺桨判定（度）
    min_consecutive: int = 4          # 中置信度最短持续（4×15min=1h）
    weights: Dict[str, float] = field(default_factory=lambda: {
        "peer": 0.30, "curve": 0.30, "plateau": 0.20, "pitch": 0.10, "state": 0.10})
    high_score: float = 0.58
    medium_score: float = 0.35
    low_score: float = 0.18


P = CurtailParams()
def curve_values(curve: np.ndarray, ws: np.ndarray) -> np.ndarray:
    grid = np.arange(0, 25.01, 0.1)
    return np.interp(ws, grid, curve)


def detect(t: str, d: pd.DataFrame, curves: dict) -> pd.DataFrame:
    rated = RATED_KW[t]
    f50, f90 = curves[t]
    ws = d["ws"].to_numpy()
    p = d["p_real"].to_numpy()
    exp50 = curve_values(f50, ws)          # 期望出力（P50 曲线）
    exp90 = curve_values(f90, ws)
    pitch = d["pitch_mean"].to_numpy()
    ws_ok = ws >= P.curve_ws_min
    valid = (~d["is_gap"].to_numpy()) & ws_ok & np.isfinite(p)

    deficit = exp50 - p
    deficit_ratio = deficit / rated
    efficiency = np.where(exp50 > 0.05 * rated, p / np.maximum(exp50, 1.0), np.nan)

    # 方法 2：经验曲线偏离
    ev_curve = valid & (deficit_ratio > P.curve_deficit_ratio)

    # 方法 4：桨距角（主动变桨但出力低于额定区间，且非顺桨）
    ev_pitch = (valid & (pitch > P.pitch_active_min) & ~d["is_feathered"].to_numpy() &
                (p < 0.85 * rated) & (deficit_ratio > 0.15))

    # 方法 5：状态字段与实际出力矛盾（运行时长=0 却无故障/维护标记）
    ev_state = (valid & (~d["is_running"].to_numpy()) & (~d["is_fault"].to_numpy()) &
                (~d["is_maint"].to_numpy()) & (p < 0.10 * rated))

    # 方法 3：功率平台
    pnorm = pd.Series(p / rated, index=d.index)
    roll_std = pnorm.rolling(P.plateau_win, min_periods=P.plateau_win).std()
    roll_mean = pnorm.rolling(P.plateau_win, min_periods=P.plateau_win).mean()
    ws_roll = pd.Series(ws, index=d.index).rolling(
        P.plateau_win, min_periods=P.plateau_win)
    ws_range = ws_roll.max() - ws_roll.min()
    ev_plateau = (valid & (roll_std < P.plateau_std_ratio).fillna(False).to_numpy() &
                  roll_mean.between(P.plateau_p_lo, P.plateau_p_hi).fillna(False).to_numpy() &
                  (ws_range > P.plateau_ws_range).fillna(False).to_numpy())

    out = pd.DataFrame({
        "时间": d.index, "turbine": t, "ws": ws, "p_real": p,
        "p_expected": exp50, "p_expected_p90": exp90, "efficiency": efficiency,
        "deficit": deficit, "deficit_ratio": deficit_ratio,
        "pitch_mean": pitch, "is_feathered": d["is_feathered"].to_numpy(),
        "ev_curve": ev_curve, "ev_pitch": ev_pitch,
        "ev_state": ev_state, "ev_plateau": ev_plateau,
        "eligible": valid,
    }).set_index("时间")
    return out


def farm_wide(dev: pd.DataFrame, eligible: pd.DataFrame, thr: float = 0.6) -> pd.Series:
    """全场同时偏离比例：至少 60% 的可用机组同时低于各自经验曲线。"""
    frac = dev.where(eligible).sum(axis=1) / eligible.sum(axis=1).replace(0, np.nan)
    return (frac >= thr).fillna(False)


def mark(data, curves):
    per_unit = {t: detect(t, data[t], curves) for t in TURBINES}
    grid = per_unit[TURBINES[0]].index
    for t in TURBINES[1:]:
        grid = grid.intersection(per_unit[t].index)

    elig_all = pd.DataFrame({t: per_unit[t]["eligible"].reindex(grid) for t in TURBINES})
    eff = pd.DataFrame({t: per_unit[t]["efficiency"].reindex(grid) for t in TURBINES})
    elig = elig_all & (pd.DataFrame({t: per_unit[t]["p_real"].reindex(grid) for t in TURBINES})
                       > pd.Series({t: 0.15 * RATED_KW[t] for t in TURBINES}))
    med_eff = eff.where(elig).median(axis=1)
    peer_dev = eff.div(med_eff, axis=0) - 1.0
    peer_ev = (peer_dev < -P.peer_dev_ratio) & elig

    # 全场性判据看"各机是否同时低于自身经验曲线"，避免全场同步限电时
    # 用横向中位数做基准导致互相抵消、识别失效。
    curve_ev = pd.DataFrame({t: per_unit[t]["ev_curve"].reindex(grid) for t in TURBINES})
    farm_flag = farm_wide(curve_ev, elig_all)

    rows, segments = [], []
    for t in TURBINES:
        u = per_unit[t].reindex(grid).copy()
        u["ev_peer"] = peer_ev[t].to_numpy()
        u["peer_dev"] = peer_dev[t].to_numpy()
        u["farm_wide"] = farm_flag.to_numpy()

        score = (P.weights["peer"] * u["ev_peer"] +
                 P.weights["curve"] * u["ev_curve"] +
                 P.weights["plateau"] * u["ev_plateau"] +
                 P.weights["pitch"] * u["ev_pitch"] +
                 P.weights["state"] * u["ev_state"])
        u["curtail_score"] = score.astype(float)

        # 连续候选段
        cand_raw = (score >= P.low_score).fillna(False)
        run_id = (cand_raw != cand_raw.shift()).cumsum().where(cand_raw, -1)
        idx_ser = u.index.to_series()
        u["run_len"] = idx_ser.groupby(run_id).transform("size").where(cand_raw, 0).to_numpy()
        u["segment_id"] = run_id.to_numpy()

        conf = np.zeros(len(u), dtype=int)
        conf[cand_raw.to_numpy()] = 1
        med = (score >= P.medium_score) & cand_raw & ~u["farm_wide"] & \
              (u["run_len"] >= P.min_consecutive)
        conf[med.to_numpy()] = 2
        high = ((score >= P.high_score) & u["farm_wide"] & u["ev_plateau"] &
                ~u["is_feathered"] & (u["run_len"] >= P.min_consecutive))
        conf[high.to_numpy()] = 3
        u["curtail_confidence"] = conf
        u["curtail_candidate"] = conf > 0

        data[t]["curt_conf"]=conf
        data[t]["farm_wide"]=farm_flag
def to_15min(s: pd.Series) -> pd.Series:
    """10min -> 15min：线性插值到 5min 后按梯形权重 (1,2,2,1)/6 积分。

    得到的是 15min 时段的真实时间平均值，不受 10min 采样相位影响；
    连续缺失超过 10min 的区段不插补，保留 NaN 以便打缺口标记。
    """
    if s.notna().sum() < 2:
        return pd.Series(dtype=float)
    s = s.sort_index()
    fine = s.resample("5min").mean().interpolate(method="time", limit=2, limit_area="inside")
    arr = fine.to_numpy(dtype=float)
    n = len(arr) - 3
    if n <= 0:
        return pd.Series(dtype=float)
    win = np.lib.stride_tricks.sliding_window_view(arr, 4)[:n]
    w = np.array([1.0, 2.0, 2.0, 1.0]) / 6.0
    out = np.full(n, np.nan)
    ok = ~np.isnan(win).any(axis=1)
    out[ok] = win[ok] @ w
    res = pd.Series(out, index=fine.index[:n])
    return res[res.index.minute % 15 == 0]


def to_15min_flag(s: pd.Series) -> pd.Series:
    """布尔标记：15min 窗口内任一 10min 点为真即真。"""
    return s.fillna(0).astype(float).resample("15min").max().fillna(0).astype(bool)




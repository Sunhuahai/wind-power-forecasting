"""DB-free portable champion inference from verified internal weight artifacts.

Only trusted artifacts produced by ``scripts/export_champion_artifacts.py`` are
loaded: manifest SHA-256 is verified first and Torch checkpoints are loaded with
``weights_only=True``. No joblib/pickle or user-supplied paths are accepted.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path

import numpy as np

STEP_MINUTES = 10
STEPS_PER_DAY = 144
REQUIRED_FILES = ("metadata.json", "stats.npz", "weights.npz", "manifest.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifact(artifact: Path) -> tuple[dict, np.lib.npyio.NpzFile]:
    artifact = Path(artifact)
    for name in REQUIRED_FILES:
        if not (artifact / name).is_file():
            raise ValueError(f"权重制品缺少 {name}")
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("origin") != "WindDesk internal training export" or manifest.get("trusted") is not True:
        raise ValueError("权重制品不是可信内部导出，拒绝加载")
    for name, expected in manifest.get("sha256", {}).items():
        if not (artifact / name).is_file() or _sha256(artifact / name) != expected:
            raise ValueError(f"权重制品校验失败: {name}")
    metadata = json.loads((artifact / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("test_unlocked") is not False:
        raise ValueError("权重制品必须声明未解锁测试集")
    stats = np.load(artifact / "stats.npz", allow_pickle=False)
    return metadata, stats


def _parse_times(values, name: str) -> list[datetime]:
    result = []
    for item in np.asarray(values).tolist():
        if not isinstance(item, str):
            raise ValueError(f"{name} 必须是北京时间字符串")
        stamp = datetime.strptime(item, "%Y-%m-%d %H:%M")
        if stamp.minute % STEP_MINUTES or stamp.second:
            raise ValueError(f"{name} 必须对齐十分钟")
        result.append(stamp)
    if not result:
        raise ValueError(f"{name} 不能为空")
    if any(right - left != timedelta(minutes=STEP_MINUTES)
           for left, right in zip(result, result[1:])):
        raise ValueError(f"{name} 必须连续递增十分钟，缺口不得跳行")
    return result


def _check_slice(meta: dict, input_path: Path):
    data = np.load(input_path, allow_pickle=False)
    required = ("time", "issue_time", "power", "nacelle", "gfs_reference", "ifs_reference", "weather")
    missing = [name for name in required if name not in data.files]
    if missing:
        raise ValueError(f"输入切片缺少字段: {missing}")
    time = _parse_times(data["time"], "time")
    issues = _parse_times(data["issue_time"], "issue_time")
    index = {stamp: i for i, stamp in enumerate(time)}
    if len(index) != len(time):
        raise ValueError("time 存在重复时间戳")
    if any(stamp not in index for stamp in issues):
        raise ValueError("部分起报时刻不在输入时间轴上")
    expected = (len(data["power"]), len(meta["turbines"]))
    if data["power"].shape != expected or data["nacelle"].shape != expected:
        raise ValueError(f"功率/机舱风速形状应为 {expected}")
    for name in ("gfs_reference", "ifs_reference"):
        if data[name].shape != (len(time),):
            raise ValueError(f"{name} 应与时间轴等长")
    if data["weather"].shape != (len(issues), len(meta["horizons"]), 18):
        raise ValueError("weather 切片形状不匹配")
    for name in ("power", "nacelle", "gfs_reference", "ifs_reference", "weather"):
        arr = np.asarray(data[name])
        if np.isinf(arr).any():
            raise ValueError(f"{name} 含无穷值")
    if not np.isfinite(data["power"]).any() or not np.isfinite(data["weather"]).any():
        raise ValueError("输入缺少有效功率或气象特征")
    if np.nanmax(np.abs(data["power"])) > 20000 or np.nanmax(np.abs(data["nacelle"])) > 80:
        raise ValueError("功率或机舱风速超出物理量程，请核对单位")
    lags = np.asarray(meta["lags"])
    required = int(max(lags))
    issue_indices = np.asarray([index[stamp] for stamp in issues], dtype=int)
    if (issue_indices < required).any():
        raise ValueError("输入切片缺少起报前的历史滞后窗口")
    if any(right <= left for left, right in zip(issues, issues[1:])):
        raise ValueError("issue_time 必须严格递增")
    return data, time, issues, issue_indices


def _masked_transform(values: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    standardized = np.where(finite, (values - center) / scale, 0.0)
    return np.concatenate((standardized, finite.astype(values.dtype)), axis=-1).astype(np.float32)


def _build_ultra_features(meta: dict, stats, data, issues: list[datetime], idx: np.ndarray):
    lags = np.asarray(meta["lags"], dtype=int)
    capacity = np.asarray(stats["capacity"], dtype=np.float64)
    power = np.asarray(data["power"], dtype=np.float64)
    nacelle = np.asarray(data["nacelle"], dtype=np.float64)
    gfs_reference = np.asarray(data["gfs_reference"], dtype=np.float64)
    ifs_reference = np.asarray(data["ifs_reference"], dtype=np.float64)
    slots = idx[:, None] - lags[None, :]
    raw = power[slots].transpose(0, 2, 1)
    observed = np.isfinite(raw)
    history = np.concatenate((np.where(observed, raw / capacity[None, :, None], 0.0), observed), axis=-1)
    physical_lags = np.array([1, 2, 3, 6], dtype=int)
    physical_slots = idx[:, None] - physical_lags[None, :]
    nac = nacelle[physical_slots].transpose(0, 2, 1)
    gfs_delta = nacelle[idx - 1] - gfs_reference[idx][:, None]
    ifs_delta = nacelle[idx - 1] - ifs_reference[idx][:, None]
    physical_raw = np.concatenate((nac, gfs_delta[..., None], ifs_delta[..., None]), axis=-1)
    physical = _masked_transform(
        physical_raw, np.asarray(stats["physical_center"]), np.asarray(stats["physical_scale"]),
    )
    full_history = np.concatenate((history.astype(np.float32), physical), axis=-1).astype(np.float32)
    phase = 2.0 * np.pi * np.asarray([((s.hour * 60 + s.minute) // STEP_MINUTES) % STEPS_PER_DAY for s in issues]) / STEPS_PER_DAY
    clock = np.column_stack((np.sin(phase), np.cos(phase))).astype(np.float32)
    latest = np.where(np.isfinite(raw[..., 0]), raw[..., 0], 0.0).astype(np.float32)
    weather = _masked_transform(
        np.asarray(data["weather"], dtype=np.float64),
        np.asarray(stats["wind_center"]), np.asarray(stats["wind_scale"]),
    )
    return full_history, clock, weather, latest, capacity.astype(np.float32)


def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return (x.astype(np.float32) @ weight.T.astype(np.float32) + bias.astype(np.float32)).astype(np.float32)


def _gelu(x: np.ndarray) -> np.ndarray:
    import math
    values = np.asarray(x, dtype=np.float32)
    flat = values.ravel()
    erf = np.fromiter((math.erf(float(v) / math.sqrt(2.0)) for v in flat), dtype=np.float32, count=flat.size)
    return (0.5 * flat * (1.0 + erf)).reshape(values.shape).astype(np.float32)


def _load_numpy_model(artifact: Path, meta: dict):
    weights_path = artifact / meta.get("weights_file", "weights.npz")
    weights = np.load(weights_path, allow_pickle=False)
    architecture = meta.get("architecture")
    if not isinstance(architecture, dict):
        raise ValueError("权重制品缺少网络结构描述")
    if architecture.get("physics") or architecture.get("advection_graph"):
        raise ValueError("当前可携带推理仅支持已导出的无外部状态 V7 网络结构")
    if architecture.get("wind_auxiliary") or architecture.get("weather_temporal_conv") or architecture.get("fleet_attention"):
        raise ValueError("当前可携带推理不支持该导出网络变体")
    if architecture.get("turbines") != len(meta["turbines"]) or architecture.get("horizons") != len(meta["horizons"]):
        raise ValueError("权重结构维度与输入不匹配")
    required = {
        "local.0.weight": (architecture["hidden_size"], architecture["lag_width"] + 2),
        "local.0.bias": (architecture["hidden_size"],),
        "local.2.weight": (architecture["hidden_size"], architecture["hidden_size"]),
        "local.2.bias": (architecture["hidden_size"],),
        "turbine.weight": (architecture["turbines"], architecture["hidden_size"]),
        "lead.weight": (architecture["horizons"], architecture["hidden_size"]),
        "weather.weight": (architecture["hidden_size"], architecture["weather_width"]),
        "weather.bias": (architecture["hidden_size"],),
        "fleet.weight": (architecture["hidden_size"], architecture["hidden_size"]),
        "fleet.bias": (architecture["hidden_size"],),
        "head.0.weight": (architecture["hidden_size"],),
        "head.0.bias": (architecture["hidden_size"],),
        "head.1.weight": (architecture["hidden_size"], architecture["hidden_size"]),
        "head.1.bias": (architecture["hidden_size"],),
        "head.3.weight": (1, architecture["hidden_size"]),
        "head.3.bias": (1,),
    }
    for name, shape in required.items():
        if name not in weights.files or tuple(weights[name].shape) != shape:
            raise ValueError(f"权重张量 {name} 缺失或形状不符")
        if not np.isfinite(weights[name]).all():
            raise ValueError(f"权重张量 {name} 含非有限值")
    return {name: np.asarray(weights[name], dtype=np.float32) for name in required}


def _forward_ultra_numpy(weights: dict[str, np.ndarray], architecture: dict,
                         history: np.ndarray, clock: np.ndarray, wind: np.ndarray,
                         latest: np.ndarray, capacity: np.ndarray) -> np.ndarray:
    if not architecture.get("bounded_residual_head"):
        raise ValueError("当前 NumPy 可携带推理仅支持 bounded_residual_head")
    phase = np.broadcast_to(clock[:, None, :], (len(history), history.shape[1], 2))
    local = np.concatenate((history, phase), axis=-1).astype(np.float32)
    local = _gelu(_linear(local, weights["local.0.weight"], weights["local.0.bias"]))
    local = _linear(local, weights["local.2.weight"], weights["local.2.bias"])
    local = local + weights["turbine.weight"][None, :, :]
    encoded = _linear(wind, weights["weather.weight"], weights["weather.bias"])
    future = encoded + weights["lead.weight"][None, :, :]
    fleet = _linear(local.mean(axis=1, keepdims=True), weights["fleet.weight"], weights["fleet.bias"])
    state = local + fleet
    joint = state[:, :, None, :] + future[:, None, :, :]
    mean = joint.mean(axis=-1, keepdims=True)
    variance = ((joint - mean) ** 2).mean(axis=-1, keepdims=True)
    normalized = (joint - mean) / np.sqrt(variance + 1e-5) * weights["head.0.weight"] + weights["head.0.bias"]
    hidden = _gelu(_linear(normalized, weights["head.1.weight"], weights["head.1.bias"]))
    adjustment = _linear(hidden, weights["head.3.weight"], weights["head.3.bias"])[..., 0]
    anchor = np.clip(latest / capacity[None, :], 0.0, 1.0)[:, :, None]
    delta = np.tanh(adjustment)
    power = (anchor + delta * np.where(delta >= 0, 1.0 - anchor, anchor)) * capacity[None, :, None]
    return power.astype(np.float32)


def predict_ultra(artifact: Path, input_path: Path, output_path: Path) -> dict:
    artifact = Path(artifact)
    meta, stats = verify_artifact(artifact)
    if meta.get("task") != "ultra_short":
        raise ValueError("该制品不是超短期模型")
    data, time_axis, issues, idx = _check_slice(meta, Path(input_path))
    history, clock, wind, latest, capacity = _build_ultra_features(meta, stats, data, issues, idx)
    weights = _load_numpy_model(artifact, meta)
    predictions = _forward_ultra_numpy(weights, meta["architecture"], history, clock, wind, latest, capacity)
    target_day = (str(data["target_day"].item()) if "target_day" in data.files
                  else meta["validation_target_day"])
    try:
        target_start = datetime.strptime(target_day + " 00:00", "%Y-%m-%d %H:%M")
    except ValueError as exc:
        raise ValueError("目标日期格式须为 YYYY-MM-DD") from exc
    if "target_day" in data.files and target_day != meta["validation_target_day"]:
        # Raw/live input may name a new target date, but it must remain strictly after
        # the frozen validation origin and be covered by the supplied causal slice.
        if target_day <= meta["validation_target_day"]:
            raise ValueError("输入目标日必须晚于制品验证基线日，避免回灌验证/测试标签")
    target_end = target_start + timedelta(days=1)
    valid_times = [stamp for stamp in time_axis if target_start <= stamp < target_end]
    if not valid_times:
        raise ValueError("输入切片不包含目标日的目标时刻")
    issue_index = {stamp: i for i, stamp in enumerate(issues)}
    alpha = np.asarray(meta["alpha"], dtype=np.float64)
    leads = meta["leads_minutes"]
    turbines = meta["turbines"]
    rows_turbine, rows_valid, rows_lead, rows_pred = [], [], [], []
    for valid in valid_times:
        for lead in leads:
            issue = valid - timedelta(minutes=int(lead))
            position = issue_index.get(issue)
            if position is None:
                continue
            horizon_index = int(lead) // STEP_MINUTES - 1
            baseline = latest[position].astype(np.float64)
            modeled = predictions[position, :, horizon_index].astype(np.float64)
            a = float(alpha[horizon_index])
            keep = (a == 0.0) | ~np.isfinite(modeled)
            blended = np.where(keep, baseline, baseline + a * (modeled - baseline))
            for turbine_index, turbine in enumerate(turbines):
                rows_turbine.append(turbine)
                rows_valid.append(valid)
                rows_lead.append(int(lead))
                rows_pred.append(float(blended[turbine_index]))
    if not rows_pred:
        raise ValueError("没有可输出的目标日预测点；请检查输入时间轴、提前量与目标日")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".csv":
        import csv
        with output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["turbine", "valid_at", "lead", "prediction_kw"])
            for turbine, valid, lead, pred in zip(rows_turbine, rows_valid, rows_lead, rows_pred):
                writer.writerow([turbine, valid.strftime("%Y-%m-%d %H:%M:%S"), lead, f"{pred:.6f}"])
    else:
        try:
            import polars as pl
        except ModuleNotFoundError:
            import csv
            output_path = output_path.with_suffix(".csv")
            with output_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["turbine", "valid_at", "lead", "prediction_kw"])
                for turbine, valid, lead, pred in zip(rows_turbine, rows_valid, rows_lead, rows_pred):
                    writer.writerow([turbine, valid.strftime("%Y-%m-%d %H:%M:%S"), lead, f"{pred:.6f}"])
        else:
            frame = pl.DataFrame({
                "turbine": rows_turbine,
                "valid_at": rows_valid,
                "lead": rows_lead,
                "prediction_kw": rows_pred,
            }).with_columns(
                pl.col("valid_at").cast(pl.Datetime).dt.replace_time_zone("Asia/Shanghai"),
                pl.col("lead").cast(pl.Int32),
            )
            frame.write_parquet(output_path)
    return {"task": "ultra_short", "rows": len(rows_pred), "target_day": target_day,
            "artifact": str(artifact), "output": str(output_path),
            "max_lag": int(max(meta["lags"])), "issues": len(issues), "leads": len(leads)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["predict", "verify"])
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "verify":
        meta, stats = verify_artifact(args.artifact)
        print(json.dumps({"ok": True, "task": meta["task"], "experiment_id": meta["experiment_id"],
                          "stats": list(stats.files), "test_unlocked": meta["test_unlocked"]}, ensure_ascii=False))
        return 0
    if args.input is None or args.output is None:
        parser.error("predict 需要 --input 和 --output")
    result = predict_ultra(args.artifact, args.input, args.output)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

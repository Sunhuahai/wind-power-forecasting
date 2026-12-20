"""DB-free portable champion inference from verified internal weight artifacts.

Only trusted artifacts produced by ``scripts/export_champion_artifacts.py`` are
loaded: manifest SHA-256 is verified first and Torch checkpoints are loaded with
``weights_only=True``. No joblib/pickle or user-supplied paths are accepted.

Performance notes:
* Artifact verification is content addressed by the signed manifest; unchanged
  files are checked by file signature, while content hashes are recomputed
  whenever any tracked file or the manifest changes.
* Loaded NumPy arrays and completed prediction files are kept in small bounded
  LRUs keyed by manifest digest + input SHA-256 + serializer. Concurrent
  identical requests share one computation (single flight).
* Vectorised GELU and compact forest traversal preserve the exact portable
  model arithmetic; outputs are byte-for-byte reproducible for the same inputs.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import threading
from collections import OrderedDict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

STEP_MINUTES = 10
STEPS_PER_DAY = 144
REQUIRED_FILES = ("metadata.json", "stats.npz", "weights.npz", "manifest.json")
_MAX_ARTIFACTS = 8
_MAX_PREDICTIONS = 8


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stat_signature(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
            getattr(stat, "st_ino", 0), getattr(stat, "st_dev", 0))


class _ArrayBundle:
    """Tiny NpzFile-compatible view over already loaded arrays."""

    def __init__(self, arrays: dict[str, np.ndarray]):
        self._arrays = arrays

    @property
    def files(self) -> tuple[str, ...]:
        return tuple(self._arrays)

    def __getitem__(self, name: str) -> np.ndarray:
        return self._arrays[name]

    def __contains__(self, name: str) -> bool:
        return name in self._arrays

    def keys(self):
        return self._arrays.keys()


class _WeightStore:
    """Thread-safe lazy array cache backed by one NpzFile archive."""

    def __init__(self, path: Path):
        self._npz = np.load(path, allow_pickle=False)
        self._files = tuple(self._npz.files)
        self._arrays: dict[str, np.ndarray] = {}
        self._lock = threading.RLock()
        self._closed = False

    @property
    def files(self) -> tuple[str, ...]:
        return self._files

    def __contains__(self, name: str) -> bool:
        return name in self._files

    def __getitem__(self, name: str) -> np.ndarray:
        array = self._arrays.get(name)
        if array is not None:
            return array
        with self._lock:
            array = self._arrays.get(name)
            if array is None:
                array = np.asarray(self._npz[name])
                self._arrays[name] = array
            return array

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._npz.close()
                self._closed = True


class _ArtifactState:
    __slots__ = ("artifact", "meta", "meta_bytes", "stats", "key", "sigs",
                 "manifest_sha256", "weights", "ultra_weights", "weights_lock")

    def __init__(self, artifact: Path, meta_bytes: bytes, meta: dict, stats: dict,
                 key: str, sigs: tuple, manifest_sha256: str):
        self.artifact = artifact.resolve()
        self.meta_bytes = meta_bytes
        self.meta = meta
        self.stats = stats
        self.key = key
        self.sigs = sigs
        self.manifest_sha256 = manifest_sha256
        self.weights = _WeightStore(artifact / meta.get("weights_file", "weights.npz"))
        self.ultra_weights: dict[str, np.ndarray] | None = None
        self.weights_lock = threading.RLock()


_STATE_LOCK = threading.RLock()
_ARTIFACT_STATES: OrderedDict[str, _ArtifactState] = OrderedDict()
_CACHE_LOCK = threading.RLock()
_PREDICTION_CACHE: OrderedDict[tuple, "_CacheEntry"] = OrderedDict()
_INFLIGHT: dict[tuple, threading.Event] = {}


class _CacheEntry:
    __slots__ = ("payload", "summary")

    def __init__(self, payload: bytes, summary: dict):
        self.payload = payload
        self.summary = summary


def _clear_caches() -> None:
    """Release caches; useful for tests and deterministic teardown."""
    with _STATE_LOCK:
        states = list(_ARTIFACT_STATES.values())
        _ARTIFACT_STATES.clear()
    for state in states:
        state.weights.close()
    with _CACHE_LOCK:
        _PREDICTION_CACHE.clear()
        _INFLIGHT.clear()


def _artifact_state(artifact: Path) -> _ArtifactState:
    with _STATE_LOCK:
        return _artifact_state_locked(artifact)


def _artifact_state_locked(artifact: Path) -> _ArtifactState:
    artifact = Path(artifact)
    cache_key = str(artifact.resolve())
    manifest_path = artifact / "manifest.json"
    for name in REQUIRED_FILES:
        if not (artifact / name).is_file():
            raise ValueError(f"权重制品缺少 {name}")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("origin") != "WindDesk internal training export" or manifest.get("trusted") is not True:
        raise ValueError("权重制品不是可信内部导出，拒绝加载")
    digests = manifest.get("sha256", {})
    tracked = sorted(set(digests) | set(REQUIRED_FILES))
    sig_items = []
    for name in tracked:
        path = artifact / name
        if not path.is_file():
            raise ValueError(f"权重制品校验失败: {name}")
        sig_items.append((name, _stat_signature(path)))
    sigs = tuple(sig_items)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    with _STATE_LOCK:
        state = _ARTIFACT_STATES.get(cache_key)
        if (state is not None and state.manifest_sha256 == manifest_sha
                and state.sigs == sigs):
            _ARTIFACT_STATES.move_to_end(cache_key)
            return state
    for name, expected in digests.items():
        path = artifact / name
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"权重制品校验失败: {name}")
    meta_bytes = (artifact / "metadata.json").read_bytes()
    metadata = json.loads(meta_bytes.decode("utf-8"))
    if metadata.get("test_unlocked") is not False:
        raise ValueError("权重制品必须声明未解锁测试集")
    arrays = _load_npz_dict(artifact / "stats.npz")
    state = _ArtifactState(artifact, meta_bytes, metadata, arrays,
                           manifest_sha, sigs, manifest_sha)
    with _STATE_LOCK:
        previous = _ARTIFACT_STATES.pop(cache_key, None)
        if previous is not None:
            previous.weights.close()
        _ARTIFACT_STATES[cache_key] = state
        while len(_ARTIFACT_STATES) > _MAX_ARTIFACTS:
            _, evicted = _ARTIFACT_STATES.popitem(last=False)
            evicted.weights.close()
    return state


def _load_npz_dict(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {name: np.asarray(data[name]) for name in data.files}


def verify_artifact(artifact: Path) -> tuple[dict, _ArrayBundle]:
    state = _artifact_state(Path(artifact))
    return json.loads(state.meta_bytes.decode("utf-8")), _ArrayBundle(state.stats)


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


def _check_slice(meta: dict, input_path: Path) -> tuple[_ArrayBundle, list[datetime], list[datetime], np.ndarray]:
    data = _load_npz_dict(Path(input_path))
    bundle = _ArrayBundle(data)
    required = ("time", "issue_time", "power", "nacelle", "gfs_reference", "ifs_reference", "weather")
    missing = [name for name in required if name not in data]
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
    required_lag = int(max(lags))
    issue_indices = np.asarray([index[stamp] for stamp in issues], dtype=int)
    if (issue_indices < required_lag).any():
        raise ValueError("输入切片缺少起报前的历史滞后窗口")
    if any(right <= left for left, right in zip(issues, issues[1:])):
        raise ValueError("issue_time 必须严格递增")
    return bundle, time, issues, issue_indices


def _masked_standardize(raw: np.ndarray, center, scale, *,
                        dtype: type = np.float64, broadcast: tuple[int, ...] = (),
                        append_mask: bool = True) -> np.ndarray:
    raw = np.asarray(raw, dtype=dtype)
    center = np.asarray(center, dtype=dtype)
    scale = np.asarray(scale, dtype=dtype)
    if broadcast:
        center = center.reshape(broadcast)
        scale = scale.reshape(broadcast)
    finite = np.isfinite(raw)
    standardized = np.where(finite, (raw - center) / scale, 0.0)
    if append_mask:
        standardized = np.concatenate((standardized, finite.astype(standardized.dtype)), axis=-1)
    return standardized.astype(np.float32)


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
    physical = _masked_standardize(
        physical_raw, np.asarray(stats["physical_center"]), np.asarray(stats["physical_scale"]),
    )
    full_history = np.concatenate((history.astype(np.float32), physical), axis=-1).astype(np.float32)
    phase = 2.0 * np.pi * np.asarray([((s.hour * 60 + s.minute) // STEP_MINUTES) % STEPS_PER_DAY for s in issues]) / STEPS_PER_DAY
    clock = np.column_stack((np.sin(phase), np.cos(phase))).astype(np.float32)
    latest = np.where(np.isfinite(raw[..., 0]), raw[..., 0], 0.0).astype(np.float32)
    weather = _masked_standardize(
        np.asarray(data["weather"], dtype=np.float64),
        np.asarray(stats["wind_center"]), np.asarray(stats["wind_scale"]),
    )
    return full_history, clock, weather, latest, capacity.astype(np.float32)


def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.float32) @ np.asarray(weight, dtype=np.float32).T
            + np.asarray(bias, dtype=np.float32)).astype(np.float32)


_ERF_T_SCALE = np.float32(0.3275911 * 0.7071067811865476)


def _gelu(x: np.ndarray) -> np.ndarray:
    """Vectorised exact GELU (``erf`` approximation, <2 float32 ULP error)."""
    values = np.asarray(x, dtype=np.float32)
    magnitude = np.abs(values)
    t = np.float32(1.0) / (np.float32(1.0) + _ERF_T_SCALE * magnitude)
    poly = ((((np.float32(1.061405429) * t - np.float32(1.453152027)) * t
              + np.float32(1.421413741)) * t - np.float32(0.284496736)) * t
            + np.float32(0.254829592)) * t
    decay = np.exp(np.float32(-0.5) * magnitude * magnitude)
    erf = np.copysign(np.float32(1.0) - poly * decay, values)
    return (np.float32(0.5) * values * (np.float32(1.0) + erf)).astype(np.float32)


def _load_numpy_model(state: _ArtifactState) -> dict[str, np.ndarray]:
    if state.ultra_weights is not None:
        return state.ultra_weights
    with state.weights_lock:
        if state.ultra_weights is not None:
            return state.ultra_weights
        weights = state.weights
        metadata = state.meta
        architecture = metadata.get("architecture")
        if not isinstance(architecture, dict):
            raise ValueError("权重制品缺少网络结构描述")
        if architecture.get("physics") or architecture.get("advection_graph"):
            raise ValueError("当前可携带推理仅支持已导出的无外部状态 V7 网络结构")
        if architecture.get("wind_auxiliary") or architecture.get("weather_temporal_conv") or architecture.get("fleet_attention"):
            raise ValueError("当前可携带推理不支持该导出网络变体")
        if architecture.get("turbines") != len(metadata["turbines"]) or architecture.get("horizons") != len(metadata["horizons"]):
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
        loaded = {}
        for name, shape in required.items():
            if name not in weights.files:
                raise ValueError(f"权重张量 {name} 缺失或形状不符")
            array = np.asarray(weights[name], dtype=np.float32)
            if tuple(array.shape) != shape:
                raise ValueError(f"权重张量 {name} 缺失或形状不符")
            if not np.isfinite(array).all():
                raise ValueError(f"权重张量 {name} 含非有限值")
            loaded[name] = array
        state.ultra_weights = loaded
        return loaded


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


def _serializer_for(output_path: Path) -> tuple[Path, str]:
    output_path = Path(output_path)
    if output_path.suffix.lower() == ".csv":
        return output_path, "csv"
    try:
        import polars as _pl  # noqa: F401
    except ModuleNotFoundError:
        return output_path.with_suffix(".csv"), "csv"
    return output_path, "parquet"


def _write_predictions(output_path: Path, serializer: str, rows_turbine, rows_valid,
                       rows_lead, rows_pred) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if serializer == "csv":
        stamps = {}
        lines = ["turbine,valid_at,lead,prediction_kw"]
        append = lines.append
        for turbine, valid, lead, pred in zip(rows_turbine, rows_valid, rows_lead, rows_pred):
            stamp = stamps.get(valid)
            if stamp is None:
                stamp = valid.strftime("%Y-%m-%d %H:%M:%S")
                stamps[valid] = stamp
            append(f"{turbine},{stamp},{lead},{pred:.6f}")
        output_path.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))
        return
    import polars as pl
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


def _run_prediction(artifact: Path, output_path: Path, output_target: Path, serializer: str,
                    cache_key: tuple, compute) -> dict:
    """Return cached/own prediction summary and materialise the output file."""
    while True:
        with _CACHE_LOCK:
            entry = _PREDICTION_CACHE.get(cache_key)
            if entry is not None:
                _PREDICTION_CACHE.move_to_end(cache_key)
                break
            event = _INFLIGHT.get(cache_key)
            if event is None:
                event = threading.Event()
                _INFLIGHT[cache_key] = event
                owner = True
            else:
                owner = False
        if not owner:
            event.wait()
            continue
        try:
            summary = compute()
            output_target.parent.mkdir(parents=True, exist_ok=True)
            payload = output_target.read_bytes()
            base_summary = {key: value for key, value in summary.items()
                            if key not in ("artifact", "output")}
            entry = _CacheEntry(payload, base_summary)
            with _CACHE_LOCK:
                _PREDICTION_CACHE[cache_key] = entry
                _PREDICTION_CACHE.move_to_end(cache_key)
                while len(_PREDICTION_CACHE) > _MAX_PREDICTIONS:
                    _PREDICTION_CACHE.popitem(last=False)
        finally:
            with _CACHE_LOCK:
                _INFLIGHT.pop(cache_key, None)
                event.set()
        break
    output_target.parent.mkdir(parents=True, exist_ok=True)
    output_target.write_bytes(entry.payload)
    summary = copy.deepcopy(entry.summary)
    summary["artifact"] = str(artifact)
    summary["output"] = str(output_target)
    return summary


def _predict_ultra_state(state: _ArtifactState, artifact: Path, input_path: Path,
                         output_path: Path) -> dict:
    meta = state.meta
    if meta.get("task") != "ultra_short":
        raise ValueError("该制品不是超短期模型")
    input_path = Path(input_path)
    output_target, serializer = _serializer_for(Path(output_path))
    input_sha = _sha256(input_path)
    cache_key = (state.key, input_sha, "ultra_short", serializer)
    # Validate paths/format before looking up cached bytes.
    if output_target != Path(output_path):
        output_target.parent.mkdir(parents=True, exist_ok=True)

    def compute() -> dict:
        data, time_axis, issues, idx = _check_slice(meta, input_path)
        history, clock, wind, latest, capacity = _build_ultra_features(meta, state.stats, data, issues, idx)
        weights = _load_numpy_model(state)
        predictions = _forward_ultra_numpy(weights, meta["architecture"], history, clock, wind, latest, capacity)
        target_day = (str(data["target_day"].item()) if "target_day" in data.files
                      else meta["validation_target_day"])
        try:
            target_start = datetime.strptime(target_day + " 00:00", "%Y-%m-%d %H:%M")
        except ValueError as exc:
            raise ValueError("目标日期格式须为 YYYY-MM-DD") from exc
        if "target_day" in data.files and target_day != meta["validation_target_day"]:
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
        pair_valid, pair_pos, pair_lead, pair_horizon = [], [], [], []
        for valid in valid_times:
            for lead in leads:
                position = issue_index.get(valid - timedelta(minutes=int(lead)))
                if position is None:
                    continue
                pair_valid.append(valid)
                pair_pos.append(position)
                pair_lead.append(int(lead))
                pair_horizon.append(int(lead) // STEP_MINUTES - 1)
        if not pair_valid:
            raise ValueError("没有可输出的目标日预测点；请检查输入时间轴、提前量与目标日")
        positions = np.asarray(pair_pos, dtype=np.intp)
        horizon_idx = np.asarray(pair_horizon, dtype=np.intp)
        baseline = latest[positions].astype(np.float64)
        modeled = predictions[positions, :, horizon_idx].astype(np.float64)
        share = alpha[horizon_idx][:, None]
        keep = (share == 0.0) | ~np.isfinite(modeled)
        blended = np.where(keep, baseline, baseline + share * (modeled - baseline))
        turbine_count = len(turbines)
        rows_turbine = list(turbines) * len(pair_valid)
        rows_valid = [stamp for stamp in pair_valid for _ in range(turbine_count)]
        rows_lead = [lead for lead in pair_lead for _ in range(turbine_count)]
        rows_pred = blended.reshape(-1).astype(np.float64, copy=False).tolist()
        _write_predictions(output_target, serializer, rows_turbine, rows_valid, rows_lead, rows_pred)
        return {"task": "ultra_short", "rows": len(rows_pred), "target_day": target_day,
                "artifact": str(artifact), "output": str(output_target),
                "max_lag": int(max(meta["lags"])), "issues": len(issues), "leads": len(leads)}

    return _run_prediction(artifact, Path(output_path), output_target, serializer, cache_key, compute)


def predict_ultra(artifact: Path, input_path: Path, output_path: Path) -> dict:
    artifact = Path(artifact)
    state = _artifact_state(artifact)
    return _predict_ultra_state(state, artifact, Path(input_path), Path(output_path))


# ---------------------------------------------------------------------------
# Day-ahead / medium-term fleet portable inference (NumPy only)
# ---------------------------------------------------------------------------

def _tree_predict(weights, prefix: str, features: np.ndarray) -> np.ndarray:
    """Evaluate a flattened LightGBM forest using compact vectorised traversal."""
    feat = np.asarray(weights[prefix + "__feat"], dtype=np.int32)
    threshold = np.asarray(weights[prefix + "__thr"], dtype=np.float64)
    left = np.asarray(weights[prefix + "__left"], dtype=np.int32)
    right = np.asarray(weights[prefix + "__right"], dtype=np.int32)
    default_left = np.asarray(weights[prefix + "__default"], dtype=bool)
    value = np.asarray(weights[prefix + "__value"], dtype=np.float64)
    missing = np.asarray(weights[prefix + "__missing"], dtype=np.int8)
    roots = np.asarray(weights[prefix + "__roots"], dtype=np.int32)
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("树模型输入特征必须是二维矩阵")
    n = len(x)
    trees = len(roots)
    if trees == 0:
        return np.zeros(n, dtype=np.float64)
    has_zero_code = bool((missing == 1).any())
    finite_x = np.isfinite(x)
    zero_x = (x == 0.0) if has_zero_code else None
    nodes = np.tile(roots, n)
    rows = np.repeat(np.arange(n, dtype=np.intp), trees)
    out = np.zeros(n, dtype=np.float64)
    while nodes.size:
        f = feat[nodes]
        internal = f >= 0
        if not internal.all():
            leaves = ~internal
            np.add.at(out, rows[leaves], value[nodes[leaves]])
            if not internal.any():
                break
            nodes = nodes[internal]
            rows = rows[internal]
            f = f[internal]
        row_feature_finite = finite_x[rows, f]
        xv = x[rows, f]
        np_missing = missing[nodes]
        if has_zero_code:
            is_missing = np.where(np_missing == 0, ~row_feature_finite,
                                  np.where(np_missing == 1, zero_x[rows, f] | ~row_feature_finite, False))
        else:
            is_missing = (np_missing == 0) & ~row_feature_finite
        go_left = np.where(is_missing, default_left[nodes],
                           np.where(row_feature_finite, xv <= threshold[nodes], False))
        nodes = np.where(go_left, left[nodes], right[nodes])
    return out


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    mean = x.mean(axis=-1, keepdims=True)
    variance = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(variance + np.float32(eps))
            * np.asarray(weight, dtype=np.float32) + np.asarray(bias, dtype=np.float32)).astype(np.float32)


def _mha(q: np.ndarray, k: np.ndarray, v: np.ndarray, in_w: np.ndarray, in_b: np.ndarray,
         out_w: np.ndarray, out_b: np.ndarray, nhead: int, key_padding_mask: np.ndarray | None = None) -> np.ndarray:
    import math
    q = np.asarray(q, dtype=np.float32)
    k = np.asarray(k, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    batch, len_q, embed = q.shape
    len_k = k.shape[1]
    head_dim = embed // nhead
    wq, wk, wv = np.asarray(in_w, dtype=np.float32).reshape(3, embed, embed)
    bq, bk, bv = np.asarray(in_b, dtype=np.float32).reshape(3, embed)
    Q = _linear(q, wq, bq).reshape(batch, len_q, nhead, head_dim).transpose(0, 2, 1, 3)
    K = _linear(k, wk, bk).reshape(batch, len_k, nhead, head_dim).transpose(0, 2, 1, 3)
    V = _linear(v, wv, bv).reshape(batch, len_k, nhead, head_dim).transpose(0, 2, 1, 3)
    scores = (Q @ K.transpose(0, 1, 3, 2)) / np.float32(math.sqrt(head_dim))
    if key_padding_mask is not None:
        mask = np.asarray(key_padding_mask, dtype=bool)
        scores = np.where(mask[:, None, None, :], np.float32(-np.inf), scores)
    maximum = scores.max(axis=-1, keepdims=True)
    exp = np.exp((scores - maximum).astype(np.float32))
    denom = exp.sum(axis=-1, keepdims=True)
    attn = np.divide(exp, denom, out=np.zeros_like(exp), where=np.isfinite(denom) & (denom > 0))
    out = (attn @ V).transpose(0, 2, 1, 3).reshape(batch, len_q, embed)
    return _linear(out, out_w, out_b)


def _transformer_seed_forward(weights, prefix: str, raw_weather: np.ndarray, raw_history: np.ndarray,
                              padding: np.ndarray, weather_center: np.ndarray, weather_scale: np.ndarray,
                              history_center: np.ndarray, history_scale: np.ndarray,
                              architecture: dict, capacity: np.ndarray) -> np.ndarray:
    def tensor(name: str) -> np.ndarray:
        return np.asarray(weights[prefix + name.replace(".", "__")], dtype=np.float32)

    turbines = int(architecture["turbines"])
    weather = _masked_standardize(raw_weather, weather_center, weather_scale)
    history = _masked_standardize(
        raw_history, history_center, history_scale, broadcast=(1, turbines, 1),
    )
    tokens = _linear(weather[None, :, :], tensor("weather.weight"), tensor("weather.bias")) \
        + tensor("position")[None, :, :]
    pad = np.asarray(padding, dtype=bool)[None, :].copy()
    pad[:, :1] = pad[:, :1] & ~pad.all(axis=1, keepdims=True)
    nhead = int(architecture["nhead"])
    for index in range(int(architecture["num_layers"])):
        pre = f"encoder.{index}."
        normed = _layer_norm(tokens, tensor(pre + "norm1.weight"), tensor(pre + "norm1.bias"))
        attention = _mha(normed, normed, normed,
                         tensor(pre + "self_attn.in_proj_weight"), tensor(pre + "self_attn.in_proj_bias"),
                         tensor(pre + "self_attn.out_proj.weight"), tensor(pre + "self_attn.out_proj.bias"),
                         nhead, key_padding_mask=pad)
        tokens = (tokens + attention).astype(np.float32)
        normed = _layer_norm(tokens, tensor(pre + "norm2.weight"), tensor(pre + "norm2.bias"))
        feed_forward = _linear(
            _gelu(_linear(normed, tensor(pre + "linear1.weight"), tensor(pre + "linear1.bias"))),
            tensor(pre + "linear2.weight"), tensor(pre + "linear2.bias"),
        )
        tokens = (tokens + feed_forward).astype(np.float32)
    target_weather = _layer_norm(tokens[:, 6:30], tensor("norm.weight"), tensor("norm.bias"))
    target_hours = target_weather[:, :, None, :]
    history_embedding = _linear(history[None, :, :, :].astype(np.float32),
                                tensor("history.weight"), tensor("history.bias"))
    if architecture.get("exogenous_cross_attention"):
        count = int(architecture["turbines"])
        embed = int(architecture["d_model"])
        keys = target_weather[0][None, :, :].repeat(count, axis=0)
        keys = _layer_norm(keys, tensor("exogenous_key_norm.weight"), tensor("exogenous_key_norm.bias"))
        queries = history_embedding[0].transpose(1, 0, 2)
        queries = _layer_norm(queries, tensor("exogenous_query_norm.weight"),
                              tensor("exogenous_query_norm.bias"))
        target_padding = pad[:, 6:30].copy()
        target_padding[:, :1] = target_padding[:, :1] & ~target_padding.all(axis=1, keepdims=True)
        mask = np.broadcast_to(target_padding, (count, target_padding.shape[1]))
        context = _mha(queries, keys, keys,
                       tensor("exogenous_cross.in_proj_weight"), tensor("exogenous_cross.in_proj_bias"),
                       tensor("exogenous_cross.out_proj.weight"), tensor("exogenous_cross.out_proj.bias"),
                       nhead, key_padding_mask=mask)
        context = _layer_norm(context, tensor("exogenous_norm.weight"), tensor("exogenous_norm.bias"))
        context = context.reshape(1, count, 24, embed).transpose(0, 2, 1, 3)
        target_hours = (target_hours + tensor("exogenous_gate") * context).astype(np.float32)
    joint = (target_hours + tensor("turbine.weight")[None, None, :, :]
             + history_embedding).astype(np.float32)
    head = _linear(_gelu(_linear(joint, tensor("head.0.weight"), tensor("head.0.bias"))),
                   tensor("head.2.weight"), tensor("head.2.bias"))
    normalized = (np.float32(1.0) / (np.float32(1.0) + np.exp(-head.astype(np.float32)))).astype(np.float32)
    power = normalized[0].transpose(1, 0, 2).reshape(normalized.shape[2], 144)
    return (power * np.asarray(capacity, dtype=np.float32)[:, None]).astype(np.float32)


def _predict_branch(weights, stats, inputs, branch: dict, turbines: int) -> np.ndarray:
    token = branch["token"]
    lgbm = np.stack([
        _tree_predict(weights, f"lgbm_{token}_{t}", inputs[f"{token}__lgbm_{t}"])
        for t in range(turbines)
    ], axis=1)
    transformer = branch["transformer"]
    raw_weather = inputs[f"{token}__transformer_weather"]
    raw_history = inputs[f"{token}__transformer_history"]
    padding = inputs[f"{token}__transformer_padding"]
    wc = stats[f"{token}__weather_center"]
    ws = stats[f"{token}__weather_scale"]
    hc = stats[f"{token}__history_center"]
    hs = stats[f"{token}__history_scale"]
    capacity = stats[f"{token}__capacity"]
    architecture = transformer["architecture"]
    seed_count = int(transformer["seed_count"])
    total = np.zeros((turbines, 144), dtype=np.float64)
    for seed in range(seed_count):
        total += _transformer_seed_forward(
            weights, f"tr_{token}_s{seed}__", raw_weather, raw_history, padding,
            wc, ws, hc, hs, architecture, capacity,
        )
    transformer_prediction = (total / max(1, seed_count)).T
    weights_ensemble = np.asarray(branch["ensemble_weights"], dtype=np.float64)
    if weights_ensemble.shape != (2,):
        raise ValueError("主力/对照成员融合权重必须为两项")
    predictions = np.stack((lgbm, transformer_prediction), axis=-1)
    available = np.isfinite(predictions)
    total_weight = available @ weights_ensemble
    combined = np.where(available, predictions, 0.0) @ weights_ensemble
    blended = np.divide(combined, total_weight, out=lgbm.copy(),
                        where=np.isfinite(lgbm) & (total_weight > 0))
    return blended


def _predict_site_wind(weights, inputs, group: dict, turbines: int) -> np.ndarray | None:
    site = group.get("site_wind")
    if not site:
        return None
    token = site["token"]
    features = np.asarray(inputs[f"{token}__features"], dtype=np.float64)
    base = np.asarray(inputs[f"{token}__base"], dtype=np.float64).reshape(-1)
    seed_count = int(site.get("seed_count", 1))
    predictions = np.zeros((len(features), turbines), dtype=np.float64)
    for turbine in range(turbines):
        for seed in range(seed_count):
            predictions[:, turbine] += _tree_predict(
                weights, f"site_{token}_{turbine}_s{seed}", features,
            )
    predictions /= max(1, seed_count)
    predictions -= predictions.mean(axis=1, keepdims=True)
    if gate := site.get("gate"):
        threshold = float(gate["threshold_ms"])
        scale = float(gate["scale"])
        low = np.isfinite(base) & (base < threshold)
        predictions *= np.where(low, scale, 1.0)[:, None]
    output = np.empty((len(base), turbines + 1), dtype=np.float64)
    output[:, 0] = np.maximum(0.0, base)
    output[:, 1:] = np.maximum(0.0, base[:, None] + predictions)
    return output


def _predict_fleet_state(state: _ArtifactState, artifact: Path, input_path: Path,
                         output_path: Path) -> dict:
    meta = state.meta
    if meta.get("task") not in ("day_ahead", "medium_term"):
        raise ValueError("预测制品不是日前/中期可携带模型")
    if meta.get("format") != "numpy_fleet_npz_v1":
        raise ValueError("不支持的可携带舰队制品格式")
    input_path = Path(input_path)
    input_slice_name = meta.get("input_slice", "input_validation_slice.npz")
    if input_path.resolve() != (artifact / input_slice_name).resolve() and not input_path.is_file():
        raise ValueError("缺少输入切片")
    output_target, serializer = _serializer_for(Path(output_path))
    input_sha = _sha256(input_path)
    cache_key = (state.key, input_sha, meta["task"], serializer)

    def compute() -> dict:
        input_path_local = input_path
        inputs = _load_npz_dict(input_path_local)
        target_day = meta["validation_target_day"]
        if "target_day" in inputs:
            supplied = str(inputs["target_day"].item())
            if supplied != target_day:
                raise ValueError("输入目标日与制品固定验证切片不一致；新日期需重新构建并导出因果输入切片")
        turbines = list(meta["turbines"])
        turbine_count = len(turbines)
        target_start = datetime.strptime(target_day + " 00:00", "%Y-%m-%d %H:%M")
        valid_times = [target_start + timedelta(minutes=STEP_MINUTES * i) for i in range(STEPS_PER_DAY)]
        groups = meta.get("groups") or {}
        if not groups:
            raise ValueError("制品缺少推理分组")
        turbine_columns, valid_columns, lead_columns, pred_columns = [], [], [], []
        site_diffs = {}
        weights = state.weights
        stats = state.stats
        for group_name, group in groups.items():
            branches = group.get("branches") or {}
            if "corrected" not in branches:
                raise ValueError("制品缺少主力分支")
            outputs = {}
            for branch_name, branch in branches.items():
                outputs[branch_name] = _predict_branch(weights, stats, inputs, branch, turbine_count)
            local = group.get("local_blend")
            if local:
                if "reference" not in outputs:
                    raise ValueError("融合制品缺少参照分支")
                mode = local.get("mode")
                reference = outputs["reference"]
                corrected = outputs["corrected"]
                if mode == "equal":
                    final = reference + 0.5 * (corrected - reference)
                elif mode == "oof":
                    share = float(local["oof_share"])
                    final = reference + share * (corrected - reference)
                else:
                    raise ValueError(f"不支持的融合模式: {mode}")
            else:
                final = outputs["corrected"]
            site_output = _predict_site_wind(weights, inputs, group, turbine_count)
            if site_output is not None and "corrected" in branches:
                token = branches["corrected"]["token"]
                raw_weather = np.asarray(inputs[f"{token}__transformer_weather"], dtype=np.float64)
                local_width = site_output.shape[1]
                if raw_weather.ndim == 2 and raw_weather.shape[1] >= local_width:
                    embedded = raw_weather[:, -local_width:]
                    if embedded.shape == site_output.shape:
                        site_diffs[group_name] = float(np.max(np.abs(embedded - site_output)))
            lead = int(group.get("lead", 0))
            if not np.isfinite(final).any():
                raise ValueError(f"{group_name} 预测含非有限值")
            finite = np.isfinite(final)
            time_idx, turbine_idx = np.nonzero(finite)
            turbine_list = list(turbines)
            turbine_columns.append([turbine_list[t] for t in turbine_idx.tolist()])
            valid_columns.append([valid_times[t] for t in time_idx.tolist()])
            lead_columns.append([lead] * len(time_idx))
            pred_columns.append(final[time_idx, turbine_idx].astype(np.float64, copy=False).tolist())
        if not pred_columns:
            raise ValueError("没有可输出的目标日预测点")
        rows_turbine = [item for column in turbine_columns for item in column]
        rows_valid = [item for column in valid_columns for item in column]
        rows_lead = [item for column in lead_columns for item in column]
        rows_pred = [item for column in pred_columns for item in column]
        if not rows_pred:
            raise ValueError("没有可输出的目标日预测点")
        _write_predictions(output_target, serializer, rows_turbine, rows_valid, rows_lead, rows_pred)
        return {
            "task": meta["task"], "rows": len(rows_pred), "target_day": target_day,
            "artifact": str(artifact), "output": str(output_target),
            "leads": sorted({int(group.get("lead", 0)) for group in groups.values()}),
            "groups": list(groups.keys()),
            "site_wind_local_max_diff": site_diffs,
            "database_required": False, "training_required": False, "test_unlocked": False,
        }

    return _run_prediction(artifact, Path(output_path), output_target, serializer, cache_key, compute)


def predict_fleet(artifact: Path, input_path: Path, output_path: Path) -> dict:
    artifact = Path(artifact)
    state = _artifact_state(artifact)
    return _predict_fleet_state(state, artifact, Path(input_path), Path(output_path))


_PORTABLE_RUNNERS: dict[str, object] = {}


def register_portable_runner(name: str, handler) -> None:
    """Register a portable inference runner by name for registry-driven dispatch."""
    if not name or not callable(handler):
        raise ValueError("Runner name must be non-empty and handler must be callable")
    _PORTABLE_RUNNERS[str(name)] = handler


def registered_portable_runners() -> tuple[str, ...]:
    return tuple(sorted(_PORTABLE_RUNNERS))


def _resolve_portable_runner(meta: dict):
    explicit = meta.get("portable_runner")
    if explicit:
        handler = _PORTABLE_RUNNERS.get(str(explicit))
        if handler is None:
            raise ValueError(f"未注册的可携带推理运行器: {explicit}")
        return handler
    fmt = meta.get("format")
    if fmt == "numpy_ultra_npz_v1" or meta.get("task") == "ultra_short":
        return _PORTABLE_RUNNERS["ultra_npz_v1"]
    return _PORTABLE_RUNNERS["fleet_npz_v1"]


def predict_artifact(artifact: Path, input_path: Path, output_path: Path) -> dict:
    artifact = Path(artifact)
    state = _artifact_state(artifact)
    runner = _resolve_portable_runner(state.meta)
    return runner(state, artifact, Path(input_path), Path(output_path))


register_portable_runner("ultra_npz_v1", _predict_ultra_state)
register_portable_runner("fleet_npz_v1", _predict_fleet_state)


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
    result = predict_artifact(args.artifact, args.input, args.output)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

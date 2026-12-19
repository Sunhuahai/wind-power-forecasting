"""Export train-window-fitted champion weights, transforms, and a causal input slice."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
from dataclasses import replace
from datetime import date, datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from windpower.data.scada_grid import STEP_MINUTES, STEPS_PER_DAY
from windpower.fleet import experiment
from windpower.fleet.data import training_capacity_kw
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.experiment_products import ULTRA_LEADS
from windpower.fleet import experiment as experiment_module
from windpower.fleet import experiment_training as et
from windpower.fleet import models
from windpower.fleet import site_wind as site_wind_module
from windpower.fleet.data import GFS_CONTEXT_HOURS
from windpower.fleet.experiment_products import MEDIUM_LEADS
from windpower.fleet.experiment_training import FitWindow
from windpower.fleet.models import _masked_standardizer
from windpower.fleet.ultra_joint import (
    PHYSICAL_LAGS, _joint_examples, _joint_window, issue_physical_history,
)

ROOT = Path(__file__).resolve().parents[1]


def _masked_stats(training: np.ndarray, axes: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(training)
    counts = np.maximum(finite.sum(axis=axes, keepdims=True), 1)
    center = np.where(finite, training, 0.0).sum(axis=axes, keepdims=True) / counts
    variance = np.where(finite, (training - center) ** 2, 0.0).sum(axis=axes, keepdims=True) / counts
    scale = np.where(variance > 1e-12, np.sqrt(variance), 1.0)
    return center, scale


def export_ultra(target: date, output: Path) -> dict:
    config_path = ROOT / "configs/experiments/v7_us_01_ifs_spatial_3x3_rolling.json"
    cfg = parse_experiment_config(config_path.read_bytes())
    config = cfg.document
    start = cfg.windows.train_start
    left = datetime.combine(start, datetime.min.time())
    right = datetime.combine(target + timedelta(days=1), datetime.min.time())
    power, grid, _ = experiment._load_power(config["data"], left, right, False)
    weather, weather_hash, options, audit = experiment._load_ultra_inputs(cfg, grid, left, right)
    physical = options["physical"]
    horizons = np.asarray(ULTRA_LEADS) // STEP_MINUTES
    lags = list(config["product"]["lags"])
    stride = int(config["product"]["training_issue_stride"])
    train_days = (cfg.windows.train_end_exclusive - start).days
    train_stop = train_days * STEPS_PER_DAY
    target_start = (target - start).days * STEPS_PER_DAY
    target_stop = (target + timedelta(days=1) - start).days * STEPS_PER_DAY
    window = FitWindow(slice(0, train_stop), None, slice(target_start, target_stop))
    required_lags = (*lags, *(PHYSICAL_LAGS[name][-1] for name in physical if name != "gfs_reference" and name != "ifs_reference"))
    train, labels, target_days = _joint_examples(power, window.training, horizons, required_lags, stride)
    if not len(train):
        raise ValueError("No eligible training issues for ultra-short export")
    wind_center, wind_scale = _masked_stats(weather[train], (0, 1))
    history_train = issue_physical_history(physical, train)
    phys_center, phys_scale = _masked_stats(history_train, (0, 1))
    capacity = np.array([training_capacity_kw(series) for series in power[window.training].T])
    fleet_capacity = training_capacity_kw(power[window.training].sum(axis=1))

    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "model.pt"
    weights_npz = output / "weights.npz"
    arch_path = output / "_architecture.json"
    os.environ["WINDPOWER_EXPORT_MODEL_PATH"] = str(model_path)
    issues, latest, predictions, record = _joint_window(
        cfg, power, weather, window, horizons, physical=physical,
    )
    os.environ.pop("WINDPOWER_EXPORT_MODEL_PATH", None)
    if not model_path.is_file():
        raise RuntimeError("Worker did not write model.pt")
    import subprocess, sys
    torch_python = os.environ.get("WINDPOWER_TORCH_PYTHON")
    if not torch_python:
        candidate = ROOT / ".venv-torch/bin/python"
        torch_python = str(candidate) if candidate.is_file() else sys.executable
    convert = (
        "import json, numpy as np, sys, torch;"
        "d=torch.load(sys.argv[1],map_location='cpu',weights_only=True);"
        "np.savez(sys.argv[2], **{k:v.detach().cpu().numpy() for k,v in d['state_dict'].items()});"
        "open(sys.argv[3],'w').write(json.dumps(d['architecture']))"
    )
    subprocess.run([torch_python, "-c", convert, str(model_path), str(weights_npz), str(arch_path)], check=True)
    architecture = json.loads(arch_path.read_text())
    arch_path.unlink()
    model_path.unlink()

    # Save only normalizers/transform states, no training raw history or labels.
    np.savez(
        output / "stats.npz",
        wind_center=wind_center, wind_scale=wind_scale,
        physical_center=phys_center, physical_scale=phys_scale,
        capacity=capacity, fleet_capacity=np.asarray([fleet_capacity]),
    )
    infer_start = int(max(max(lags), window.prediction.start - horizons[-1]))
    infer_stop = int(window.prediction.stop)
    hist_start = infer_start - int(max(required_lags))
    hist_stop = infer_stop
    times = [datetime.combine(start, datetime.min.time()) + timedelta(minutes=STEP_MINUTES * i)
             for i in range(hist_start, hist_stop)]
    issue_times = [datetime.combine(start, datetime.min.time()) + timedelta(minutes=STEP_MINUTES * i)
                   for i in range(infer_start, infer_stop)]
    input_path = output / "input_validation_slice.npz"
    np.savez_compressed(
        input_path,
        time=np.asarray([t.strftime("%Y-%m-%d %H:%M") for t in times]),
        issue_time=np.asarray([t.strftime("%Y-%m-%d %H:%M") for t in issue_times]),
        power=power[hist_start:hist_stop].astype(np.float64),
        nacelle=physical["nacelle"][hist_start:hist_stop].astype(np.float64),
        gfs_reference=physical["gfs_reference"][hist_start:hist_stop].astype(np.float64),
        ifs_reference=physical["ifs_reference"][hist_start:hist_stop].astype(np.float64),
        weather=weather[infer_start:infer_stop].astype(np.float64),
    )
    metadata = {
        "artifact_version": 1,
        "task": "ultra_short",
        "experiment_id": config["experiment_id"],
        "display_name": "空间风场网络",
        "train_start": start.isoformat(),
        "train_end_exclusive": cfg.windows.train_end_exclusive.isoformat(),
        "validation_target_day": target.isoformat(),
        "lags": lags,
        "horizons": horizons.tolist(),
        "leads_minutes": list(ULTRA_LEADS),
        "alpha": config["product"]["lead_blend"]["frozen_alpha"],
        "weather_hash": weather_hash,
        "timezone": "Asia/Shanghai",
        "step_minutes": STEP_MINUTES,
        "turbines": config["data"]["turbines"],  # internal ids only; UI masks in demo mode
        "input_schema": {
            "time": "continuous 10-minute Beijing timestamps",
            "power": "MW or kW? same unit as training SCADA (kW), causal lags only",
            "nacelle": "kW-grid nacelle wind m/s history",
            "gfs_reference": "issue-time GFS rolling reference wind m/s",
            "ifs_reference": "issue-time IFS reference wind m/s",
            "weather": "issue-time rolling weather feature slice (GFS+IFS, already validated schema)",
        },
        "feature_units": "power/nacelle/reference exactly as registered training loader; model outputs kW",
        "weights_file": "weights.npz",
        "stats_file": "stats.npz",
        "input_slice": "input_validation_slice.npz",
        "architecture": architecture,
        "format": "numpy_npz_allow_pickle_false",
        "test_unlocked": False,
        "training_issues": int(len(train)),
        "training_record": record,
        "portable_runtime": "windpower.fleet.champion_portable",
        "portable_runtime_requirements": "numpy+polars/csv only; no database, no torch, no training",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    import hashlib
    digests = {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
               for name in ("metadata.json", "stats.npz", "weights.npz", "input_validation_slice.npz")}
    (output / "manifest.json").write_text(json.dumps({
        "origin": "WindDesk internal training export", "trusted": True,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "task": "ultra_short", "experiment_id": config["experiment_id"],
        "test_unlocked": False, "sha256": digests,
        "format": "numpy_npz_allow_pickle_false",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata



# ---------------------------------------------------------------------------
# Train-only portable export for V38 day-ahead and V33 medium-term
# ---------------------------------------------------------------------------

def _flatten_lgbm(booster) -> dict[str, np.ndarray]:
    model = booster.dump_model()
    missing_map = {"NaN": 0, "Zero": 1, "None": 2}
    feat, thr, left, right, default, value, missing, roots = [], [], [], [], [], [], [], []
    for tree in model["tree_info"]:
        root_index = len(feat)
        roots.append(root_index)

        def add(node):
            index = len(feat)
            if "split_index" not in node:
                feat.append(-1)
                thr.append(0.0)
                left.append(-1)
                right.append(-1)
                default.append(False)
                value.append(float(node["leaf_value"]))
                missing.append(2)
                return index
            feat.append(int(node["split_feature"]))
            thr.append(float(node["threshold"]))
            left.append(-1)
            right.append(-1)
            default.append(bool(node.get("default_left", False)))
            value.append(0.0)
            missing.append(missing_map.get(str(node.get("missing_type", "None")), 2))
            l_idx = add(node["left_child"])
            r_idx = add(node["right_child"])
            left[index] = l_idx
            right[index] = r_idx
            return index

        added = add(tree["tree_structure"])
        if added != root_index:
            raise ValueError("LightGBM tree flatten root mismatch")
    return {
        "feat": np.asarray(feat, dtype=np.int32),
        "thr": np.asarray(thr, dtype=np.float64),
        "left": np.asarray(left, dtype=np.int32),
        "right": np.asarray(right, dtype=np.int32),
        "default": np.asarray(default, dtype=bool),
        "value": np.asarray(value, dtype=np.float64),
        "missing": np.asarray(missing, dtype=np.int8),
        "roots": np.asarray(roots, dtype=np.int32),
    }


def _tree_predict_local(arrays: dict[str, np.ndarray], prefix: str, features: np.ndarray) -> np.ndarray:
    from windpower.fleet import champion_portable as portable
    view = {f"{prefix}__{name}": array for name, array in arrays.items()}
    return portable._tree_predict(view, prefix, features)


def _convert_transformer_states(path: Path, output: Path, torch_python: str) -> None:
    code = (
        "import json, sys, torch, numpy as np;"
        "payload=torch.load(sys.argv[1], map_location='cpu', weights_only=True);"
        "states=payload['state_dicts'];"
        "out={};"
        "names=sorted(states[0].keys());"
        "[out.__setitem__(f's{i}__{name.replace(chr(46), chr(95)*2)}', "
        "states[i][name].detach().cpu().numpy().astype(np.float32)) for i in range(len(states)) for name in names];"
        "np.savez_compressed(sys.argv[2], **out);"
        "open(sys.argv[3], 'w').write(json.dumps(names))"
    )
    names_path = output.with_suffix(".names.json")
    subprocess.run([torch_python, "-c", code, str(path), str(output), str(names_path)], check=True)


@contextmanager
def _capture_training(ctx: dict, cfg, target: date, target_schedule, weights_by_branch,
                      early_stop_by_branch, torch_python: str):
    target_start = (target - cfg.windows.train_start).days * STEPS_PER_DAY
    target_stop = target_start + STEPS_PER_DAY
    target_day_index = (target - cfg.windows.train_start).days
    turbines = cfg.document["data"]["turbines"]
    turbine_count = len(turbines)
    originals = {
        "fit_ensemble": et._fit_ensemble,
        "fit_day_ahead": et.fit_day_ahead,
        "day_ahead_panel": et._day_ahead_panel,
        "fit_turbine_window": et._fit_turbine_window,
        "predict_panel": et._predict_panel,
        "fit_predict": models.DayTransformerModel.fit_predict,
        "fit_site_wind": experiment_module.fit_site_wind,
        "LGBMRegressor": site_wind_module.LGBMRegressor,
    }

    def fit_ensemble_wrapper(config, *args, **kwargs):
        branch_index = ctx["branch_counter"]
        ctx["branch_counter"] += 1
        branch = "corrected" if branch_index == 0 else "reference"
        if branch not in weights_by_branch:
            raise ValueError(f"未注册融合分支权重: {branch}")
        ctx["branch"] = branch
        document = copy.deepcopy(config.document)
        document["model"]["ensemble"]["fixed_weights"] = list(weights_by_branch[branch])
        document["model"]["ensemble"]["weight_source"] = "train_only_manifest_ensemble"
        return originals["fit_ensemble"](replace(config, document=document), *args, **kwargs)

    def fit_day_ahead_wrapper(config, *args, **kwargs):
        model_type = config.document["model"]["type"]
        if "ensemble" in config.document["model"]:
            return originals["fit_day_ahead"](config, *args, **kwargs)
        old_member, old_capture = ctx["member"], ctx["capture"]
        ctx["member"] = model_type
        schedule = args[2] if len(args) > 2 else kwargs.get("schedule")
        ctx["capture"] = schedule == target_schedule
        if ctx["capture"]:
            ctx["panel_counter"] = 0
            ctx["panels"] = {}
        try:
            return originals["fit_day_ahead"](config, *args, **kwargs)
        finally:
            ctx["member"], ctx["capture"] = old_member, old_capture

    def day_ahead_panel_wrapper(*args, **kwargs):
        panel = originals["day_ahead_panel"](*args, **kwargs)
        if ctx["capture"] and ctx["member"] == "lightgbm":
            index = ctx["panel_counter"] % turbine_count
            ctx["panel_counter"] += 1
            ctx["panels"][id(panel)] = index
        return panel

    def fit_turbine_window_wrapper(settings, panel, window, profile, **kwargs):
        model, size, prof = originals["fit_turbine_window"](settings, panel, window, profile, **kwargs)
        if ctx["capture"] and ctx["member"] == "lightgbm":
            model._export_tag = {"branch": ctx["branch"],
                                 "turbine": ctx["panels"].get(id(panel))}
        return model, size, prof

    def predict_panel_wrapper(model, panel, period, identity, output, *, scale_kw=1.0, bounds_kw=None):
        result = originals["predict_panel"](model, panel, period, identity, output,
                                            scale_kw=scale_kw, bounds_kw=bounds_kw)
        tag = getattr(model, "_export_tag", None)
        if tag and ctx["capture"] and ctx["member"] == "lightgbm":
            eligible = period.start + np.flatnonzero(panel.eligible[period])
            selected = eligible[(eligible >= target_start) & (eligible < target_stop)]
            if len(selected):
                if tag["turbine"] is None:
                    raise ValueError("无法定位 LightGBM 预测机组")
                if hasattr(model, "classifier_booster_") and model.classifier_booster_ is not None:
                    raise ValueError("便携导出尚未支持带 hurdle 分类器的 LightGBM")
                ctx["lgbm"][(tag["branch"], int(tag["turbine"]))] = {
                    "features": panel.at(selected, identity).copy(),
                    "prediction": output[selected].copy(),
                    "booster": model.booster_,
                }
        return result

    def fit_predict_wrapper(self, weather, padding, history, power, refit, prediction, *,
                            selection, inner, early_stop=None, memory=None, bypass=None):
        if ctx["capture"] and ctx["member"] == "day_transformer" and target_day_index in prediction:
            branch = ctx["branch"]
            if branch in ctx["transformer"]:
                raise ValueError(f"Transformer 目标分支被重复捕获: {branch}")
            if early_stop is None and early_stop_by_branch.get(branch) is not None:
                early_stop = early_stop_by_branch[branch]
            path = Path(ctx["tmp_dir"]) / f"transformer_{ctx['group_token']}_{branch}.pt"
            old_env = os.environ.get("WINDPOWER_EXPORT_TRANSFORMER_PATH")
            os.environ["WINDPOWER_EXPORT_TRANSFORMER_PATH"] = str(path)
            try:
                estimates, runtime = originals["fit_predict"](
                    self, weather, padding, history, power, refit, prediction,
                    selection=selection, inner=inner, early_stop=early_stop,
                    memory=memory, bypass=bypass,
                )
            finally:
                if old_env is None:
                    os.environ.pop("WINDPOWER_EXPORT_TRANSFORMER_PATH", None)
                else:
                    os.environ["WINDPOWER_EXPORT_TRANSFORMER_PATH"] = old_env
            position = int(np.where(prediction == target_day_index)[0][0])
            train_weather = weather[refit.days]
            train_history = history[refit.days]
            weather_center, weather_scale = _masked_stats(train_weather, (0, 1))
            history_center, history_scale = _masked_stats(train_history, (0, 1, 3))
            ctx["transformer"][branch] = {
                "path": path,
                "raw_weather": weather[target_day_index].copy(),
                "raw_history": history[target_day_index].copy(),
                "padding": padding[target_day_index].copy(),
                "weather_center": np.asarray(weather_center).reshape(-1).copy(),
                "weather_scale": np.asarray(weather_scale).reshape(-1).copy(),
                "history_center": np.asarray(history_center).reshape(-1).copy(),
                "history_scale": np.asarray(history_scale).reshape(-1).copy(),
                "capacity": np.asarray(refit.capacity, dtype=np.float64).copy(),
                "settings": copy.deepcopy(dict(self.settings)),
                "runtime": runtime,
                "original_prediction": estimates[position].copy(),
            }
            return estimates, runtime
        return originals["fit_predict"](
            self, weather, padding, history, power, refit, prediction,
            selection=selection, inner=inner, early_stop=early_stop,
            memory=memory, bypass=bypass,
        )

    class Recorder(originals["LGBMRegressor"]):
        def fit(self, X, y, **kwargs):
            result = super().fit(X, y, **kwargs)
            ctx["site_models"].append(self.booster_)
            return result

    def fit_site_wind_wrapper(ifs, analogue, nacelle, windows, settings, *, wind_grid=None,
                              power=None, issue_days_before=1):
        ctx["site_models"] = []
        output, records = originals["fit_site_wind"](
            ifs, analogue, nacelle, windows, settings, wind_grid=wind_grid,
            power=power, issue_days_before=issue_days_before,
        )
        day_index = (target - cfg.windows.train_start).days
        phase = np.asarray(GFS_CONTEXT_HOURS) * (2.0 * np.pi / 24.0)
        clock = np.broadcast_to(np.stack((np.sin(phase), np.cos(phase)), axis=1),
                                (len(ifs), len(phase), 2))
        features = np.concatenate((ifs, analogue, clock), axis=-1)
        fold_index = next(
            index for index, window in enumerate(windows)
            if window.prediction.start <= target_start < window.prediction.stop
        )
        params = settings["params"]
        seeds = params.get("deviation_seeds", [params["random_state"]])
        if not params.get("deviation_only", False) or params.get("per_turbine_deviation", False):
            raise ValueError("当前便携导出仅支持 registered deviation_only site wind 模型")
        ctx["site"] = {
            "features": features[day_index].copy(),
            "base": np.asarray(analogue[day_index, :, 0]).copy(),
            "output": output[day_index].copy(),
            "settings": copy.deepcopy(dict(settings)),
            "windows": windows,
            "fold_index": fold_index,
            "fold_count": len(windows),
            "seeds_count": len(seeds),
            "issue_days_before": issue_days_before,
        }
        return output, records

    et._fit_ensemble = fit_ensemble_wrapper
    et.fit_day_ahead = fit_day_ahead_wrapper
    et._day_ahead_panel = day_ahead_panel_wrapper
    et._fit_turbine_window = fit_turbine_window_wrapper
    et._predict_panel = predict_panel_wrapper
    models.DayTransformerModel.fit_predict = fit_predict_wrapper
    experiment_module.fit_site_wind = fit_site_wind_wrapper
    site_wind_module.LGBMRegressor = Recorder
    try:
        yield
    finally:
        et._fit_ensemble = originals["fit_ensemble"]
        et.fit_day_ahead = originals["fit_day_ahead"]
        et._day_ahead_panel = originals["day_ahead_panel"]
        et._fit_turbine_window = originals["fit_turbine_window"]
        et._predict_panel = originals["predict_panel"]
        models.DayTransformerModel.fit_predict = originals["fit_predict"]
        experiment_module.fit_site_wind = originals["fit_site_wind"]
        site_wind_module.LGBMRegressor = originals["LGBMRegressor"]


def _new_capture(tmp_dir: Path, group_token: str) -> dict:
    return {
        "branch": None, "branch_counter": 0, "member": None, "capture": False,
        "panels": {}, "panel_counter": 0, "lgbm": {}, "transformer": {},
        "site": None, "site_models": [], "tmp_dir": str(tmp_dir), "group_token": group_token,
    }


def _manifest_ensemble_state(manifest: dict, task: str, lead: int | None = None):
    if task == "day_ahead":
        fit = manifest["fits"][0]
        ec = fit["ensemble_calibration"]
        weights = {"corrected": list(ec["weights"])}
        early = {"corrected": ec["member_final_fits"]["1"][0]["sequence_runtime"]["seeds"]}
        # For expanding schedules use the exact window record when available.
        target_window = 6
        if len(ec["member_final_fits"]["1"]) > target_window:
            early["corrected"] = ec["member_final_fits"]["1"][target_window]["sequence_runtime"]["seeds"]
        local = fit.get("local_wind_blend") or {}
        if local:
            reference_fits = local["reference_fits"][0]
            ref_ec = reference_fits["ensemble_calibration"]
            weights["reference"] = list(ref_ec["weights"])
            early["reference"] = ref_ec["member_final_fits"]["1"][target_window]["sequence_runtime"]["seeds"]
        return weights, early
    fit = manifest["fits"][str(lead)][0]
    ec = fit["ensemble_calibration"]
    weights = {"corrected": list(ec["weights"])}
    early = {"corrected": ec["member_final_fits"]["1"][0]["sequence_runtime"]["seeds"]}
    local = fit.get("local_wind_blend") or {}
    if local:
        ref_ec = local["reference_fits"][0]["ensemble_calibration"]
        weights["reference"] = list(ref_ec["weights"])
        early["reference"] = ref_ec["member_final_fits"]["1"][0]["sequence_runtime"]["seeds"]
    return weights, early


def _capture_day_ahead_lead(cfg, target: date, torch_python: str, tmp_dir: Path):
    exp_id = cfg.document["experiment_id"]
    manifest = json.loads((ROOT / "runs" / exp_id / "manifest.json").read_text(encoding="utf-8"))
    weights, early = _manifest_ensemble_state(manifest, "day_ahead")
    start, read_end = cfg.windows.train_start, cfg.windows.validation_end_exclusive
    target_start = (target - start).days * STEPS_PER_DAY
    full_schedule = et.RETRAIN_SCHEDULES[cfg.document["retrain_mode"]](cfg, read_end)
    target_windows = [w for w in full_schedule if w.prediction.start <= target_start < w.prediction.stop]
    if len(target_windows) != 1:
        raise ValueError("目标验证日未落在唯一定期重训窗口")
    schedule = (replace(target_windows[0], prediction=slice(target_start, target_start + STEPS_PER_DAY)),)
    ctx = _new_capture(tmp_dir, "d1")
    with _capture_training(ctx, cfg, target, schedule, weights, early, torch_python):
        data = cfg.document["data"]
        left = datetime.combine(start, datetime.min.time())
        right = datetime.combine(read_end, datetime.min.time())
        site_windows = et.site_wind_schedule(cfg, full_schedule)
        (power, weather, weather_hash, online, context, spatial, ensemble_weather, audit,
         observed_wind) = experiment_module._load_day_ahead(
            data, left, right, use_online=False, use_context=True,
            site_windows=site_windows, use_observed_wind=False, gfs_upwind_lag=True,
        )
        upwind_features = audit.pop("_gfs_upwind_lag_features", None)
        experiment_module._shape_guard(power, weather, cfg, (read_end - start).days)
        ctx["branch_counter"] = 0
        forecast = et.fit_day_ahead(
            cfg, power, weather, schedule, online=online, observed_wind=observed_wind,
            sequence_weather=context, spatial_weather=spatial, ifs_weather=ensemble_weather,
            upwind_lag_features=upwind_features,
        )
    return {
        "group_token": "d1", "lead": 0, "ctx": ctx, "forecast": forecast,
        "weights_by_branch": weights, "config": copy.deepcopy(cfg.document),
        "manifest_sha256": hashlib.sha256((ROOT / "runs" / exp_id / "manifest.json").read_bytes()).hexdigest(),
    }


def _capture_medium_lead(cfg, target: date, lead: int, torch_python: str, tmp_dir: Path):
    exp_id = cfg.document["experiment_id"]
    manifest = json.loads((ROOT / "runs" / exp_id / "manifest.json").read_text(encoding="utf-8"))
    weights, early = _manifest_ensemble_state(manifest, "medium_term", lead)
    start, read_end = cfg.windows.train_start, cfg.windows.validation_end_exclusive
    target_start = (target - start).days * STEPS_PER_DAY
    full_schedule = et.RETRAIN_SCHEDULES[cfg.document["retrain_mode"]](
        cfg, read_end, additional_gap_days=lead - 1,
    )
    target_windows = [w for w in full_schedule if w.prediction.start <= target_start < w.prediction.stop]
    if len(target_windows) != 1:
        raise ValueError("中期目标日未落在唯一静态训练窗口")
    schedule = (replace(target_windows[0], prediction=slice(target_start, target_start + STEPS_PER_DAY)),)
    group_token = f"l{lead}"
    ctx = _new_capture(tmp_dir, group_token)
    with _capture_training(ctx, cfg, target, schedule, weights, early, torch_python):
        data = cfg.document["data"]
        gfs = data["gfs"]
        ifs = data.get("ifs_ens")
        start_date = cfg.windows.train_start
        left = datetime.combine(start_date, datetime.min.time())
        right = datetime.combine(read_end, datetime.min.time())
        read_days = (read_end - start_date).days
        power, grid, online = experiment_module._load_power(data, left, right, False)
        experiment_module._shape_guard(power, None, cfg, read_days)
        weather, digest = experiment_module.load_medium_gfs(
            gfs["snapshot"], grid, left, right, cycle=gfs["cycle_utc"], lead_day=lead,
            variables=gfs["variables"], allow_missing=gfs["allow_missing"],
        )
        experiment_module._shape_guard(power, weather, cfg, read_days)
        context = None
        if True:  # V33 config registers day_transformer members, so context is used
            context, context_hash = experiment_module.load_gfs_day_context(
                gfs["snapshot"], grid, start_date, read_end, cycle=gfs["cycle_utc"],
                dual_cycle=gfs.get("dual_cycle", False), lead_day=lead,
            )
            digest = hashlib.sha256((digest + context_hash).encode()).hexdigest()
        spatial, digest = experiment_module._transformer_context(
            gfs, grid, start_date, read_end, lead, digest,
        )
        ensemble_weather, digest, audit = experiment_module._ensemble_context(
            data, grid, start_date, read_end, lead, digest, gfs_context=context,
        )
        if (ensemble_weather is not None and ifs and ifs.get("local_wind_correction", False)
                and lead in ifs["context_leads"]):
            site_windows = et.site_wind_schedule(cfg, full_schedule, issue_days_before=lead)
            ensemble_weather, digest, local_audit = experiment_module._local_wind_correction(
                data, grid, ensemble_weather, power, left, right, lead, site_windows, digest,
            )
        ctx["branch_counter"] = 0
        forecast = et.fit_day_ahead(
            cfg, power, weather, schedule, online=online, issue_days_before=lead,
            sequence_weather=context, spatial_weather=spatial, ifs_weather=ensemble_weather,
        )
    return {
        "group_token": group_token, "lead": int(lead), "ctx": ctx, "forecast": forecast,
        "weights_by_branch": weights, "config": copy.deepcopy(cfg.document),
        "manifest_sha256": hashlib.sha256((ROOT / "runs" / exp_id / "manifest.json").read_bytes()).hexdigest(),
    }


def _collect_group(capture: dict, target: date, torch_python: str, turbines_count: int) -> dict:
    ctx = capture["ctx"]
    group_token = capture["group_token"]
    branches = {}
    for branch in ("corrected", "reference"):
        if (branch, 0) not in ctx["lgbm"]:
            continue
        if branch not in capture["weights_by_branch"]:
            raise ValueError(f"缺少分支融合权重: {branch}")
        if branch not in ctx["transformer"]:
            raise ValueError(f"缺少 Transformer 捕获: {branch}")
        token = group_token if branch == "corrected" else f"{group_token}_ref"
        lgbm_models = {}
        for turbine in range(turbines_count):
            entry = ctx["lgbm"].get((branch, turbine))
            if entry is None:
                raise ValueError(f"{branch} 缺少机组 {turbine} 的 LightGBM 捕获")
            lgbm_models[turbine] = entry
        branches[branch] = {
            "token": token,
            "weights": [float(v) for v in capture["weights_by_branch"][branch]],
            "lgbm": lgbm_models,
            "transformer": ctx["transformer"][branch],
        }
    if "corrected" not in branches:
        raise ValueError("未捕获主力分支")
    site = ctx.get("site")
    if site is not None:
        turbine_count = turbines_count
        seed_count = int(site["seeds_count"])
        fold_index = int(site["fold_index"])
        start = fold_index * turbine_count * seed_count
        stop = start + turbine_count * seed_count
        site["models_for_fold"] = ctx["site_models"][start:stop]
        if len(site["models_for_fold"]) != turbine_count * seed_count:
            raise ValueError("site wind 捕获模型数量不匹配")
    return {
        "group_token": group_token,
        "lead": capture["lead"],
        "branches": branches,
        "site": site,
        "config": capture["config"],
        "manifest_sha256": capture["manifest_sha256"],
    }


def _write_fleet_artifact(output: Path, task: str, target: date, turbines: list[str],
                          groups: list[dict], torch_python: str) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    weights: dict[str, np.ndarray] = {}
    stats: dict[str, np.ndarray] = {}
    inputs: dict[str, np.ndarray] = {}
    metadata_groups = {}
    validation_records = {}
    for group in groups:
        group_token = group["group_token"]
        lead = int(group["lead"])
        branches_meta = {}
        for branch_name, branch in group["branches"].items():
            token = branch["token"]
            transformer = branch["transformer"]
            raw_weather = np.asarray(transformer["raw_weather"])
            raw_history = np.asarray(transformer["raw_history"])
            padding = np.asarray(transformer["padding"], dtype=bool)
            turbine_count = len(turbines)
            if raw_weather.shape[0] != 36 or raw_history.shape != (24, turbine_count, 6):
                raise ValueError("Transformer 输入切片形状不匹配")
            if padding.shape != (36,):
                raise ValueError("Transformer padding 形状不匹配")
            # LightGBM trees and target features.
            for turbine in range(turbine_count):
                entry = branch["lgbm"][turbine]
                features = np.asarray(entry["features"], dtype=np.float64)
                if features.shape[0] != STEPS_PER_DAY:
                    raise ValueError("LightGBM 目标行数必须为 144")
                prefix = f"lgbm_{token}_{turbine}"
                flattened = _flatten_lgbm(entry["booster"])
                for name, array in flattened.items():
                    weights[f"{prefix}__{name}"] = array
                tree_pred = _tree_predict_local(flattened, prefix, features)
                if not np.allclose(tree_pred, entry["prediction"], atol=1e-3, rtol=0):
                    diff = float(np.max(np.abs(tree_pred - entry["prediction"])))
                    raise ValueError(f"LightGBM 树展开数值不一致: {diff}")
                inputs[f"{token}__lgbm_{turbine}"] = features
            # Transformer state dicts converted through safe weights_only load.
            state_npz = Path(transformer["path"]).with_suffix(".npz")
            _convert_transformer_states(Path(transformer["path"]), state_npz, torch_python)
            names = json.loads(state_npz.with_suffix(".names.json").read_text(encoding="utf-8"))
            with np.load(state_npz, allow_pickle=False) as state_data:
                seed_names = sorted({key.split("__", 1)[0] for key in state_data.files})
                seed_count = len(seed_names)
                for name in names:
                    for seed_index in range(seed_count):
                        key = f"tr_{token}_s{seed_index}__{name.replace('.', '__')}"
                        source = f"s{seed_index}__{name.replace('.', '__')}"
                        weights[key] = np.asarray(state_data[source], dtype=np.float32)
            settings = transformer["settings"]
            architecture = {
                "d_model": int(settings["d_model"]), "nhead": int(settings["nhead"]),
                "num_layers": int(settings["num_layers"]),
                "dim_feedforward": int(settings["dim_feedforward"]),
                "exogenous_cross_attention": bool(settings.get("exogenous_cross_attention", False)),
                "turbines": turbine_count,
            }
            stats[f"{token}__weather_center"] = np.asarray(transformer["weather_center"], dtype=np.float64)
            stats[f"{token}__weather_scale"] = np.asarray(transformer["weather_scale"], dtype=np.float64)
            stats[f"{token}__history_center"] = np.asarray(transformer["history_center"], dtype=np.float64)
            stats[f"{token}__history_scale"] = np.asarray(transformer["history_scale"], dtype=np.float64)
            stats[f"{token}__capacity"] = np.asarray(transformer["capacity"], dtype=np.float64)
            inputs[f"{token}__transformer_weather"] = raw_weather.astype(np.float64)
            inputs[f"{token}__transformer_history"] = raw_history.astype(np.float64)
            inputs[f"{token}__transformer_padding"] = padding
            branches_meta[branch_name] = {
                "token": token,
                "ensemble_weights": branch["weights"],
                "ensemble_weight_source": "train_only_oof_manifest",
                "transformer": {
                    "architecture": architecture,
                    "seed_count": seed_count,
                    "seeds": [int(s["seed"]) if isinstance(s, dict) and "seed" in s else int(s)
                              for s in transformer["runtime"].get("seeds", [])],
                    "param_names": names,
                    "raw_weather_width": int(raw_weather.shape[1]),
                    "history_turbines": turbine_count,
                    "history_features": 6,
                    "weather_transform_axes": [0, 1],
                    "history_transform_axes": [0, 1, 3],
                },
            }
            validation_records[(group_token, branch_name)] = {
                "transformer_max_abs_diff_vs_torch_kw": None,
            }
        local_blend = None
        if "reference" in branches_meta:
            local_blend = {"mode": "equal", "share": 0.5}
        site = group.get("site")
        site_meta = None
        if site is not None:
            site_token = f"{group_token}_site"
            site_features = np.asarray(site["features"], dtype=np.float64)
            site_base = np.asarray(site["base"], dtype=np.float64)
            turbine_count = len(turbines)
            seed_count = int(site["seeds_count"])
            if len(site["models_for_fold"]) != turbine_count * seed_count:
                raise ValueError("site wind 模型数量不匹配")
            inputs[f"{site_token}__features"] = site_features
            inputs[f"{site_token}__base"] = site_base
            for turbine in range(turbine_count):
                for seed_index in range(seed_count):
                    index = turbine * seed_count + seed_index
                    booster = site["models_for_fold"][index]
                    flattened = _flatten_lgbm(booster)
                    prefix = f"site_{site_token}_{turbine}_s{seed_index}"
                    for name, array in flattened.items():
                        weights[f"{prefix}__{name}"] = array
                    tree_pred = _tree_predict_local(flattened, prefix, site_features)
                    if not np.allclose(tree_pred, booster.predict(site_features), atol=1e-6, rtol=0):
                        diff = float(np.max(np.abs(tree_pred - booster.predict(site_features))))
                        raise ValueError(f"site wind 树展开数值不一致: {diff}")
            params = site["settings"]["params"]
            site_meta = {
                "token": site_token,
                "model_kind": "deviation_only_lightgbm",
                "feature_width": int(site_features.shape[1]),
                "base_width": 1,
                "output_width": turbine_count + 1,
                "seed_count": seed_count,
                "target_fold_index": int(site["fold_index"]),
                "fold_count": int(site["fold_count"]),
                "gate": params.get("deviation_low_wind"),
                "params": {key: value for key, value in params.items()
                           if key in ("n_estimators", "num_leaves", "learning_rate",
                                      "min_child_samples", "random_state", "deviation_only")},
            }
        metadata_groups[group_token] = {
            "lead": lead,
            "token": group_token,
            "branches": branches_meta,
            "local_blend": local_blend,
            "site_wind": site_meta,
        }
    start = datetime.combine(target, datetime.min.time())
    valid_times = [(start + timedelta(minutes=STEP_MINUTES * i)).strftime("%Y-%m-%d %H:%M")
                   for i in range(STEPS_PER_DAY)]
    inputs["target_day"] = np.asarray(target.isoformat())
    inputs["valid_at"] = np.asarray(valid_times)
    np.savez_compressed(output / "weights.npz", **weights)
    np.savez_compressed(output / "stats.npz", **stats)
    np.savez_compressed(output / "input_validation_slice.npz", **inputs)
    metadata = {
        "artifact_version": 1,
        "task": task,
        "experiment_id": groups[0]["config"]["experiment_id"],
        "display_name": ("多源时序融合" if task == "day_ahead" else "分时效加权融合"),
        "format": "numpy_fleet_npz_v1",
        "train_start": groups[0]["config"]["data"]["windows"]["train_start"],
        "train_end_exclusive": groups[0]["config"]["data"]["windows"]["train_end_exclusive"],
        "validation_target_day": target.isoformat(),
        "turbines": list(turbines),
        "step_minutes": STEP_MINUTES,
        "steps_per_day": STEPS_PER_DAY,
        "timezone": "Asia/Shanghai",
        "weights_file": "weights.npz",
        "stats_file": "stats.npz",
        "input_slice": "input_validation_slice.npz",
        "groups": metadata_groups,
        "input_schema": {
            "target_day": "fixed validation target date",
            "valid_at": "144 consecutive Beijing ten-minute timestamps",
            "lgbm": "per-branch/per-turbine 144-row issued feature slice",
            "transformer": "per-branch raw issued 36h context and 24h causal history plus padding",
            "site_wind": "36h issued features and causal analogue base for deviation-only correction",
        },
        "fusion_state": "train-only OOF ensemble weights, member early-stopping seeds, local-wind blend",
        "manifest_sha256": {group["group_token"]: group["manifest_sha256"] for group in groups},
        "test_unlocked": False,
        "portable_runtime": "windpower.fleet.champion_portable",
        "portable_runtime_requirements": "numpy only; no database, no torch, no training",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    digests = {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
               for name in ("metadata.json", "stats.npz", "weights.npz", "input_validation_slice.npz")}
    (output / "manifest.json").write_text(json.dumps({
        "origin": "WindDesk internal training export", "trusted": True,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "task": task, "experiment_id": metadata["experiment_id"],
        "format": "numpy_fleet_npz_v1", "test_unlocked": False,
        "sha256": digests,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


def _validate_fleet_artifact(artifact: Path, task: str, target: date) -> dict:
    import polars as pl
    from windpower.fleet import champion_portable as portable
    exp_id = json.loads((artifact / "metadata.json").read_text(encoding="utf-8"))["experiment_id"]
    frozen_path = ROOT / "runs" / exp_id / "predictions.parquet"
    output_path = Path(tempfile.gettempdir()) / f"{artifact.name}_portable_predictions.parquet"
    summary = portable.predict_fleet(artifact, artifact / "input_validation_slice.npz", output_path)
    portable_frame = pl.read_parquet(output_path)
    frozen = pl.read_parquet(frozen_path).filter(
        (pl.col("split") == "validation") & (pl.col("valid_at").dt.date() == target)
    )
    if "lead" in frozen.columns:
        joined = frozen.join(portable_frame.select(["turbine", "valid_at", "lead", "prediction_kw"]),
                             on=["turbine", "valid_at", "lead"], how="inner", validate="1:1")
        by_lead = {}
        for lead in sorted(portable_frame["lead"].unique().to_list()):
            part = joined.filter(pl.col("lead") == lead)
            if part.height != frozen.filter(pl.col("lead") == lead).height:
                raise ValueError(f"可携带推理与冻结预测样本未对齐: lead={lead}")
            diff = part.select((pl.col("prediction_kw") - pl.col("prediction_kw_right")).abs().max()).item()
            by_lead[str(int(lead))] = {"samples": int(part.height), "max_abs_diff_kw": float(diff or 0.0)}
        full = joined.select((pl.col("prediction_kw") - pl.col("prediction_kw_right")).abs().max()).item()
    else:
        joined = frozen.join(portable_frame.select(["turbine", "valid_at", "prediction_kw"]),
                             on=["turbine", "valid_at"], how="inner", validate="1:1")
        if joined.height != frozen.height:
            raise ValueError("可携带推理与冻结预测样本未对齐")
        full = joined.select((pl.col("prediction_kw") - pl.col("prediction_kw_right")).abs().max()).item()
        by_lead = None
    report = {
        "task": task, "target_day": target.isoformat(), "samples": int(len(portable_frame)),
        "max_abs_diff_kw": float(full or 0.0), "frozen_samples": int(frozen.height),
        "database_required": False, "training_required": False, "test_unlocked": False,
        "mode": "portable_db_free", "leads": summary.get("leads"),
        "site_wind_local_max_diff": summary.get("site_wind_local_max_diff", {}),
    }
    if by_lead is not None:
        report["by_lead"] = by_lead
    (artifact / "validation_reference.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (artifact / "portable_predictions.parquet").write_bytes(output_path.read_bytes())
    return report


def export_day_ahead(target: date, output: Path) -> dict:
    config_path = ROOT / "configs/experiments/v38_d1_01_season_upwind_timexer.json"
    cfg = parse_experiment_config(config_path.read_bytes())
    torch_python = os.environ.get("WINDPOWER_TORCH_PYTHON")
    if not torch_python:
        candidate = ROOT / ".venv-torch/bin/python"
        if candidate.is_file():
            torch_python = str(candidate)
    if not torch_python:
        raise ValueError("导出日前可携带模型需要 WINDPOWER_TORCH_PYTHON")
    with tempfile.TemporaryDirectory(prefix="winddesk-export-") as temporary:
        tmp = Path(temporary)
        capture = _capture_day_ahead_lead(cfg, target, torch_python, tmp)
        group = _collect_group(capture, target, torch_python, len(cfg.document["data"]["turbines"]))
        metadata = _write_fleet_artifact(
            output, "day_ahead", target, cfg.document["data"]["turbines"], [group], torch_python,
        )
    report = _validate_fleet_artifact(output, "day_ahead", target)
    return {"artifact": str(output.resolve()), "metadata": metadata, "validation": report}


def export_medium_term(target: date, output: Path) -> dict:
    config_path = ROOT / "configs/experiments/v33_med_01_d4_oof_weights.json"
    cfg = parse_experiment_config(config_path.read_bytes())
    torch_python = os.environ.get("WINDPOWER_TORCH_PYTHON")
    if not torch_python:
        candidate = ROOT / ".venv-torch/bin/python"
        if candidate.is_file():
            torch_python = str(candidate)
    if not torch_python:
        raise ValueError("导出中期可携带模型需要 WINDPOWER_TORCH_PYTHON")
    groups = []
    metadata = None
    with tempfile.TemporaryDirectory(prefix="winddesk-export-") as temporary:
        tmp = Path(temporary)
        for lead in MEDIUM_LEADS:
            capture = _capture_medium_lead(cfg, target, int(lead), torch_python, tmp)
            groups.append(_collect_group(capture, target, torch_python, len(cfg.document["data"]["turbines"])))
        metadata = _write_fleet_artifact(
            output, "medium_term", target, cfg.document["data"]["turbines"], groups, torch_python,
        )
    report = _validate_fleet_artifact(output, "medium_term", target)
    return {"artifact": str(output.resolve()), "metadata": metadata, "validation": report}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["ultra_short", "day_ahead", "medium_term"], required=True)
    parser.add_argument("--target", type=date.fromisoformat, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.task == "ultra_short":
        result = export_ultra(args.target, args.output)
    elif args.task == "day_ahead":
        result = export_day_ahead(args.target, args.output)
    elif args.task == "medium_term":
        result = export_medium_term(args.target, args.output)
    else:
        raise ValueError(f"Unsupported task: {args.task}")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

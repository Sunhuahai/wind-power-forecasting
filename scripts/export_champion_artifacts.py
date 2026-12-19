"""Export train-window-fitted champion weights, transforms, and a causal input slice."""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
import json
import os
from pathlib import Path

import numpy as np

from windpower.data.scada_grid import STEP_MINUTES, STEPS_PER_DAY
from windpower.fleet import experiment
from windpower.fleet.data import training_capacity_kw
from windpower.fleet.experiment_config import parse_experiment_config
from windpower.fleet.experiment_products import ULTRA_LEADS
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["ultra_short"], required=True)
    parser.add_argument("--target", type=date.fromisoformat, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.task == "ultra_short":
        result = export_ultra(args.target, args.output)
    else:
        raise ValueError("Only ultra_short portable export is implemented so far")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

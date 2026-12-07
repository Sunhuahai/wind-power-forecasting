"""Ten-turbine power-only validation using the registered private archive."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import tarfile
from datetime import datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryFile
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from windpower.data.quality_scada import parse_number
from windpower.data.scada_f01 import sha256_of
from windpower.data.scada_grid import STEP, STEP_MINUTES, STEPS_PER_DAY
from windpower.evaluation.scada_scores import basic_metrics

CONFIG = Path("configs/fleet_scada_validation.json")
ROW_FIELDS = ("统计时间", "设备名称", "平均网侧有功功率(kW)")


def _load_grid(zipped, member, turbine, start, end):
    """Fill the original time grid; gaps stay NaN and are never shifted."""
    grid = np.full((end - start) // STEP, np.nan)
    seen = set()
    with io.TextIOWrapper(zipped.open(member), encoding="gb18030", newline="") as raw:
        reader = csv.reader(raw)
        header = next(reader)
        timestamp, name, power = (header.index(column) for column in ROW_FIELDS)
        for row in reader:
            parts = len(row)
            if parts != len(header) and not (parts == len(header) + 1 and row[-1] == ""):
                raise ValueError(f"Unexpected row width in {member}:{reader.line_num}")
            observed_at = datetime.fromisoformat(row[timestamp].replace("/", "-"))
            if not start <= observed_at < end:
                continue
            index, remainder = divmod(observed_at - start, STEP)
            if remainder or index in seen or row[name] != turbine:
                raise ValueError(f"Unaligned time, duplicate or wrong turbine in {member}:{reader.line_num}")
            seen.add(index)
            value, _ = parse_number(row[power])
            if value is not None:
                grid[index] = value
    return grid


def _paired_windows(grid, start_index, end_index, lags, horizon):
    issue = np.arange(max(start_index, STEPS_PER_DAY), end_index - horizon)
    known = np.isfinite(grid)
    missing_prefix = np.concatenate(([0], np.cumsum(~known)))
    complete_history = missing_prefix[issue] == missing_prefix[issue - STEPS_PER_DAY]
    targets = issue[:, None] + np.arange(1, horizon + 1)
    valid = complete_history & known[targets].all(axis=1)
    features = grid[issue[valid, None] - np.asarray(lags)]
    return features, grid[targets[valid]], int(issue.size)


def _pool(rows):
    n = sum(row["n"] for row in rows)
    return dict(n=n, MAE=sum(row["MAE"] * row["n"] for row in rows) / n,
                RMSE=float(np.sqrt(sum(row["RMSE"] ** 2 * row["n"] for row in rows) / n)),
                Bias=sum(row["Bias"] * row["n"] for row in rows) / n)


def run(path):
    config_bytes = CONFIG.read_bytes()
    cfg = json.loads(config_bytes)
    digest = sha256_of(path)
    if digest != cfg["archive_sha256"]:
        raise ValueError(f"Archive SHA-256 does not match the registered protocol: {digest}")
    start, validation, end = (
        datetime.fromisoformat(cfg[field])
        for field in ("train_start", "validation_start", "validation_end")
    )
    split = (validation - start) // STEP
    lags, horizon = cfg["lag_steps"], cfg["lead_steps"]
    scores = {}
    with tarfile.open(path) as outer, TemporaryFile() as staged:
        (member,) = [item for item in outer.getmembers() if item.isfile() and item.name.endswith(".zip")]
        with outer.extractfile(member) as stream:
            shutil.copyfileobj(stream, staged)
        staged.seek(0)
        with ZipFile(staged, metadata_encoding="gb18030") as zipped:
            for turbine in cfg["turbines"]:
                expected_file = f"{turbine}号风机十分钟数据.csv"
                (member,) = [
                    name for name in zipped.namelist()
                    if PurePosixPath(name).name == expected_file
                    and PurePosixPath(name).parent.name == cfg["partition"]
                ]
                grid = _load_grid(zipped, member, turbine, start, end)
                x_train, y_train, n_train = _paired_windows(grid, 0, split, lags, horizon)
                x_val, y_val, n_val = _paired_windows(grid, split, len(grid), lags, horizon)
                if not len(x_train) or not len(x_val):
                    raise ValueError(f"No complete windows for {turbine}")
                ridge = make_pipeline(StandardScaler(), Ridge(alpha=cfg["ridge_alpha"]))
                ridge.fit(x_train, y_train)
                scores[turbine] = dict(
                    train_issues=len(x_train), validation_issues=len(x_val),
                    candidate_train_issues=n_train, candidate_validation_issues=n_val,
                    models={name: {
                        "overall": basic_metrics(y_val.ravel(), pred.ravel()),
                        "per_lead": [dict(lead_minutes=(i + 1) * STEP_MINUTES,
                                          **basic_metrics(y_val[:, i], pred[:, i]))
                                     for i in range(horizon)]
                    } for name, pred in (
                        ("persistence", np.broadcast_to(x_val[:, :1], y_val.shape)),
                        ("ridge", ridge.predict(x_val)),
                    )},
                )
    fleet = {}
    for model in ("persistence", "ridge"):
        runs = [entry["models"][model] for entry in scores.values()]
        fleet[model] = {
            "overall": _pool([run["overall"] for run in runs]),
            "per_lead": [dict(lead_minutes=(i + 1) * STEP_MINUTES,
                              **_pool([run["per_lead"][i] for run in runs]))
                         for i in range(horizon)],
        }
    return dict(task=cfg["task"], archive_sha256=digest,
                config_sha256=hashlib.sha256(config_bytes).hexdigest(), unit="kW",
                GX_policy_accuracy=None, fleet=fleet, turbines=scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), ensure_ascii=False, indent=2, allow_nan=False))

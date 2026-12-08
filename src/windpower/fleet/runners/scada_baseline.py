"""Ten-turbine power-only validation using the registered private archive."""
from __future__ import annotations

import argparse
import hashlib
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

from windpower.data.scada_f01 import sha256_of
from windpower.data.scada_grid import STEP, STEP_MINUTES
from windpower.evaluation.scada_scores import basic_metrics
from windpower.fleet.data import SCADA_PROTOCOL as CONFIG, _load_grid
from windpower.fleet.evaluation import _pool
from windpower.fleet.features import _paired_windows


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), ensure_ascii=False, indent=2, allow_nan=False))

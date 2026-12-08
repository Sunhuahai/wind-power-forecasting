"""Fixed D+1 input ablation. Forecast vintages are not known in this archive."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from windpower.data.scada_grid import STEP
from windpower.fleet.data import SCADA_PROTOCOL as CONFIG, load_delivery
from windpower.fleet.evaluation import _pool, score_fleet_policy_proxy
from windpower.fleet.models import score


def run(path):
    cfg = json.loads(CONFIG.read_text())
    start, validation, end = (
        datetime.fromisoformat(cfg[key]) for key in ("train_start", "validation_start", "validation_end")
    )
    split = (validation - start) // STEP
    digest, power_by_turbine, weather = load_delivery(path, cfg, start, end)
    turbines = {}
    prediction_by_turbine = {}
    for turbine, power in power_by_turbine.items():
        turbines[turbine], predictions = score(power, weather[turbine], split)
        for name, values in predictions.items():
            prediction_by_turbine.setdefault(name, []).append(values)
    proxy = score_fleet_policy_proxy(
        np.sum(list(power_by_turbine.values()), axis=0),
        {name: np.sum(values, axis=0) for name, values in prediction_by_turbine.items()},
        split, validation,
    )
    return dict(
        task="target_time_forecast_diagnostic",
        archive_sha256=digest,
        split={key: cfg[key] for key in ("train_start", "validation_start", "validation_end")},
        availability_verified=False,
        GX_policy_accuracy=None,
        GX_day_ahead_proxy=proxy,
        turbine=turbines,
        fleet={m: _pool([v["models"][m] for v in turbines.values()])
               for m in ("history", "history_forecast")},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), ensure_ascii=False, indent=2, allow_nan=False))

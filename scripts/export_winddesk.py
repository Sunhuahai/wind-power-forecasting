"""Export allowlisted, portable inference material from a committed checkout."""
import ast
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np

from windpower.fleet import dashboard_forecast as live
from windpower.fleet import wind_inference as api


def encode(value):
    return json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2).encode()


def core_files():
    """Export only the numeric training API and the file-based weather path."""
    src = Path("src/windpower")
    files = {f"windpower/{part}__init__.py": b"" for part in ("", "fleet/", "data/", "evaluation/", "models/")}

    def put(name, text):
        filename = f"windpower/{name}.py"
        compile(text, filename, "exec")
        files[filename] = text.encode()

    def read(name):
        return (src / f"{name}.py").read_text()

    def declarations(name, keys):
        text = read(name)
        nodes = ast.parse(text).body
        names = {n.name if isinstance(n, ast.FunctionDef) else n.targets[0].id: n
                 for n in nodes if isinstance(n, ast.FunctionDef)
                 or isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
        return "\n\n".join(ast.get_source_segment(text, names[key]) for key in keys.split()) + "\n"

    for name in ("nwp_extended", "weather_delivery", "experiment_training", "experiment_products",
                 "features", "curtailment", "temporal_weighting", "online_ensemble", "weather_regime",
                 "scada_memory", "site_wind", "ultra_joint", "rolling_tree", "joint_rolling_network",
                 "sequence_network", "tide_network", "transformer_network"):
        put("fleet/"+name, read("fleet/"+name))
    put("data/scada_grid", "from datetime import timedelta\n" +
        declarations("data/scada_grid", "STEP_MINUTES STEP STEPS_PER_DAY"))
    put("data/quality_scada", "from windpower.data.scada_grid import STEP_MINUTES\n"+
        declarations("data/quality_scada", "RULES"))
    put("evaluation/guangxi", declarations("evaluation/guangxi", "CAPACITY_FLOOR_FRACTION"))
    put("fleet/data", "from datetime import UTC, datetime, time as clock, timedelta\n"
        "from zoneinfo import ZoneInfo\nimport numpy as np\n" + declarations("fleet/data",
        "SITE_TZ HOUR DAY D1_CUTOFF GFS_CONTEXT_HOURS GFS_WIND_VARIABLES _GFS_VARIABLES "
        "GFS_D1_EXTRA_FIELDS GFS_VARIABLES training_capacity_kw day_times"))
    put("fleet/ensemble_archive", "import numpy as np\n"+declarations(
        "fleet/ensemble_archive", "STATISTICS ensemble_statistics"))
    oper = read("fleet/ifs_oper_archive").split("def _cached_tile(")[0]
    put("fleet/ifs_oper_archive", "from __future__ import annotations\n"+
        oper[oper.index("from datetime import"):].replace(
        "from windpower.fleet.ifs_oper_store import canonical_bytes, publish_snapshot, read_snapshot", ""))
    sync = read("fleet/nwp_sync")
    sync = sync[:sync.index("def _publish_db(")]+sync[sync.index("def sync_window("):]
    sync = sync.replace('summary["db"] = _publish_db(downloaded_rows)',
                        'raise ValueError("File-only collector")')
    put("fleet/nwp_sync", sync)
    put("models/physics", read("models/physics").split("@dataclass\nclass PhysicsGuidedModel")[0]
        .replace("from windpower.features.build import C", ""))
    put("fleet/models", read("fleet/models").split("def fit_curves(")[0]
        .replace("from windpower.evaluation.scada_scores import basic_metrics", ""))
    config = read("fleet/experiment_config")
    config = config[:config.index("    def splits(")] + config[config.index("@dataclass", config.index("    def splits(")):]
    put("fleet/experiment_config", config.replace("parents[3]", "parents[2]"))
    base = Path("configs/experiments")
    files["configs/experiments/experiment.schema.json"] = (base/"experiment.schema.json").read_bytes()
    for task, code in {"ultra": "v7_us_01", "day": "v38_d1_01", "medium": "v33_med_01"}.items():
        path, = base.glob(code+"_*.json")
        files[f"configs/experiments/{task}.json"] = path.read_bytes()
    return files


def main():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "src/windpower/fleet", "configs",
                    "scripts/export_winddesk.py", "deploy/winddesk"], check=True)
    model, cfg, native, cap = live.build_model()
    wind, power = live.inputs_for(cfg, "validation")
    days = wind.reshape(-1, 24, 2)
    x = np.vstack([live.features(day) for day in days])
    valid = np.isfinite(wind).all(axis=1)
    portable = [api.curves(model, day) for day in np.nan_to_num(days)]
    records = list(live.daily_records(native, wind, power, cap))
    validation = {"complete_days": len(records), "paired_hours": int(valid.sum()), "models": {}}
    for key, estimator in native.items():
        expected = (estimator.predict(x[valid])/1000).round(3)
        delivered = np.concatenate([row[key] for row in portable])[valid]
        np.testing.assert_array_equal(delivered, expected)
        flags = np.array([int(f[key]) for _, f in records])
        probs = np.array([api.reliability(model["calibration"], d)[key]["probability"] for d, _ in records])
        overall = model["calibration"]["all"]
        prior = overall["hits"][key]/overall["days"]
        validation["models"][key] = dict(hits=int(flags.sum()), brier=float(np.mean((probs-flags)**2)),
                                        constant_brier=float(np.mean((prior-flags)**2)), max_delta_mw=0)
    start = datetime(2026, 12, 20, tzinfo=api.BJ)
    sample = dict(station="QK", source="GFS_18Z", grid=model["grid"], target_day=str(start.date()),
                  issued_at=(start-timedelta(hours=22)).isoformat(),
                  received_at=(start-timedelta(hours=17)).isoformat(), algorithm="all", minutes=60,
                  hours=[dict(valid_at=(start+timedelta(hours=h)).isoformat(), u100=2+h/10,
                              v100=-5-abs(h-12)/3) for h in range(24)])
    settings = dict(source="GFS_18Z", features=["speed100", "u100", "v100", "sin_hour", "cos_hour"],
                    train_start=cfg["data"]["windows"]["train_start"], train_end=model["train_end"],
                    validation_start=cfg["data"]["windows"]["validation_start"],
                    validation_end_exclusive=cfg["data"]["windows"]["validation_end_exclusive"],
                    weighted=False, LightGBM=cfg["model"]["params"],
                    Spline={k: json.loads(Path("configs/fleet_day_ahead_curve.json").read_text())[k]
                            for k in ("curve_quantile_knots", "curve_degree", "ridge_alpha")})
    files = {name: (Path("deploy/winddesk")/name).read_bytes() for name in ("README.md", "check.py", "demo.py", "START.cmd", "check_research.py", "collect.py",
                                                                           "requirements.txt", "requirements-research.txt", "INTEGRATION.md")}
    files.update(core_files())
    files["START.cmd"] = files["START.cmd"].replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    files["winddesk_adapter.py"] = Path("src/windpower/fleet/winddesk_adapter.py").read_bytes()
    files["adapter-input.json"] = encode(dict(request=sample, algorithm="LightGBM", minutes=60,
                                               target_day=sample["target_day"], as_of=sample["received_at"]))
    files.update({"wind_inference.py": Path(api.__file__).read_bytes(), "SOURCE_COMMIT": commit.encode(),
                  "configs/experiments/forecast.json": encode(settings), "validation.json": encode(validation),
                  "model.json": json.dumps(model, allow_nan=False, separators=(",", ":")).encode(),
                  "example.json": encode(sample), "expected.json": encode(api.predict(sample, model))})
    files["SHA256SUMS"] = "".join(f"{sha256(b).hexdigest()}  {n}\n" for n, b in files.items()).encode()
    dest = Path("周进展/2026-W51（12-14～12-20）/归档/本地交付/广西十机_预测算法与气象采集.zip")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            if any(bad in content for bad in (b"/home/", b"/Users/", b"postgresql://", b"--unlock-test", b"load_dotenv(")):
                raise ValueError(f"Unsafe content in {name}")
            archive.writestr(name, content)
    print(dest, validation)


if __name__ == "__main__":
    main()

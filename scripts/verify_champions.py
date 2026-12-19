"""Verify fresh champion validation inference against frozen predictions pointwise."""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from windpower.fleet import champion_runtime as runtime


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["all", *runtime.CHAMPIONS], default="all")
    parser.add_argument("--rerun-root", type=Path, default=Path("runs/winddesk15/champion_verify"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    tasks = list(runtime.CHAMPIONS) if args.task == "all" else [args.task]
    report = {"checked_at_utc": datetime.now(UTC).isoformat(), "test_unlocked": False,
              "scope": "validation_only_research_proxy", "tasks": {}}
    failed = False
    for task in tasks:
        spec = runtime.CHAMPIONS[task]
        frozen = runtime.RUNS / spec.frozen_run
        rerun = args.rerun_root / spec.frozen_run
        entry = {"frozen": str(frozen), "rerun": str(rerun)}
        if not (rerun / "predictions.parquet").is_file():
            entry.update(status="not_run", reason="未找到复跑 predictions.parquet")
            failed = True
        else:
            comparison = runtime.compare_prediction_dirs(task, frozen, rerun)
            frozen_metrics = json.loads((frozen / "metrics.json").read_text(encoding="utf-8"))["validation"]["fleet_sum"]
            rerun_metrics = json.loads((rerun / "metrics.json").read_text(encoding="utf-8"))["validation"]["fleet_sum"]
            comparison.update(
                status="verified" if comparison["exact_match"] else "mismatch",
                frozen_mean_daily_accuracy=frozen_metrics.get("mean_daily_accuracy"),
                rerun_mean_daily_accuracy=rerun_metrics.get("mean_daily_accuracy"),
                frozen_passing_days=frozen_metrics.get("passing_days"),
                rerun_passing_days=rerun_metrics.get("passing_days"),
                manifest_test_unlocked=json.loads((rerun / "manifest.json").read_text(encoding="utf-8")).get("test_unlocked"),
            )
            entry.update(comparison)
            if not comparison["exact_match"]:
                failed = True
        report["tasks"][task] = entry
    output = args.output or (args.rerun_root / "verification-report.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

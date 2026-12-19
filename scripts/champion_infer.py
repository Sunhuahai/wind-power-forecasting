"""Run registered champion inference on one validation target day using only training data."""
from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path

from windpower.fleet import champion_runtime as runtime


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=list(runtime.CHAMPIONS), required=True)
    parser.add_argument("--target", type=date.fromisoformat, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    status = runtime.input_status(args.task, args.target)
    if not status["ready"]:
        payload = {"ok": False, "task": args.task, "target": args.target.isoformat(),
                   "reason": "输入未就绪", "missing": status["missing"], "actions": status["actions"]}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 2
    run_dir = runtime.run_live_validation(args.task, args.target, args.out)
    comparison = json.loads((args.out / "comparison.json").read_text(encoding="utf-8"))
    print(json.dumps({"ok": True, "task": args.task, "target": args.target.isoformat(),
                      "run_dir": str(run_dir), "comparison": comparison},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run in a writable, unpacked delivery folder."""
import argparse
from datetime import datetime
import json
import os
from functools import partial
from pathlib import Path
from time import sleep

from forecast.wind_inference import predict
from windpower.fleet.weather_delivery import collect, next_run, sync


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--schedule", action="store_true")
    parser.add_argument("--gfs-only", action="store_true")
    args = parser.parse_args()
    model = json.loads(Path("forecast/model.json").read_bytes()) if not args.dry_run else None
    while True:
        try:
            report = collect(partial(predict, model=model), dry_run=args.dry_run,
                             sources=["gfs_18z"] if args.gfs_only else None)
            print(json.dumps(report), flush=True)
            if not args.schedule:
                return 0 if args.dry_run or report["forecast"] else 2
        except Exception as exc:
            if not args.schedule:
                raise
            print(f"Collection failed: {exc}", flush=True)
        due = next_run(datetime.now(sync.TODAY_TZ))
        print("Next collection:", due.isoformat(), flush=True)
        while (seconds := (due-datetime.now(sync.TODAY_TZ)).total_seconds()) > 0:
            sleep(min(60, seconds))


if __name__ == "__main__":
    raise SystemExit(main())

"""Working host example. Replace the sample and simulated clock together for live use."""
import json
from pathlib import Path

from winddesk_adapter import ForecastError, algorithms, run

ROOT = Path(__file__).resolve().parent


def main():
    menu = algorithms()
    payload = json.loads((ROOT / "adapter-input.json").read_bytes())
    for entry in menu:
        payload["algorithm"] = entry["id"]
        try:
            series = run(**payload)
        except ForecastError as exc:
            print(exc.code, str(exc))
            return 2
        points = series["points"]
        energy = sum(p["mw"] for p in points) * series["minutes"] / 60
        print(series["name"], series["target_day"], series["confidence_text"])
        print(len(points), "points", points[0], points[-1], f"{energy:.3f} MWh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

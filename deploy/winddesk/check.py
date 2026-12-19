"""Run from an unpacked folder. No DB, network, pip or training required."""
import json
from pathlib import Path
from wind_inference import predict

root = Path(__file__).resolve().parent
sample = json.loads((root / "example.json").read_bytes())
expected = json.loads((root / "expected.json").read_bytes())
result = predict(sample)
if result != expected:
    raise SystemExit("FAIL: output differs from expected.json")
for key, item in result["forecasts"].items():
    quarter = predict(dict(sample, minutes=15, algorithm=key))
    values = quarter["forecasts"][key]["power"]
    if len(values) != 96 or abs(sum(values)/4-sum(item["power"])) > 1e-7:
        raise SystemExit("FAIL: energy mismatch")
try:
    predict(dict(sample, hours=sample["hours"][:-1]))
except ValueError:
    print("PASS: 2 models, confidence, 24/96 points, energy, missing-hour rejection")
else:
    raise SystemExit("FAIL: incomplete request accepted")

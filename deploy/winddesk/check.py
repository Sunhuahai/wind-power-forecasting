"""Run from an unpacked folder. No DB, network, pip or training required."""
import json
from pathlib import Path
from forecast.wind_inference import predict

root = Path(__file__).resolve().parent
sample = json.loads((root / "examples/input.json").read_bytes())
expected = json.loads((root / "examples/expected.json").read_bytes())
model = json.loads((root / "forecast/model.json").read_bytes())
result = predict(sample, model)
if result != expected:
    raise SystemExit("FAIL: output differs from expected.json")
for key, item in result["forecasts"].items():
    quarter = predict(dict(sample, minutes=15, algorithm=key), model)
    values = quarter["forecasts"][key]["power"]
    if len(values) != 96 or abs(sum(values)/4-sum(item["power"])) > 1e-7:
        raise SystemExit("FAIL: energy mismatch")
try:
    predict(dict(sample, hours=sample["hours"][:-1]), model)
except ValueError:
    print("PASS: 2 models, confidence, 24/96 points, energy, missing-hour rejection")
else:
    raise SystemExit("FAIL: incomplete request accepted")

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

from hashlib import sha256
import subprocess
import sys
from winddesk_adapter import algorithms, run, from_collection
from tempfile import TemporaryDirectory

for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
    digest, name = line.split("  ", 1)
    if sha256((root / name).read_bytes()).hexdigest() != digest:
        raise SystemExit("FAIL: file changed: " + name)

payload = json.loads((root / "adapter-input.json").read_bytes())
with TemporaryDirectory() as tmp:
    folder = Path(tmp) / sample["target_day"]
    folder.mkdir()
    (folder / "request.json").write_bytes((root / "example.json").read_bytes())
    for entry in algorithms():
        key = entry["id"]
        args = dict(payload, algorithm=key)
        series = run(**args)
        cached = from_collection(tmp, key, target_day=payload["target_day"], as_of=payload["as_of"])
        item = expected["forecasts"][key]
        if (series != cached or series["confidence"] != item["confidence"]
                or [p["mw"] for p in series["points"]] != item["power"]
                or [p["time"] for p in series["points"]] != expected["stamps"]):
            raise SystemExit("FAIL: adapter mapping")

def invoke(obj):
    return subprocess.run([sys.executable, str(root / "winddesk_adapter.py")],
                          input=json.dumps(obj).encode(), capture_output=True, timeout=15)

ok = invoke(payload)
if ok.returncode or json.loads(ok.stdout) != run(**payload):
    raise SystemExit("FAIL: JSON process")
for bad, code in [(dict(payload, as_of=sample["issued_at"]), "UNAVAILABLE"),
                  (dict(payload, target_day="2000-01-01"), "DAY"),
                  (dict(payload, request=dict(sample, hours=[])), "INPUT")]:
    reply = invoke(bad)
    if reply.returncode != 2 or reply.stdout or json.loads(reply.stderr)["code"] != code:
        raise SystemExit("FAIL: expected " + code)
print("PASS: checksums, menu, collector handoff, JSON process, time and day guards")

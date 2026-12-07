"""Synthetic scoring probes registered for the NWP context experiment."""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from typer.testing import CliRunner

from windpower.cli import app
from windpower.data.nwp_delivery import audit_day_ahead

DAY = datetime.fromisoformat("2024-10-15T00:00:00+08:00")
ISSUE = "2024-10-13T12:00:00Z"
RECEIPT = "2024-10-14T00:10:00+08:00"


def row(hour, *, source="gfs", issue=ISSUE, receipt=RECEIPT, u=2, v=3):
    return source, issue, receipt, (DAY + timedelta(hours=hour)).isoformat(), u, v


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "issued_at", "received_at", "valid_at", "u100", "v100"])
        writer.writerows(rows)


def cli(path, *, flag=False, days=1):
    arguments = [
        "audit-nwp", str(path), "--source", "gfs", "--start", "2024-10-15",
        "--end", (DAY + timedelta(days=days)).date().isoformat(), "--cutoff", "08:40",
    ]
    if flag:
        arguments.append("--include-next-midnight")
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, result.output
    return json.loads(result.output)


def status(report, offset=0):
    return report["days"][offset]["interpolation_endpoint"]["status"]


def native_hours():
    return [row(hour) for hour in range(24)]


def default_compatible(path):
    write(path, native_hours())
    actual = cli(path)
    assert actual == audit_day_ahead(
        path, source="gfs", start=date(2024, 10, 15), end=date(2024, 10, 16), cutoff_local=time(8, 40),
    )
    assert actual == {
        "source": "gfs", "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "expected_hours": 24, "complete_days": 1, "hour_counts": {"usable": 24},
        "days": [{
            "target_day": "2024-10-15", "cutoff_at": "2024-10-14T08:40:00+08:00",
            "hour_counts": {"usable": 24}, "used_issues_utc": {"2024-10-13T12:00:00+00:00": 24},
            "missing": [],
        }],
    }


def endpoint_time(path):
    write(path, native_hours() + [row(24)])
    result = audit_day_ahead(
        path, source="gfs", start=date(2024, 10, 15), end=date(2024, 10, 16),
        cutoff_local=time(8, 40), include_next_midnight=True,
    )
    assert result["days"][0]["interpolation_endpoint"]["valid_at"] == "2024-10-16T00:00:00+08:00"
    assert status(result) == "usable"
    assert cli(path, flag=True) == result


def native_statistics(path):
    write(path, native_hours()[1:] + [row(24)])
    before = cli(path)
    after = cli(path, flag=True)
    assert status(after) == "usable"
    assert after.pop("complete_interpolation_days") == 0
    after["days"][0].pop("interpolation_endpoint")
    assert after == before


def inclusive_cutoff(path):
    write(path, native_hours() + [
        row(24, issue="2024-10-14T00:00:00Z", receipt="2024-10-14T08:40:00+08:00"),
    ])
    result = cli(path, flag=True)
    assert status(result) == "usable"
    assert result["complete_interpolation_days"] == 1


def adjacent_days(path):
    write(path, native_hours() + [
        row(24, receipt="2024-10-14T08:40:01+08:00"),
        *[row(index) for index in range(25, 49)],
    ])
    result = cli(path, flag=True, days=2)
    assert status(result, 0) == "received_after_cutoff"
    assert status(result, 1) == "usable"
    assert result["complete_days"] == 2
    assert result["complete_interpolation_days"] == 1


def newest_version(path):
    write(path, native_hours() + [
        row(24),
        row(24, issue="2024-10-14T00:00:00Z", receipt="2024-10-14T08:20:00+08:00"),
        row(24, issue="2024-10-14T00:00:00Z", receipt="2024-10-14T08:30:00+08:00", u="inf"),
        row(24, issue="2024-10-14T00:00:00Z", receipt="2024-10-14T08:40:01+08:00"),
    ])
    result = cli(path, flag=True)
    assert status(result) == "invalid_wind"
    assert result["complete_interpolation_days"] == 0


def absent_or_wrong_source(path):
    write(path, native_hours() + [row(24, source="different")])
    result = cli(path, flag=True)
    assert status(result) == "no_forecast"
    assert result["complete_days"] == 1
    assert result["complete_interpolation_days"] == 0


def missing_receipt_or_wind(path):
    write(path, native_hours() + [row(24, receipt="")])
    assert status(cli(path, flag=True)) == "missing_receipt_time"
    write(path, native_hours() + [row(24, v="nan")])
    assert status(cli(path, flag=True)) == "invalid_wind"


PROBES = (
    default_compatible, endpoint_time, native_statistics, inclusive_cutoff,
    adjacent_days, newest_version, absent_or_wrong_source, missing_receipt_or_wind,
)


def main():
    results = {}
    with TemporaryDirectory() as directory:
        for probe in PROBES:
            try:
                probe(Path(directory) / "synthetic.csv")
            except Exception as exc:
                results[probe.__name__] = {"pass": False, "error": type(exc).__name__}
            else:
                results[probe.__name__] = {"pass": True}
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

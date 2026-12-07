"""Acceptance tests for cutoff ordering and the CSV command."""
import csv
import json
from datetime import datetime, timedelta

import pytest
from typer.testing import CliRunner

from windpower.cli import app

ISSUE = "2024-10-13T12:00:00Z"
RECEIPT = "2024-10-14T00:10:00+08:00"


def _write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "issued_at", "received_at", "valid_at", "u100", "v100"])
        writer.writerows(rows)


def _audit(path, end="2024-10-16"):
    return CliRunner().invoke(app, [
        "audit-nwp", str(path), "--source", "gfs", "--start", "2024-10-15",
        "--end", end, "--cutoff", "08:40",
    ])


def test_business_day_selects_only_visible_rows_and_reports_missing_reasons(tmp_path):
    path = tmp_path / "nwp.csv"
    midnight = datetime.fromisoformat("2024-10-15T00:00:00+08:00")
    rows = [
        ("gfs", ISSUE, RECEIPT, midnight + timedelta(hours=i), 2, 3)
        for i in range(48) if i not in (1, 2, 3, 4)
    ]
    rows += [
        ("gfs", ISSUE, "", midnight + timedelta(hours=1), 2, 3),
        ("gfs", ISSUE, "2024-10-14T08:41:00+08:00", midnight + timedelta(hours=2), 2, 3),
        ("gfs", "2024-10-14T06:00:00Z", "2024-10-14T15:00:00+08:00",
         midnight + timedelta(hours=3), 2, 3),
        # Newer visible issue with missing wind wins over the older good issue.
        ("gfs", "2024-10-14T00:00:00Z", "2024-10-14T08:40:00+08:00", midnight, "nan", 3),
        # A late revision of that issue is invisible, as is a different source.
        ("gfs", "2024-10-14T00:00:00Z", "2024-10-14T08:41:00+08:00", midnight, 5, 3),
        ("other", ISSUE, RECEIPT, midnight + timedelta(hours=4), 2, 3),
    ]
    _write(path, rows)
    result = _audit(path, end="2024-10-17")
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["expected_hours"] == 48
    assert report["complete_days"] == 1
    day = report["days"][0]
    assert day["cutoff_at"] == "2024-10-14T08:40:00+08:00"
    assert day["hour_counts"] == {
        "invalid_wind": 1,
        "missing_receipt_time": 1,
        "received_after_cutoff": 1,
        "issued_after_cutoff": 1,
        "no_forecast": 1,
        "usable": 19,
    }
    assert day["used_issues_utc"] == {"2024-10-13T12:00:00+00:00": 19}
    assert report["days"][1]["missing"] == []


@pytest.mark.parametrize(("rows", "error"), [
    ([("gfs", "2024-10-13T12:00:00", RECEIPT, "2024-10-15T00:00:00+08:00", 2, 3)],
     "issued_at 缺少时区"),
    ([("gfs", ISSUE, RECEIPT, "2024-10-15T00:00:00+08:00", 2, 3)] * 2,
     "接收时间重复"),
])
def test_rejects_ambiguous_input(tmp_path, rows, error):
    path = tmp_path / "nwp.csv"
    _write(path, rows)
    result = _audit(path)
    assert result.exit_code == 1
    assert error in result.output

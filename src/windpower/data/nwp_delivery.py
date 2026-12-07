"""Read-only acceptance check for a site's hourly NWP delivery."""
from __future__ import annotations

import csv
import hashlib
import io
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

BUSINESS_ZONE = ZoneInfo("Asia/Shanghai")
HOUR = timedelta(hours=1)
REQUIRED_COLUMNS = {"source", "issued_at", "received_at", "valid_at", "u100", "v100"}


@dataclass(frozen=True)
class Forecast:
    issued_at: datetime
    received_at: datetime | None
    wind_valid: bool


def _timestamp(value: str, field: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{field} 必须是带时区的 ISO 8601 时间") from None
    if parsed.utcoffset() is None:
        raise ValueError(f"{field} 缺少时区")
    return parsed.astimezone(UTC)


def _finite(value: str) -> bool:
    try:
        return math.isfinite(float(value))
    except ValueError:
        return False


def _read_forecasts(raw: bytes, source: str) -> dict[datetime, list[Forecast]]:
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    fields = reader.fieldnames or []
    missing = REQUIRED_COLUMNS.difference(fields)
    if missing:
        raise ValueError(f"缺少列：{', '.join(sorted(missing))}")
    if len(fields) != len(set(fields)):
        raise ValueError("CSV 表头有重复列")

    forecasts = defaultdict(list)
    keys = set()
    for row in reader:
        try:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("字段数与表头不一致")
            row = {field: value.strip() for field, value in row.items()}
            if not row["source"]:
                raise ValueError("source 不能为空")
            if row["source"] != source:
                continue
            issued_at = _timestamp(row["issued_at"], "issued_at")
            valid_at = _timestamp(row["valid_at"], "valid_at")
            received_at = _timestamp(row["received_at"], "received_at") if row["received_at"] else None
            lead = valid_at - issued_at
            on_hour = valid_at == valid_at.replace(minute=0, second=0, microsecond=0)
            if not on_hour or lead < timedelta(0) or lead % HOUR:
                raise ValueError("有效时间须为整点，且提前量须为非负整小时")
            if "lead_hour" in row and int(row["lead_hour"]) != lead // HOUR:
                raise ValueError("lead_hour 与起报、有效时间不一致")
            if received_at is not None and received_at < issued_at:
                raise ValueError("接收时间早于起报")
            key = (valid_at, issued_at, received_at)
            if key in keys:
                raise ValueError("同一有效时间、起报和接收时间重复")
            keys.add(key)
            forecasts[valid_at].append(Forecast(
                issued_at, received_at, _finite(row["u100"]) and _finite(row["v100"]),
            ))
        except ValueError as exc:
            raise ValueError(f"CSV 第 {reader.line_num} 行：{exc}") from exc
    return forecasts


def _diagnose(rows: list[Forecast], cutoff: datetime) -> tuple[str, Forecast | None]:
    if not rows:
        return "no_forecast", None
    issued = [row for row in rows if row.issued_at <= cutoff]
    if not issued:
        return "issued_after_cutoff", None
    known = [row for row in issued if row.received_at is not None]
    visible = [row for row in known if row.received_at <= cutoff]
    if visible:
        chosen = max(visible, key=lambda row: (row.issued_at, row.received_at))
        return ("usable" if chosen.wind_valid else "invalid_wind"), chosen
    if len(known) < len(issued):
        return "missing_receipt_time", None
    return "received_after_cutoff", None


def audit_day_ahead(path: Path, *, source: str, start: date, end: date, cutoff_local: time) -> dict:
    """Check [start, end) Beijing target days using the previous day's cutoff.

    Each hour selects the latest visible issue and then the latest visible
    revision, matching operational_nwp snapshot ordering. The selected values
    are checked for finite 100 m wind components without any fallback.
    """
    if not source.strip() or end <= start or cutoff_local.tzinfo is not None:
        raise ValueError("需指定 source、递增的目标日起止及北京时间截止钟点")
    raw = path.read_bytes()
    archive = _read_forecasts(raw, source)
    if not archive:
        raise ValueError(f"CSV 中没有来源 {source!r} 的预报")

    days = []
    totals = Counter()
    for offset in range((end - start).days):
        target_day = start + timedelta(days=offset)
        midnight = datetime.combine(target_day, time(), BUSINESS_ZONE)
        cutoff = datetime.combine(target_day - timedelta(days=1), cutoff_local, BUSINESS_ZONE)
        coverage = Counter()
        batches = Counter()
        missing = []
        for hour in range(24):
            valid_at = midnight + hour * HOUR
            status, chosen = _diagnose(archive.get(valid_at, []), cutoff)
            coverage[status] += 1
            if chosen is not None and chosen.wind_valid:
                batches[chosen.issued_at.isoformat()] += 1
            else:
                missing.append({"valid_at": valid_at.isoformat(), "reason": status})
        totals.update(coverage)
        days.append({
            "target_day": target_day.isoformat(),
            "cutoff_at": cutoff.isoformat(),
            "hour_counts": dict(coverage),
            "used_issues_utc": dict(batches),
            "missing": missing,
        })

    return {
        "source": source,
        "file_sha256": hashlib.sha256(raw).hexdigest(),
        "expected_hours": 24 * len(days),
        "complete_days": sum(day["hour_counts"].get("usable", 0) == 24 for day in days),
        "hour_counts": dict(totals),
        "days": days,
    }

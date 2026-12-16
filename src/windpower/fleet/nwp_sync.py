"""Idempotent daily NWP collection for the Guangxi day-ahead P0 and P1/P2 sources.

The module owns the source registry, incremental/backfill planning, local status
ledger (`runs/nwp_sync/status.jsonl` + `latest.json`), and health checks. P0 tile
files remain in the per-source caches managed by :mod:`ifs_oper_archive`; P1/P2
sources use dedicated ``runs/*_sync/`` caches managed by :mod:`nwp_extended`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from windpower.fleet import ifs_oper_archive as oper
from windpower.fleet import nwp_extended as ext
from windpower.fleet.data import DAY, day_times

SYNC_DIR = Path("runs/nwp_sync")
STATUS_NAME = "status.jsonl"
LATEST_NAME = "latest.json"
TODAY_TZ = ZoneInfo("Asia/Shanghai")
P0_SOURCES = ("ifs_oper_12z", "aifs_single_12z", "aifs_single_18z")
P1_SOURCES = ("gfs_18z", "gefs_18z", "ifs_ens_00z")
P2_SOURCES = ("aifs_ens_12z",)
EXPERIMENTAL_SOURCES = ("aigfs_12z",)
ALL_SOURCES = P0_SOURCES + P1_SOURCES + P2_SOURCES
GROUP_SOURCES = {
    "p0": P0_SOURCES,
    "p1": P1_SOURCES,
    "p2": P2_SOURCES,
    "extended": P1_SOURCES + P2_SOURCES,
    "all": ALL_SOURCES,
    "experimental": EXPERIMENTAL_SOURCES,
}
FUTURE_SOURCES = EXPERIMENTAL_SOURCES


@dataclass(frozen=True)
class SourceSpec:
    name: str
    model: str
    cycle: int
    required: bool = True
    backend: str = "oper"
    group: str = "p0"
    skipped: bool = False
    skip_reason: str | None = None

    @property
    def leads(self):
        if self.backend == "oper":
            return oper.archive_settings(self.model)[1]
        return ext.archive_settings(self.model)[1]

    @property
    def cache(self):
        if self.backend == "oper":
            return oper.archive_settings(self.model)[0]
        return ext.archive_settings(self.model)[0]


SOURCE_REGISTRY = {
    "ifs_oper_12z": SourceSpec("ifs_oper_12z", "ifs", 12),
    "aifs_single_12z": SourceSpec("aifs_single_12z", "aifs-single", 12),
    "aifs_single_18z": SourceSpec("aifs_single_18z", "aifs-single-18z", 18),
    "gfs_18z": SourceSpec("gfs_18z", "gfs-18z", 18, required=False,
                          backend="extended", group="p1"),
    "gefs_18z": SourceSpec("gefs_18z", "gefs-18z", 18, required=False,
                           backend="extended", group="p1"),
    "ifs_ens_00z": SourceSpec("ifs_ens_00z", "ifs-ens-00z", 0, required=False,
                              backend="extended", group="p1"),
    "aifs_ens_12z": SourceSpec("aifs_ens_12z", "aifs-ens-12z", 12, required=False,
                               backend="extended", group="p2"),
    "aigfs_12z": SourceSpec("aigfs_12z", "aigfs-12z", 12, required=False,
                            backend="extended", group="p2", skipped=True,
                            skip_reason=ext.AIGFS_SKIP_REASON),
}

SOURCE_ALIASES = {
    "all": ALL_SOURCES,
    "p0": P0_SOURCES,
    "p1": P1_SOURCES,
    "p2": P2_SOURCES,
    "extended": P1_SOURCES + P2_SOURCES,
    "ext": P1_SOURCES + P2_SOURCES,
    "experimental": EXPERIMENTAL_SOURCES,
    "ifs": ("ifs_oper_12z",),
    "ifs12": ("ifs_oper_12z",),
    "ifs_oper_12z": ("ifs_oper_12z",),
    "ifs12z": ("ifs_oper_12z",),
    "aifs": ("aifs_single_12z",),
    "aifs12": ("aifs_single_12z",),
    "aifs-single": ("aifs_single_12z",),
    "aifs_single_12z": ("aifs_single_12z",),
    "aifs-single-12z": ("aifs_single_12z",),
    "aifs18": ("aifs_single_18z",),
    "aifs18z": ("aifs_single_18z",),
    "aifs_single_18z": ("aifs_single_18z",),
    "aifs-single-18z": ("aifs_single_18z",),
    "gfs": ("gfs_18z",),
    "gfs18": ("gfs_18z",),
    "gfs18z": ("gfs_18z",),
    "gfs_18z": ("gfs_18z",),
    "gfs-18z": ("gfs_18z",),
    "gefs": ("gefs_18z",),
    "gefs18": ("gefs_18z",),
    "gefs18z": ("gefs_18z",),
    "gefs_18z": ("gefs_18z",),
    "gefs-18z": ("gefs_18z",),
    "ifs_ens": ("ifs_ens_00z",),
    "ifsens": ("ifs_ens_00z",),
    "ifsens00": ("ifs_ens_00z",),
    "ifs_ens_00z": ("ifs_ens_00z",),
    "ifs-ens-00z": ("ifs_ens_00z",),
    "aifs_ens": ("aifs_ens_12z",),
    "aifsens": ("aifs_ens_12z",),
    "aifsens12": ("aifs_ens_12z",),
    "aifs_ens_12z": ("aifs_ens_12z",),
    "aifs-ens-12z": ("aifs_ens_12z",),
    "aigfs": ("aigfs_12z",),
    "aigfs12": ("aigfs_12z",),
    "aigfs_12z": ("aigfs_12z",),
    "aigfs-12z": ("aigfs_12z",),
}


def _now_utc():
    return datetime.now(UTC)


def today_cst(now=None):
    now = _now_utc() if now is None else now
    return now.astimezone(TODAY_TZ).date()


def default_targets(today):
    """Primary D+1 plus yesterday/today catch-up window (Beijing target days)."""
    return [today - DAY, today, today + DAY]


def parse_group(value):
    key = str(value).strip().lower()
    if key not in GROUP_SOURCES:
        choices = ", ".join(sorted(GROUP_SOURCES))
        raise ValueError(f"Unknown NWP group {value!r}; accepted: {choices}")
    return list(GROUP_SOURCES[key])


def parse_sources(value=None):
    if value is None or not str(value).strip():
        return list(ALL_SOURCES)
    selected = []
    for token in str(value).replace(",", " ").split():
        key = token.strip().lower()
        try:
            canonical = SOURCE_ALIASES[key]
        except KeyError as exc:
            choices = ", ".join(sorted(SOURCE_ALIASES))
            raise ValueError(f"Unknown NWP source {token!r}; accepted: {choices}") from exc
        if isinstance(canonical, str):
            canonical = (canonical,)
        for name in canonical:
            if name not in selected:
                selected.append(name)
    if not selected:
        raise ValueError("No NWP sources selected")
    return selected


def _specs(sources):
    return [SOURCE_REGISTRY[name] for name in sources]


def _create_client():
    import httpx

    return httpx.Client(timeout=45)


def _tile_path(spec, target, lead):
    if spec.backend == "oper":
        return oper.tile_path(target, lead, spec.model)
    return ext.tile_path(target, lead, spec.model)


def _check_wind(spec, row, target, lead):
    if spec.backend == "oper":
        return oper.checked_wind(row, target, lead, spec.model)
    return ext.checked_wind(row, target, lead, spec.model)


def _slot_base(spec, target, lead):
    issued, _, cutoff = day_times(target, spec.cycle)
    return {
        "source": spec.name,
        "model": spec.model,
        "target_day": target.isoformat(),
        "lead": lead,
        "issued_at": issued.isoformat(),
        "cutoff_at": cutoff.isoformat(),
    }


def _received_at_from_path(path):
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
    except OSError:
        return None


def inspect_cached_tile(spec, target, lead):
    """Return (status, row, error): status is ok, missing, late, or invalid."""
    path = _tile_path(spec, target, lead)
    if not path.exists():
        return "missing", None, None
    try:
        raw = json.loads(path.read_bytes())
    except Exception as exc:
        return "invalid", None, f"{path}: {exc}"
    issued, _, cutoff = day_times(target, spec.cycle)
    try:
        modified = datetime.fromisoformat(raw["modified"])
    except (KeyError, TypeError, ValueError):
        modified = None
    if modified is not None and modified > cutoff:
        return "late", raw, f"{path}: modified {modified.isoformat()} exceeds cutoff {cutoff.isoformat()}"
    if modified is not None and modified < issued:
        return "invalid", raw, f"{path}: modified {modified.isoformat()} precedes issue {issued.isoformat()}"
    try:
        _check_wind(spec, raw, target, lead)
    except Exception as exc:
        return "invalid", raw, f"{path}: {exc}"
    return "ok", raw, None


def _cached_record(spec, target, lead, row, path):
    record = _slot_base(spec, target, lead)
    record.update({
        "status": "ok",
        "action": "cached",
        "received_at": _received_at_from_path(path),
        "last_modified_max": row.get("modified"),
        "error": None,
    })
    return record


def _failure_record(spec, target, lead, status, error, modified=None):
    record = _slot_base(spec, target, lead)
    record.update({
        "status": status,
        "action": "rejected" if status == "late" else "none",
        "received_at": None,
        "last_modified_max": modified.isoformat() if isinstance(modified, datetime) else modified,
        "error": error,
    })
    return record


def _is_missing(exc):
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None) == 404


def _attempt_download(client, spec, target, lead, downloader, now_fn):
    try:
        if downloader is not None:
            row = downloader(client, target, lead, spec.model)
        elif spec.backend == "oper":
            row = oper.download(client, target, lead, spec.model)
        else:
            row = ext.download(client, target, lead, spec.model)
        if row is None:
            # Downloader may only write cache; reload and validate.
            path = _tile_path(spec, target, lead)
            row = json.loads(path.read_bytes())
        _check_wind(spec, row, target, lead)
        record = _slot_base(spec, target, lead)
        record.update({
            "status": "ok",
            "action": "downloaded",
            "received_at": now_fn().isoformat(),
            "last_modified_max": row.get("modified"),
            "error": None,
        })
        return record, row
    except oper.LateObjectError as exc:
        return _failure_record(spec, target, lead, "late", str(exc), exc.modified), None
    except Exception as exc:
        if _is_missing(exc):
            return _failure_record(spec, target, lead, "missing", str(exc)), None
        return _failure_record(spec, target, lead, "error", repr(exc)), None


def plan_report(targets, sources, workers, *, mode, today):
    specs = _specs(sources)
    ordered_targets = sorted(set(targets))
    plan = []
    skipped = []
    for spec in specs:
        if spec.skipped:
            skipped.append({
                "source": spec.name,
                "group": spec.group,
                "status": "experimental/skipped",
                "reason": spec.skip_reason,
                "cache": str(spec.cache),
            })
            continue
        for target in ordered_targets:
            issued, _, cutoff = day_times(target, spec.cycle)
            plan.append({
                "source": spec.name,
                "group": spec.group,
                "model": spec.model,
                "cache": str(spec.cache),
                "target_day": target.isoformat(),
                "issued_at": issued.isoformat(),
                "cutoff_at": cutoff.isoformat(),
                "leads": list(spec.leads),
            })
    return {
        "mode": "dry-run",
        "requested_mode": mode,
        "today_cst": today.isoformat() if today else None,
        "targets": [d.isoformat() for d in ordered_targets],
        "sources": [spec.name for spec in specs],
        "workers": workers,
        "plan": plan,
        "skipped_sources": skipped,
    }


def _publish_db(downloaded_rows):
    from windpower.fleet.ifs_oper_store import canonical_bytes, publish_snapshot

    published = {}
    for source_name, rows in sorted(downloaded_rows.items()):
        spec = SOURCE_REGISTRY[source_name]
        if spec.backend != "oper":
            continue
        db_model = "ifs" if spec.model == "ifs" else "aifs-single"
        ordered = sorted(rows, key=lambda item: (item[0], item[1]))
        digest = hashlib.sha256(canonical_bytes(ordered)).hexdigest()
        inserted = publish_snapshot(db_model, digest, ordered)
        published[source_name] = {
            "model": db_model,
            "snapshot": digest,
            "tiles": len(ordered),
            "inserted": inserted,
        }
    return published


def sync_window(
    targets,
    sources=None,
    *,
    workers=3,
    mode="manual",
    today=None,
    primary_target=None,
    dry_run=False,
    write_db=False,
    downloader=None,
    client_factory=None,
    now_fn=None,
):
    """Collect selected sources/target days; cached compliant tiles are skipped."""
    specs = _specs(parse_sources(sources) if not isinstance(sources, (list, tuple)) else sources)
    ordered_targets = sorted(set(targets))
    if not ordered_targets:
        raise ValueError("No target days selected")
    if not 1 <= int(workers) <= 12:
        raise ValueError("workers must be between 1 and 12")
    if dry_run:
        return plan_report(ordered_targets, [spec.name for spec in specs], int(workers),
                           mode=mode, today=today)

    client_factory = _create_client if client_factory is None else client_factory
    now_fn = _now_utc if now_fn is None else now_fn
    run_at = now_fn().isoformat()
    active_specs = [spec for spec in specs if not spec.skipped]
    skipped = [{
        "source": spec.name,
        "group": spec.group,
        "status": "experimental/skipped",
        "reason": spec.skip_reason,
        "cache": str(spec.cache),
    } for spec in specs if spec.skipped]

    jobs = [(spec, target, lead)
            for spec in active_specs for target in ordered_targets for lead in spec.leads]
    records = [None] * len(jobs)
    downloaded_rows: dict[str, list] = {}
    pending = []
    for index, (spec, target, lead) in enumerate(jobs):
        status, row, error = inspect_cached_tile(spec, target, lead)
        if status == "ok":
            path = _tile_path(spec, target, lead)
            records[index] = _cached_record(spec, target, lead, row, path)
        else:
            pending.append((index, spec, target, lead, error))

    if pending:
        client_context = None
        client = None
        try:
            client_context = client_factory()
            client = client_context.__enter__()
        except Exception as exc:
            for index, spec, target, lead, previous in pending:
                records[index] = _failure_record(
                    spec, target, lead, "error", f"HTTP client unavailable: {exc!r}")
            pending = []
        if pending:
            with ThreadPoolExecutor(max_workers=int(workers)) as pool:
                futures = {
                    pool.submit(_attempt_download, client, spec, target, lead,
                                downloader, now_fn): (index, spec, target, lead, previous)
                    for index, spec, target, lead, previous in pending
                }
                for future in as_completed(futures):
                    index, spec, target, lead, previous = futures[future]
                    record, row = future.result()
                    if record["status"] != "ok" and previous:
                        record["error"] = f"{record['error']}; previous: {previous}"
                    records[index] = record
                    if row is not None and spec.backend == "oper":
                        downloaded_rows.setdefault(spec.name, []).append(
                            [target.isoformat(), lead, row])
        if client_context is not None:
            client_context.__exit__(None, None, None)

    slots = sorted(records, key=lambda r: (
        [spec.name for spec in specs].index(r["source"]), r["target_day"], r["lead"]))
    counts = {"ok": 0, "late": 0, "missing": 0, "error": 0,
              "downloaded": 0, "cached": 0}
    for slot in slots:
        counts[slot["status"]] += 1
        if slot["action"] in ("downloaded", "cached"):
            counts[slot["action"]] += 1
    required_names = [spec.name for spec in specs if spec.required and not spec.skipped]
    primary_complete = None
    if primary_target is not None and required_names:
        primary_day = primary_target.isoformat()
        expected = sum(len(SOURCE_REGISTRY[name].leads) for name in required_names)
        ok = sum(1 for slot in slots if slot["target_day"] == primary_day
                 and slot["source"] in required_names and slot["status"] == "ok")
        primary_complete = ok == expected
    summary = {
        "run_at": run_at,
        "mode": mode,
        "today_cst": today.isoformat() if today else None,
        "primary_target": primary_target.isoformat() if primary_target else None,
        "primary_complete": primary_complete,
        "sources": [spec.name for spec in specs],
        "skipped_sources": skipped,
        "targets": [target.isoformat() for target in ordered_targets],
        "workers": int(workers),
        "counts": counts,
        "slots": slots,
    }
    sync_dir = Path(SYNC_DIR)
    sync_dir.mkdir(parents=True, exist_ok=True)
    with (sync_dir / STATUS_NAME).open("a", encoding="utf-8") as handle:
        for slot in slots:
            line = {"run_at": run_at, "mode": mode, **slot}
            handle.write(json.dumps(line, ensure_ascii=False, allow_nan=False) + "\n")
    if write_db and downloaded_rows:
        summary["db"] = _publish_db(downloaded_rows)
    latest_path = sync_dir / LATEST_NAME
    tmp = latest_path.with_name(latest_path.name + ".part")
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(latest_path)
    return summary


def _source_health_report(spec, target):
    issued, _, cutoff = day_times(target, spec.cycle)
    ok_leads, missing, late, invalid, errors, modified_values = [], [], [], [], [], []
    for lead in spec.leads:
        status, row, error = inspect_cached_tile(spec, target, lead)
        if status == "ok":
            ok_leads.append(lead)
            modified_values.append(row["modified"])
        elif status == "missing":
            missing.append(lead)
        elif status == "late":
            late.append(lead)
            errors.append(error)
        else:
            invalid.append(lead)
            errors.append(error)
    complete = not (missing or late or invalid) and len(ok_leads) == len(spec.leads)
    return {
        "source": spec.name,
        "group": spec.group,
        "model": spec.model,
        "cycle": spec.cycle,
        "issued_at": issued.isoformat(),
        "cutoff_at": cutoff.isoformat(),
        "expected_leads": list(spec.leads),
        "ok_leads": ok_leads,
        "missing_leads": missing,
        "late_leads": late,
        "invalid_leads": invalid,
        "complete": complete,
        "last_modified_max": max(modified_values) if modified_values else None,
        "errors": errors,
    }


def health_report(today):
    target = today + DAY
    specs = [SOURCE_REGISTRY[name] for name in P0_SOURCES if SOURCE_REGISTRY[name].required]
    _, _, common_cutoff = day_times(target, 12)
    source_reports = [_source_health_report(spec, target) for spec in specs]
    expected_slots = sum(len(spec.leads) for spec in specs)
    complete_slots = sum(len(report["ok_leads"]) for report in source_reports)
    p0_healthy = all(report["complete"] for report in source_reports)

    extended_reports = []
    for name in P1_SOURCES + P2_SOURCES:
        spec = SOURCE_REGISTRY[name]
        if spec.skipped:
            continue
        extended_reports.append(_source_health_report(spec, target))
    skipped_reports = [{
        "source": name,
        "group": SOURCE_REGISTRY[name].group,
        "status": "experimental/skipped",
        "reason": SOURCE_REGISTRY[name].skip_reason,
    } for name in SOURCE_REGISTRY if SOURCE_REGISTRY[name].skipped]
    extended_complete = all(report["complete"] for report in extended_reports)
    return {
        "today_cst": today.isoformat(),
        "target_day": target.isoformat(),
        "cutoff_at": common_cutoff.isoformat(),
        "healthy": p0_healthy,
        "p0_healthy": p0_healthy,
        "expected_slots": expected_slots,
        "complete_slots": complete_slots,
        "sources": source_reports,
        "extended_summary": {
            "target_day": target.isoformat(),
            "total_sources": len(extended_reports),
            "complete_sources": sum(1 for report in extended_reports if report["complete"]),
            "complete": extended_complete,
            "all_complete": extended_complete,
            "sources": extended_reports,
            "skipped_sources": skipped_reports,
        },
    }

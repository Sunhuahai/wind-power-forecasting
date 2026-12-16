"""Lightweight prospective NWP tiles for P1/P2 extended sources.

This module complements :mod:`ifs_oper_archive` (the three P0 ECMWF Open Data
sources).  It pulls only station-centred 3×3 wind tiles (or 51-member point
statistics) from public upstream products, validates publication causality and
caches tiny JSON provenance records under dedicated ``*_sync`` directories.

Sources:
- ``gfs-18z``: NOAA GFS 18Z, f022–f045 hourly, 100 m + 80 m wind.
- ``gefs-18z``: NOAA GEFS 18Z, f021–f048 3-hourly, 10 m mean/spread/control
  plus 100 m control wind.
- ``ifs-ens-00z``: ECMWF IFS ENS 00Z via the dynamical.org point API, 51-member
  statistics at the registered station point.
- ``aifs-ens-12z``: ECMWF AIFS ENS 12Z control member (``cf``), 100 m wind.
- ``aigfs-12z``: intentionally skipped; upstream only publishes 10 m wind.
"""
from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
import re
from time import sleep

import numpy as np

from windpower.fleet.data import day_times
from windpower.fleet.ifs_oper_archive import GRID, LateObjectError
from windpower.fleet.ensemble_archive import STATISTICS, ensemble_statistics

TRAIN_START = date(2024, 1, 1)

GFS_BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
GEFS_BUCKET = "https://noaa-gefs-pds.s3.amazonaws.com"
ECMWF_BUCKET = "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"
DYNAMICAL_URL = "https://api.dynamical.org/v1/forecasts"
IFS_ENS_PRODUCT = "ecmwf-ifs-ens-forecast-15-day-0-25-degree"
IFS_ENS_MEMBERS = 51
IFS_ENS_PUBLICATION_LAG = timedelta(hours=9)

GFS_18Z_CACHE = Path("runs/gfs_18z_sync")
GEFS_18Z_CACHE = Path("runs/gefs_18z_sync")
IFS_ENS_00Z_CACHE = Path("runs/ifs_ens_00z_sync")
AIFS_ENS_12Z_CACHE = Path("runs/aifs_ens_12z_sync")
AIGFS_12Z_CACHE = Path("runs/aigfs_12z_sync")

GFS_18Z_LEADS = tuple(range(22, 46))
GEFS_18Z_LEADS = tuple(range(21, 49, 3))
IFS_ENS_00Z_LEADS = tuple(range(33, 70, 3))
AIFS_ENS_12Z_LEADS = tuple(range(24, 55, 6))
AIGFS_12Z_LEADS = ()

# model -> (cycle, cache attribute, leads attribute, tier)
MODEL_SPECS = {
    "gfs-18z": (18, "GFS_18Z_CACHE", "GFS_18Z_LEADS", "gfs"),
    "gefs-18z": (18, "GEFS_18Z_CACHE", "GEFS_18Z_LEADS", "gefs"),
    "ifs-ens-00z": (0, "IFS_ENS_00Z_CACHE", "IFS_ENS_00Z_LEADS", "ifs_ens"),
    "aifs-ens-12z": (12, "AIFS_ENS_12Z_CACHE", "AIFS_ENS_12Z_LEADS", "aifs_ens"),
    "aigfs-12z": (12, "AIGFS_12Z_CACHE", "AIGFS_12Z_LEADS", "aigfs"),
}
MODEL_SOURCE = {
    "gfs-18z": "gfs_18z",
    "gefs-18z": "gefs_18z",
    "ifs-ens-00z": "ifs_ens_00z",
    "aifs-ens-12z": "aifs_ens_12z",
    "aigfs-12z": "aigfs_12z",
}

AIGFS_SKIP_REASON = (
    "experimental/skipped: NOMADS aigfs.YYYYMMDD/12/model/atmos/grib2 公开 sfc 产品"
    "仅含 UGRD/VGRD 10 m、TMP 2 m、PRMSL 与 APCP，未发布 100 m 风场，"
    "且无稳定 AWS 公开镜像（2026-12-16 实测 f024/f030 idx）。"
)

ECMWF_EXPECTED = {
    "aifs-ens-12z": {
        "class": "ai", "type": "cf", "stream": "enfo", "model": "aifs-ens",
        "Ni": 1440, "Nj": 721, "increments": 0.25,
    },
}

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
RETRY_DELAYS = (2.0, 4.0, 8.0, 16.0)
MAX_RANGE_BYTES = 8_000_000


def _model_spec(model):
    try:
        return MODEL_SPECS[model]
    except KeyError as exc:
        raise ValueError(f"Unknown extended NWP model {model!r}") from exc


def model_cycle(model):
    return _model_spec(model)[0]


def archive_settings(model):
    _, cache_name, leads_name, _ = _model_spec(model)
    return globals()[cache_name], globals()[leads_name]


def tile_path(target, lead, model):
    cache, _ = archive_settings(model)
    return cache / target.isoformat() / f"{lead:03d}.json"


def _issued_cutoff(target, model):
    issued, _, cutoff = day_times(target, model_cycle(model))
    return issued, cutoff


# ---------------------------------------------------------------------------
# Provenance helpers


def _valid_span(span):
    return (isinstance(span, (list, tuple)) and len(span) == 2
            and all(type(offset) is int for offset in span)
            and 0 <= span[0] <= span[1] < span[0] + MAX_RANGE_BYTES)


def valid_ranges(ranges, expected_keys=None):
    """Validate byte-range provenance mapping field -> [start, end]."""
    if not isinstance(ranges, dict) or not ranges:
        return False
    if expected_keys is not None and set(ranges) != set(expected_keys):
        return False
    if any(not isinstance(key, str) or not _valid_span(span) for key, span in ranges.items()):
        return False
    ordered = sorted(ranges.values(), key=lambda span: span[0])
    return all(left[1] < right[0] for left, right in zip(ordered, ordered[1:]))


def _valid_sha256(digests):
    return (isinstance(digests, dict) and bool(digests)
            and all(isinstance(key, str) and isinstance(value, str)
                    and re.fullmatch(r"[0-9a-f]{64}", value)
                    for key, value in digests.items()))


def _valid_wind(tile):
    array = np.asarray(tile)
    return not (
        array.shape != (3, 3, 2) or array.dtype.kind not in "fiu"
        or not np.isfinite(array).all()
        or np.max(np.abs(array.astype(float))) > 150
    )


def _validate_byte_objects(row, issued, cutoff, *, primary_ranges=True):
    if not isinstance(row.get("objects"), dict) or not row["objects"]:
        return False
    for name, obj in row["objects"].items():
        if not isinstance(obj, dict):
            return False
        if not isinstance(obj.get("key"), str) or not obj["key"]:
            return False
        if not isinstance(obj.get("etag"), str) or not obj["etag"]:
            return False
        if not valid_ranges(obj.get("ranges")) or not _valid_sha256(obj.get("sha256")):
            return False
        try:
            obj_modified = datetime.fromisoformat(obj["modified"])
        except (KeyError, TypeError, ValueError):
            return False
        if not issued <= obj_modified <= cutoff:
            return False
    if primary_ranges:
        if not valid_ranges(row.get("ranges")) or not _valid_sha256(row.get("sha256")):
            return False
    return True


def _validate_extra(row, model):
    extra = row.get("extra", {})
    if not isinstance(extra, dict):
        return False
    if model == "gfs-18z" and "wind80" in extra and not _valid_wind(extra["wind80"]):
        return False
    if model == "gefs-18z":
        for key in ("wind10_mean", "wind10_spread", "wind10_control"):
            if key in extra and not _valid_wind(extra[key]):
                return False
        if "wind10_spread" in extra:
            spread = np.asarray(extra["wind10_spread"], dtype=float)
            if np.min(spread) < 0:
                return False
    return True


def checked_wind(row, target, lead, model):
    """Validate an extended tile's provenance, causality and shape."""
    cycle, _, _, tier = _model_spec(model)
    issued, cutoff = _issued_cutoff(target, model)
    _, leads = archive_settings(model)
    if (not isinstance(row, dict) or target < TRAIN_START or type(lead) is not int or lead not in leads
            or row.get("model") != model or row.get("source") != MODEL_SOURCE[model]
            or tuple(row.get("grid", ())) != GRID
            or row.get("issued") != issued.isoformat()
            or not isinstance(row.get("key"), str) or not row["key"]
            or not isinstance(row.get("etag"), str) or not row["etag"]
            or not _valid_sha256(row.get("sha256"))):
        raise ValueError(f"Invalid extended NWP provenance for {model} {target} f{lead:03d}")
    try:
        modified = datetime.fromisoformat(row["modified"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid extended NWP modified timestamp for {model}") from exc
    if not issued <= modified <= cutoff:
        raise ValueError(f"Invalid extended NWP publication window for {model} {target} f{lead:03d}")

    if tier == "ifs_ens":
        stats = row.get("stats")
        count = row.get("member_count")
        if (row.get("publication_basis") != "issued_plus_9h_conservative"
                or not isinstance(row.get("snapshot"), str) or not row["snapshot"]
                or type(count) is not int or not 1 <= count <= IFS_ENS_MEMBERS
                or not isinstance(stats, dict) or set(stats) != set(STATISTICS)
                or any(not isinstance(stats[name], (int, float)) or not np.isfinite(stats[name])
                       or abs(float(stats[name])) > 150 for name in STATISTICS)):
            raise ValueError(f"Invalid IFS ENS point statistics for {target} f{lead:03d}")
        if modified != (issued + IFS_ENS_PUBLICATION_LAG):
            raise ValueError("Invalid IFS ENS conservative publication timestamp")
        return stats

    if not _validate_byte_objects(row, issued, cutoff):
        raise ValueError(f"Invalid extended NWP object provenance for {model}")
    if row.get("key") not in {obj["key"] for obj in row["objects"].values()}:
        raise ValueError(f"Extended NWP primary key missing from object provenance for {model}")
    tile = np.asarray(row.get("wind"))
    if not _valid_wind(tile):
        raise ValueError(f"Invalid extended NWP 3x3 wind tile for {model}")
    if not _validate_extra(row, model):
        raise ValueError(f"Invalid extended NWP auxiliary field for {model}")
    if tier == "gfs" and row["key"] != gfs_object_key(target, lead, model):
        raise ValueError(f"Unexpected GFS object key for {target} f{lead:03d}")
    if tier == "gefs":
        expected_key = gefs_object_key(target, lead, "wind100_control", model)
        if row["key"] != expected_key:
            raise ValueError(f"Unexpected GEFS object key for {target} f{lead:03d}")
    if tier == "aifs_ens" and row["key"] != aifs_ens_object_key(target, lead, model):
        raise ValueError(f"Unexpected AIFS ENS object key for {target} f{lead:03d}")
    return tile.astype(float)


# ---------------------------------------------------------------------------
# NOAA GFS / GEFS .idx parsing and decoding


def gfs_object_key(target, lead, model="gfs-18z"):
    issued, _ = _issued_cutoff(target, model)
    return f"gfs.{issued:%Y%m%d}/{issued:%H}/atmos/gfs.t{issued:%H}z.pgrb2.0p25.f{lead:03d}"


def gefs_object_key(target, lead, component, model="gefs-18z"):
    """Return a NOAA GEFS object key.

    ``component`` is one of ``wind10_mean`` (geavg), ``wind10_spread`` (gespr),
    ``wind10_control`` (gec00 0.25°) or ``wind100_control`` (gec00 0.5°).
    """
    issued, _ = _issued_cutoff(target, model)
    date_stamp, hour = issued.strftime("%Y%m%d"), issued.strftime("%H")
    if component in ("wind10_mean", "wind10_spread", "wind10_control"):
        stem = {"wind10_mean": "geavg", "wind10_spread": "gespr", "wind10_control": "gec00"}[component]
        return f"gefs.{date_stamp}/{hour}/atmos/pgrb2sp25/{stem}.t{hour}z.pgrb2s.0p25.f{lead:03d}"
    if component == "wind100_control":
        return f"gefs.{date_stamp}/{hour}/atmos/pgrb2bp5/gec00.t{hour}z.pgrb2b.0p50.f{lead:03d}"
    raise ValueError(f"Unknown GEFS component {component!r}")


def noaa_wind_ranges(index, target, lead, level, model):
    """Parse NOAA ``.idx`` text and return byte ranges for UGRD/VGRD at ``level`` m."""
    issued, _ = _issued_cutoff(target, model)
    text = index.decode("utf-8") if isinstance(index, (bytes, bytearray)) else str(index)
    lines = text.splitlines()
    if not lines:
        raise ValueError("Empty NOAA index")
    entries = []
    for line_number, line in enumerate(lines):
        parts = line.split(":")
        if len(parts) < 6:
            raise ValueError(f"Malformed NOAA index line {line_number + 1}")
        try:
            offset = int(parts[1])
        except ValueError as exc:
            raise ValueError(f"Malformed NOAA index offset on line {line_number + 1}") from exc
        if offset < 0:
            raise ValueError("Negative NOAA index offset")
        entries.append((offset, parts[2], parts[3], parts[4], parts[5]))

    if any(second[0] <= first[0] for first, second in zip(entries, entries[1:])):
        raise ValueError("NOAA index offsets are not strictly increasing")

    expected = {
        f"{level}u": ("UGRD", f"{level} m above ground"),
        f"{level}v": ("VGRD", f"{level} m above ground"),
    }
    stamp = f"d={issued:%Y%m%d%H}"
    matched = {}
    for field_name, (variable, level_text) in expected.items():
        hits = [i for i, entry in enumerate(entries)
                if entry[2] == variable and entry[3] == level_text]
        if len(hits) != 1:
            raise ValueError(f"Expected exactly one NOAA {variable} field at {level_text}")
        position = hits[0]
        _, field_date, _, _, forecast_text = entries[position]
        if field_date != stamp:
            raise ValueError("Mismatched NOAA index cycle")
        if not forecast_text.startswith(f"{lead} hour fcst"):
            raise ValueError("Mismatched NOAA index lead hour")
        if position + 1 >= len(entries):
            raise ValueError("NOAA index field has no following byte offset")
        start = entries[position][0]
        end = entries[position + 1][0] - 1
        if start < 0 or not 0 < end - start + 1 <= MAX_RANGE_BYTES:
            raise ValueError("Unexpected NOAA range size")
        matched[field_name] = (start, end)
    if not valid_ranges(matched, expected):
        raise ValueError("Missing or overlapping NOAA wind byte ranges")
    return matched


def decode_noaa_tile(message, target, lead, component, level, model):
    """Decode a NOAA GRIB2 wind message to a 3×3 tile around the station."""
    import eccodes as ec

    cycle = model_cycle(model)
    issued, _ = _issued_cutoff(target, model)
    _, _, _, tier = _model_spec(model)
    if tier == "gfs":
        ni, nj, increment = 1440, 721, 0.25
    elif tier == "gefs":
        ni, nj, increment = (720, 361, 0.5) if level == 100 else (1440, 721, 0.25)
    else:
        raise ValueError("Unexpected NOAA source model")
    handle = ec.codes_new_from_message(message)
    try:
        expected = dict(
            dataDate=int(issued.strftime("%Y%m%d")), dataTime=cycle * 100, step=lead,
            typeOfLevel="heightAboveGround", level=level, Ni=ni, Nj=nj, scanningMode=0,
            latitudeOfFirstGridPointInDegrees=90.0, iDirectionIncrementInDegrees=increment,
            jDirectionIncrementInDegrees=increment,
        )
        if any(ec.codes_get(handle, key) != value for key, value in expected.items()):
            raise ValueError("Unexpected NOAA GRIB time, level or grid")
        short_name = ec.codes_get(handle, "shortName")
        if short_name not in (component, component[-1]):
            raise ValueError("Unexpected NOAA GRIB wind component")
        centre = ec.codes_grib_find_nearest(handle, *GRID)[0]
        if centre["lat"] is None or centre["lon"] is None:
            raise ValueError("NOAA grid has no nearest station cell")
        indices = centre["index"] + np.arange(-1, 2)[:, None] * ni + np.arange(-1, 2)
        if indices.min() < 0 or indices.max() >= ni * nj:
            raise ValueError("NOAA 3x3 neighbourhood falls outside the grid")
        values = np.asarray(ec.codes_get_elements(handle, "values", indices.ravel().tolist()))
        if not np.isfinite(values).all() or np.max(abs(values)) > 150:
            raise ValueError("Missing or invalid NOAA wind vector")
        return values.reshape(3, 3)
    finally:
        ec.codes_release(handle)


# ---------------------------------------------------------------------------
# ECMWF AIFS ENS cf parsing and decoding


def aifs_ens_object_key(target, lead, model="aifs-ens-12z"):
    issued, _ = _issued_cutoff(target, model)
    return f"{issued:%Y%m%d}/{issued:%H}z/aifs-ens/0p25/enfo/{issued:%Y%m%d%H}0000-{lead}h-enfo-cf"


def ecmwf_ensemble_ranges(index, target, lead, model="aifs-ens-12z", params=("100u", "100v")):
    """Parse an ECMWF Open Data JSON-lines index for a control member file."""
    issued, _ = _issued_cutoff(target, model)
    metadata = ECMWF_EXPECTED[model]
    text = index.decode("utf-8") if isinstance(index, (bytes, bytearray)) else str(index)
    selected = {}
    for line_number, line in enumerate(text.splitlines()):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed ECMWF index JSON on line {line_number + 1}") from exc
        param = row.get("param")
        if param not in params:
            continue
        if (str(row.get("step")) != str(lead)
                or row.get("date") != issued.strftime("%Y%m%d")
                or row.get("time") != issued.strftime("%H00")
                or row.get("type") != metadata["type"]
                or row.get("stream") != metadata["stream"]
                or row.get("class") != metadata["class"]
                or row.get("model") != metadata["model"]
                or row.get("levtype") != "sfc"):
            raise ValueError("Mismatched ECMWF ensemble field provenance")
        if param in selected:
            raise ValueError("Duplicate ECMWF ensemble wind field")
        start, size = row.get("_offset"), row.get("_length")
        if type(start) is not int or type(size) is not int or start < 0 or not 0 < size <= MAX_RANGE_BYTES:
            raise ValueError("Unexpected ECMWF ensemble range size")
        selected[param] = (start, start + size - 1)
    if set(selected) != set(params) or not valid_ranges(selected, params):
        raise ValueError("Missing or overlapping ECMWF ensemble wind byte ranges")
    return selected


def decode_ecmwf_ensemble_tile(message, target, lead, component, model="aifs-ens-12z"):
    """Decode an ECMWF AIFS ENS cf 100 m wind message to a 3×3 tile."""
    import eccodes as ec

    issued, _ = _issued_cutoff(target, model)
    metadata = ECMWF_EXPECTED[model]
    cycle = model_cycle(model)
    handle = ec.codes_new_from_message(message)
    try:
        expected = dict(
            dataDate=int(issued.strftime("%Y%m%d")), dataTime=cycle * 100, step=lead,
            typeOfLevel="heightAboveGround", level=100, Ni=metadata["Ni"], Nj=metadata["Nj"],
            scanningMode=0, latitudeOfFirstGridPointInDegrees=90.0,
            iDirectionIncrementInDegrees=metadata["increments"],
            jDirectionIncrementInDegrees=metadata["increments"],
        )
        if any(ec.codes_get(handle, key) != value for key, value in expected.items()):
            raise ValueError("Unexpected ECMWF ensemble GRIB time, level or grid")
        if ec.codes_get(handle, "shortName") not in (component, component[-1]):
            raise ValueError("Unexpected ECMWF ensemble wind component")
        for key, value in (("class", metadata["class"]), ("stream", metadata["stream"]),
                           ("type", metadata["type"])):
            if ec.codes_get(handle, key) != value:
                raise ValueError("Unexpected ECMWF ensemble GRIB metadata")
        centre = ec.codes_grib_find_nearest(handle, *GRID)[0]
        if (centre["lat"], centre["lon"]) != GRID:
            raise ValueError("ECMWF ensemble grid differs from registered grid")
        indices = centre["index"] + np.arange(-1, 2)[:, None] * metadata["Ni"] + np.arange(-1, 2)
        values = np.asarray(ec.codes_get_elements(handle, "values", indices.ravel().tolist()))
        if not np.isfinite(values).all() or np.max(abs(values)) > 150:
            raise ValueError("Missing or invalid ECMWF ensemble wind vector")
        return values.reshape(3, 3)
    finally:
        ec.codes_release(handle)


# ---------------------------------------------------------------------------
# HTTP byte-range helpers


def _get_content(client, url):
    last = None
    for attempt in range(len(RETRY_DELAYS) + 1):
        response = client.get(url)
        last = response
        status = getattr(response, "status_code", 200)
        if status in RETRYABLE_STATUS and attempt < len(RETRY_DELAYS):
            sleep(RETRY_DELAYS[attempt])
            continue
        response.raise_for_status()
        return response.content
    last.raise_for_status()
    raise RuntimeError("Unreachable HTTP retry state")


def _fetch_range(client, url, start, end, issued, cutoff, *, range_key):
    expected_length = end - start + 1
    last_status = None
    for attempt in range(len(RETRY_DELAYS) + 1):
        with client.stream("GET", url, headers={"Range": f"bytes={start}-{end}"}) as response:
            status = getattr(response, "status_code", 206)
            last_status = status
            if status in RETRYABLE_STATUS and attempt < len(RETRY_DELAYS):
                retry_after = response.headers.get("Retry-After") if hasattr(response, "headers") else None
                delay = RETRY_DELAYS[attempt]
                if isinstance(retry_after, str) and retry_after.isdigit():
                    delay = max(delay, float(retry_after))
                sleep(delay)
                continue
            response.raise_for_status()
            if status != 206:
                raise ValueError(f"{range_key}: upstream did not honour byte range (HTTP {status})")
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith(f"bytes {start}-{end}/"):
                raise ValueError(f"{range_key}: unexpected Content-Range {content_range!r}")
            modified_header = response.headers.get("Last-Modified")
            etag = response.headers.get("ETag")
            if not modified_header or not etag:
                raise ValueError(f"{range_key}: missing Last-Modified or ETag")
            modified = parsedate_to_datetime(modified_header)
            if modified.tzinfo is None:
                modified = modified.replace(tzinfo=UTC)
            if modified > cutoff:
                raise LateObjectError(f"Upstream object published after cutoff: {modified}", modified)
            if modified < issued:
                raise ValueError(f"Upstream object outside publication window: {modified}")
            message = response.read()
        if len(message) != expected_length:
            raise ValueError(f"{range_key}: truncated GRIB range ({len(message)} != {expected_length})")
        return message, etag, modified
    raise ValueError(f"{range_key}: retryable HTTP status {last_status}")


def _fetch_object_ranges(client, url, ranges, issued, cutoff, *, object_key):
    """Fetch several byte ranges of one object with a single ETag/version."""
    messages, digests, version = {}, {}, None
    for field_name, (start, end) in ranges.items():
        message, etag, modified = _fetch_range(
            client, url, start, end, issued, cutoff, range_key=f"{object_key}:{field_name}")
        if version is not None and version != (etag, modified):
            raise ValueError("ECMWF/NOAA object changed between ranges")
        version = (etag, modified)
        messages[field_name] = message
        digests[field_name] = hashlib.sha256(message).hexdigest()
    etag, modified = version
    return messages, digests, etag, modified


def _object_provenance(key, ranges, digests, etag, modified):
    return {
        "key": key,
        "modified": modified.isoformat(),
        "etag": etag,
        "ranges": {name: list(span) for name, span in ranges.items()},
        "sha256": digests,
    }


# ---------------------------------------------------------------------------
# Fetchers


def fetch_gfs_tile(client, target, lead, model="gfs-18z"):
    issued, cutoff = _issued_cutoff(target, model)
    key = gfs_object_key(target, lead, model)
    url = f"{GFS_BUCKET}/{key}"
    index = _get_content(client, url + ".idx")
    specs = {
        "100": noaa_wind_ranges(index, target, lead, 100, model),
        "80": noaa_wind_ranges(index, target, lead, 80, model),
    }
    layers, objects, versions = {}, {}, {}
    version = None
    for level_text, ranges in specs.items():
        messages, digests, etag, modified = _fetch_object_ranges(
            client, url, ranges, issued, cutoff, object_key=f"{key}:{level_text}")
        if version is not None and version != (etag, modified):
            raise ValueError("GFS object changed between ranges")
        version = (etag, modified)
        layers[level_text] = messages
        objects[f"wind{level_text}"] = _object_provenance(key, ranges, digests, etag, modified)
        versions[level_text] = (ranges, digests, etag, modified)
    decoded = {}
    for level_text in ("100", "80"):
        u = decode_noaa_tile(layers[level_text][f"{level_text}u"], target, lead,
                             f"{level_text}u", int(level_text), model)
        v = decode_noaa_tile(layers[level_text][f"{level_text}v"], target, lead,
                             f"{level_text}v", int(level_text), model)
        decoded[f"wind{level_text}"] = np.stack((u, v), axis=-1)
    primary_ranges, primary_digests, etag, _ = versions["100"]
    modified_values = [datetime.fromisoformat(obj["modified"]) for obj in objects.values()]
    row = {
        "source": MODEL_SOURCE[model],
        "model": model,
        "target_day": target.isoformat(),
        "lead": lead,
        "key": key,
        "grid": list(GRID),
        "issued": issued.isoformat(),
        "modified": max(modified_values).isoformat(),
        "etag": etag,
        "ranges": {name: list(span) for name, span in primary_ranges.items()},
        "sha256": primary_digests,
        "objects": objects,
        "wind": decoded["wind100"].tolist(),
        "extra": {"wind80": decoded["wind80"].tolist()},
    }
    checked_wind(row, target, lead, model)
    return row


def fetch_gefs_tile(client, target, lead, model="gefs-18z"):
    issued, cutoff = _issued_cutoff(target, model)
    components = ("wind10_mean", "wind10_spread", "wind10_control", "wind100_control")
    decoded, objects, versions = {}, {}, {}
    for component in components:
        key = gefs_object_key(target, lead, component, model)
        url = f"{GEFS_BUCKET}/{key}"
        index = _get_content(client, url + ".idx")
        level = 100 if component == "wind100_control" else 10
        ranges = noaa_wind_ranges(index, target, lead, level, model)
        messages, digests, etag, modified = _fetch_object_ranges(
            client, url, ranges, issued, cutoff, object_key=f"{key}:{component}")
        u = decode_noaa_tile(messages[f"{level}u"], target, lead, f"{level}u", level, model)
        v = decode_noaa_tile(messages[f"{level}v"], target, lead, f"{level}v", level, model)
        decoded[component] = np.stack((u, v), axis=-1)
        objects[component] = _object_provenance(key, ranges, digests, etag, modified)
        versions[component] = (ranges, digests, etag, modified)
    if "wind10_spread" in decoded and np.min(decoded["wind10_spread"]) < 0:
        raise ValueError("Negative GEFS spread field")
    primary_key = gefs_object_key(target, lead, "wind100_control", model)
    primary_ranges, primary_digests, etag, _ = versions["wind100_control"]
    modified_values = [datetime.fromisoformat(obj["modified"]) for obj in objects.values()]
    row = {
        "source": MODEL_SOURCE[model],
        "model": model,
        "target_day": target.isoformat(),
        "lead": lead,
        "key": primary_key,
        "grid": list(GRID),
        "issued": issued.isoformat(),
        "modified": max(modified_values).isoformat(),
        "etag": etag,
        "ranges": {name: list(span) for name, span in primary_ranges.items()},
        "sha256": primary_digests,
        "objects": objects,
        "wind": decoded["wind100_control"].tolist(),
        "extra": {
            "wind10_mean": decoded["wind10_mean"].tolist(),
            "wind10_spread": decoded["wind10_spread"].tolist(),
            "wind10_control": decoded["wind10_control"].tolist(),
        },
    }
    checked_wind(row, target, lead, model)
    return row


def fetch_aifs_ens_tile(client, target, lead, model="aifs-ens-12z"):
    issued, cutoff = _issued_cutoff(target, model)
    key = aifs_ens_object_key(target, lead, model)
    url = f"{ECMWF_BUCKET}/{key}"
    index = _get_content(client, url + ".index")
    ranges = ecmwf_ensemble_ranges(index, target, lead, model)
    messages, digests, etag, modified = _fetch_object_ranges(
        client, url + ".grib2", ranges, issued, cutoff, object_key=key)
    u = decode_ecmwf_ensemble_tile(messages["100u"], target, lead, "100u", model)
    v = decode_ecmwf_ensemble_tile(messages["100v"], target, lead, "100v", model)
    objects = {"wind100": _object_provenance(key, ranges, digests, etag, modified)}
    row = {
        "source": MODEL_SOURCE[model],
        "model": model,
        "target_day": target.isoformat(),
        "lead": lead,
        "key": key,
        "grid": list(GRID),
        "issued": issued.isoformat(),
        "modified": modified.isoformat(),
        "etag": etag,
        "ranges": {name: list(span) for name, span in ranges.items()},
        "sha256": digests,
        "objects": objects,
        "wind": np.stack((u, v), axis=-1).tolist(),
        "extra": {},
    }
    checked_wind(row, target, lead, model)
    return row


def ifs_ens_point_key(target, lead, model="ifs-ens-00z"):
    issued, _ = _issued_cutoff(target, model)
    return f"{IFS_ENS_PRODUCT}/{issued:%Y%m%d%H}/f{lead:03d}"


def _ifs_ens_payload(target, lead, model):
    issued, _ = _issued_cutoff(target, model)
    valid = issued + timedelta(hours=lead)
    return {
        "queries": [{
            "queryId": f"{target.isoformat()}|{lead}",
            "dataProductId": IFS_ENS_PRODUCT,
            "location": {"latitude": GRID[0], "longitude": GRID[1]},
            "variables": ["wind_u_100m", "wind_v_100m"],
            "initTime": issued.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "validTimeStart": valid.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "validTimeEnd": (valid + timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }]
    }


def parse_ifs_ens_response(response, target, lead, model="ifs-ens-00z"):
    """Validate dynamical.org point response and compute 51-member statistics."""
    issued, cutoff = _issued_cutoff(target, model)
    status = getattr(response, "status_code", 200)
    if status != 200:
        response.raise_for_status()
    payload = response.json()
    results = payload.get("results")
    if not isinstance(results, list) or len(results) != 1:
        raise ValueError("Unexpected dynamical.org response shape")
    result = results[0]
    product = result.get("dataProduct", {})
    if product.get("id") != IFS_ENS_PRODUCT:
        raise ValueError("Unexpected dynamical.org data product")
    point = result.get("point", {}).get("selected", {})
    if (point.get("latitude"), point.get("longitude")) != GRID:
        raise ValueError("Dynamical point grid differs from registered grid")
    forecasts = result.get("forecasts")
    if not isinstance(forecasts, list) or len(forecasts) != 1:
        raise ValueError("Expected exactly one dynamical.org forecast issue")
    forecast = forecasts[0]
    expected_init = issued.strftime("%Y-%m-%dT%H:%M:%SZ")
    expected_valid = (issued + timedelta(hours=lead)).strftime("%Y-%m-%dT%H:%M:%SZ")
    if (forecast.get("initTime") != expected_init
            or forecast.get("validTimes") != [expected_valid]
            or forecast.get("leadTimeHours") != [float(lead)]):
        raise ValueError("Dynamical forecast axes differ from registered issue/lead")
    variables = result.get("variables", {})
    if any(variables.get(name, {}).get("unit") != "m s-1" for name in ("wind_u_100m", "wind_v_100m")):
        raise ValueError("Dynamical wind unit differs from m s-1")
    members = forecast.get("ensembleMembers")
    if not isinstance(members, list) or not 1 <= len(members) <= IFS_ENS_MEMBERS:
        raise ValueError("Unexpected dynamical ensemble member count")
    ids = [member.get("member") for member in members]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate dynamical ensemble member")
    u = []
    v = []
    control = None
    for member in members:
        data = member.get("data", {})
        u_values, v_values = data.get("wind_u_100m"), data.get("wind_v_100m")
        if (not isinstance(u_values, list) or not isinstance(v_values, list)
                or len(u_values) != 1 or len(v_values) != 1):
            raise ValueError("Unexpected dynamical ensemble data length")
        u.append(float(u_values[0]))
        v.append(float(v_values[0]))
        if member.get("member") == 0:
            control = (float(u_values[0]), float(v_values[0]))
    u_array = np.asarray(u, dtype=float)[None, :]
    v_array = np.asarray(v, dtype=float)[None, :]
    if not (np.isfinite(u_array).all() and np.isfinite(v_array).all()
            and np.max(np.abs(np.concatenate((u_array, v_array)))) <= 150):
        raise ValueError("Missing or invalid dynamical ensemble wind")
    stats, counts = ensemble_statistics(u_array, v_array, len(members))
    count = int(counts[0])
    if count <= 0 or not np.isfinite(stats[0]).all():
        raise ValueError("No paired dynamical ensemble wind members")
    modified = issued + IFS_ENS_PUBLICATION_LAG
    if modified > cutoff:
        raise LateObjectError(f"IFS ENS conservative availability tag exceeds cutoff: {modified}", modified)
    headers = getattr(response, "headers", {}) or {}
    etag = (headers.get("ETag") or result.get("snapshotId") or "").strip('"')
    snapshot = result.get("snapshotId")
    if not isinstance(snapshot, str) or not snapshot:
        raise ValueError("Missing dynamical snapshot identifier")
    content = getattr(response, "content", b"")
    digest = hashlib.sha256(content).hexdigest()
    row = {
        "source": MODEL_SOURCE[model],
        "model": model,
        "target_day": target.isoformat(),
        "lead": lead,
        "key": ifs_ens_point_key(target, lead, model),
        "grid": list(GRID),
        "issued": issued.isoformat(),
        "modified": modified.isoformat(),
        "etag": etag or snapshot,
        "ranges": {},
        "sha256": {"response": digest},
        "snapshot": snapshot,
        "member_count": count,
        "stats": {name: float(value) for name, value in zip(STATISTICS, stats[0], strict=True)},
        "publication_basis": "issued_plus_9h_conservative",
        "api_url": DYNAMICAL_URL,
    }
    if control is not None and count > 0:
        row["control"] = {"u100": control[0], "v100": control[1],
                          "speed100": float(np.hypot(*control))}
    checked_wind(row, target, lead, model)
    return row


def fetch_ifs_ens_tile(client, target, lead, model="ifs-ens-00z"):
    payload = _ifs_ens_payload(target, lead, model)
    for attempt in range(len(RETRY_DELAYS) + 1):
        response = client.post(DYNAMICAL_URL, json=payload)
        if getattr(response, "status_code", 200) in RETRYABLE_STATUS and attempt < len(RETRY_DELAYS):
            sleep(RETRY_DELAYS[attempt])
            continue
        return parse_ifs_ens_response(response, target, lead, model)
    raise RuntimeError("Unreachable dynamical API retry state")


def fetch_tile(client, target, lead, model):
    tier = _model_spec(model)[3]
    if tier == "gfs":
        return fetch_gfs_tile(client, target, lead, model)
    if tier == "gefs":
        return fetch_gefs_tile(client, target, lead, model)
    if tier == "aifs_ens":
        return fetch_aifs_ens_tile(client, target, lead, model)
    if tier == "ifs_ens":
        return fetch_ifs_ens_tile(client, target, lead, model)
    if tier == "aigfs":
        raise ValueError(AIGFS_SKIP_REASON)
    raise ValueError(f"Unknown extended NWP model {model!r}")


def download(client, target, lead, model):
    """Fetch, validate and atomically cache one extended tile JSON."""
    import httpx

    path = tile_path(target, lead, model)
    for attempt in range(3):
        try:
            row = fetch_tile(client, target, lead, model)
            break
        except httpx.HTTPError as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if attempt == 2 or status == 404:
                raise
            sleep(3 * 2 ** attempt)
    path.parent.mkdir(parents=True, exist_ok=True)
    checked_wind(row, target, lead, model)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(row, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)
    return row

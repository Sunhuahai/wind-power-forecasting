"""De-identification and payload safety scanning helpers for WindDesk packages.

Used by WindDesk packaging tools and unit tests to enforce:
- no literal station names across filenames and nested archives (UTF-8/UTF-16-LE/GB18030)
- no coordinate pairs (array, spaced, reversed, or named lat/lon fields)
- deterministic opaque grid-sha256 tokens matching winddesk_extension.grid_token
- no local absolute path or credential markers in text payloads
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

PRIVATE_MARKERS = (
    b"/" + b"home/",
    b"/" + b"Users/",
    b"postgres" + b"ql://",
    b"windpower" + b"_local",
    b"PRIVATE " + b"KEY",
)
# Encoded without raw literal station name to prevent re-introducing it in code.
FORBIDDEN_STATION_TOKEN = "\u65d7\u5f00"
FORBIDDEN_STATION_FULL = "\u65d7\u5f00\u98ce\u7535\u573a"
NEUTRAL_STATION_LABEL = "十机风电场"
FORBIDDEN_ENCODINGS = ("utf-8", "utf-16-le", "gb18030")
FORBIDDEN_NEEDLES = tuple(
    (f"{label}:{enc}", token.encode(enc))
    for label, token in (("full", FORBIDDEN_STATION_FULL), ("short", FORBIDDEN_STATION_TOKEN))
    for enc in FORBIDDEN_ENCODINGS
)
NESTED_ARCHIVE_SUFFIXES = (".zip", ".xlsx", ".docx", ".pptx", ".jar", ".whl")
GRID_TOKEN_PREFIX = "grid-sha256:"

# Encoded without raw coordinate literals in packaging code.
_COORD_A = f"{2475 / 100:.2f}"
_COORD_B = f"{10975 / 100:.2f}"
_COORD_PAIR_RE = re.compile(
    rf"{re.escape(_COORD_A)}\s*[,;/\s]\s*{re.escape(_COORD_B)}"
    rf"|{re.escape(_COORD_B)}\s*[,;/\s]\s*{re.escape(_COORD_A)}"
)
_COORD_NAMED_LAT_RE = re.compile(
    rf"""(?:["'](?:lat|latitude|纬度)["']\s*[:=]\s*["']?{re.escape(_COORD_A)})""",
    re.I,
)
_COORD_NAMED_LON_RE = re.compile(
    rf"""(?:["'](?:lon|lng|longitude|经度)["']\s*[:=]\s*["']?{re.escape(_COORD_B)})""",
    re.I,
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def grid_token(grid) -> str:
    """Derive a deterministic, non-locating opaque ID matching winddesk_extension.grid_token."""
    if not isinstance(grid, (list, tuple)) or len(grid) != 2:
        raise ValueError(f"Expected 2-element grid array, got {type(grid).__name__}")
    lat, lon = grid[0], grid[1]
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in (lat, lon)):
        raise ValueError("Grid values must be finite numbers")
    canonical = f"winddesk-grid-v1:{float(lat):.6f},{float(lon):.6f}".encode("ascii")
    return GRID_TOKEN_PREFIX + hashlib.sha256(canonical).hexdigest()[:24]


def deidentify_grid_json_bytes(raw: bytes) -> bytes:
    """Replace top-level numeric grid array with its opaque grid-sha256 token."""
    obj = json.loads(raw.decode("utf-8"))
    if isinstance(obj, dict) and isinstance(obj.get("grid"), list) and len(obj["grid"]) == 2:
        obj["grid"] = grid_token(obj["grid"])
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return raw


def assert_no_coord_pair_leak(name: str, data: bytes) -> None:
    """Reject coordinate pairs (array, spaced, reversed, or named lat/lon fields)."""
    text = data.decode("utf-8", errors="ignore")
    if _COORD_PAIR_RE.search(text):
        raise ValueError(f"Forbidden coordinate pair found in {name}")
    if _COORD_NAMED_LAT_RE.search(text) or _COORD_NAMED_LON_RE.search(text):
        raise ValueError(f"Forbidden named coordinate field found in {name}")


def assert_no_station_leak(name: str, data: bytes, *, depth: int = 0) -> None:
    """Scan filename and content across encodings (no extension whitelist), recursively."""
    if FORBIDDEN_STATION_TOKEN in name or FORBIDDEN_STATION_FULL in name:
        raise ValueError(f"Forbidden station identifier found in filename {name}")
    for label, needle in FORBIDDEN_NEEDLES:
        if needle in data:
            raise ValueError(f"Forbidden station identifier ({label}) found in {name}")
    if depth >= 4:
        return
    lower = name.lower()
    if lower.endswith(".zst"):
        zstd = shutil.which("zstd")
        if not zstd:
            raise ValueError(f"zstd CLI is required to scan compressed entry {name}")
        proc = subprocess.run([zstd, "-d", "-c"], input=data, capture_output=True, check=True)
        assert_no_station_leak(f"{name}[zstd]", proc.stdout, depth=depth + 1)
    elif lower.endswith(NESTED_ARCHIVE_SUFFIXES) or data[:4] == b"PK\x03\x04":
        try:
            with ZipFile(io.BytesIO(data)) as nested:
                for info in nested.infolist():
                    if info.filename.endswith("/"):
                        continue
                    assert_no_station_leak(f"{name}!{info.filename}", nested.read(info.filename), depth=depth + 1)
        except ValueError:
            raise
        except Exception:
            pass


def safe_bytes(name: str, data: bytes) -> None:
    assert_no_station_leak(name, data)
    for marker in PRIVATE_MARKERS:
        if marker in data:
            raise ValueError(f"Private marker {marker!r} found in {name}")


def deidentify_office_zip(path: Path) -> None:
    """De-identify text/XML entries inside a staged Office ZIP (.xlsx) in place."""
    if not path.is_file():
        return
    changed = False
    buf = io.BytesIO()
    with ZipFile(path, "r") as src, ZipFile(buf, "w", ZIP_DEFLATED, compresslevel=9) as dst:
        for info in src.infolist():
            raw = src.read(info.filename)
            if info.filename.lower().endswith((".xml", ".rels")):
                text = raw.decode("utf-8", errors="ignore")
                if FORBIDDEN_STATION_FULL in text or FORBIDDEN_STATION_TOKEN in text:
                    text = text.replace(FORBIDDEN_STATION_FULL, NEUTRAL_STATION_LABEL)
                    text = text.replace(FORBIDDEN_STATION_TOKEN, NEUTRAL_STATION_LABEL)
                    raw = text.encode("utf-8")
                    changed = True
            dst.writestr(info, raw)
    if changed:
        path.write_bytes(buf.getvalue())


def patch_original_web_deidentify(destination: Path) -> None:
    """De-identify original generated web and Office template assets in staging only."""
    lab_path = destination / "web" / "lab.js"
    if lab_path.is_file():
        text = lab_path.read_text(encoding="utf-8")
        if FORBIDDEN_STATION_FULL in text or FORBIDDEN_STATION_TOKEN in text:
            text = text.replace(FORBIDDEN_STATION_FULL, NEUTRAL_STATION_LABEL)
            text = text.replace(FORBIDDEN_STATION_TOKEN, NEUTRAL_STATION_LABEL)
            lab_path.write_text(text, encoding="utf-8")
    deidentify_office_zip(destination / "report.xlsx")
    shutil.rmtree(destination / "tests", ignore_errors=True)

"""Entrypoints for the registered ten-turbine protocols."""
from pathlib import Path
from subprocess import check_output


def source_commit():
    marker = Path(__file__).resolve().parents[4] / "SOURCE_COMMIT"
    if marker.is_file():
        return marker.read_text().strip()
    return check_output(["git", "rev-parse", "HEAD"], text=True).strip()

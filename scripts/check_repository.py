"""Check repository boundaries, including files staged with git add -f."""
from __future__ import annotations

import re
import subprocess
from collections.abc import Iterable
from datetime import date
from pathlib import PurePosixPath

DOC_SECTIONS = {"研究记录", "部署与工程", "归档"}
WEEK = re.compile(r"(\d{4})-W(\d{2})(?:（[^/]+）)?")
PRIVATE_DATA = {"raw", "archive", "external"}
LOCAL_DIRS = {".venv", ".pytest_cache", "__pycache__"}
GENERATED_SUFFIXES = {".joblib", ".pkl", ".pickle", ".ckpt", ".safetensors", ".pt", ".pth"}

# The two W46 attachments remain linked from published historical records.
W46_ATTACHMENTS = {
    "周进展/2026-W46（11-09～11-15）/附件/数据库选型与部署方案_2026-11-16.pdf",
    "周进展/2026-W46（11-09～11-15）/附件/数据库选型与部署方案_2026-11-16.pptx",
}


def _valid_week(name: str) -> bool:
    match = WEEK.fullmatch(name)
    if match is None:
        return False
    try:
        date.fromisocalendar(int(match[1]), int(match[2]), 1)
    except ValueError:
        return False
    return True


def violations(paths: Iterable[str]) -> list[str]:
    errors = []
    for name in sorted(set(paths)):
        path = PurePosixPath(name)
        parts = path.parts
        private_data = len(parts) > 1 and parts[0] == "data" and parts[1] in PRIVATE_DATA
        if (parts[0] in {"backups", "runs"} or private_data
                or LOCAL_DIRS.intersection(parts)
                or (path.name.startswith(".env") and path.name != ".env.example")
                or path.suffix.lower() in GENERATED_SUFFIXES):
            errors.append(f"{name}: 私有输入、缓存或运行产物不应入库")
        if parts[0] == "docs" and name != "docs/README.md" and (len(parts) < 3 or parts[1] not in DOC_SECTIONS):
            errors.append(f"{name}: 文档应放在已登记的分类目录")
        elif parts[0] == "周进展" and name != "周进展/README.md":
            if len(parts) < 3 or not _valid_week(parts[1]):
                errors.append(f"{name}: 周进展需要有效的 ISO 周目录")
            elif name not in W46_ATTACHMENTS and (
                (len(parts) == 3 and path.suffix != ".md")
                or (len(parts) > 3 and parts[2] != "归档")
            ):
                errors.append(f"{name}: 附件和过程材料应放在当周归档目录")
    return errors


def main() -> int:
    tracked = subprocess.check_output(["git", "ls-files", "-z"]).decode("utf-8")
    errors = violations(tracked.split("\0")[:-1])
    if errors:
        print("\n".join(errors))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())

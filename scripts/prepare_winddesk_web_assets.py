"""Prepare compact lazy-loadable WindDesk web assets (no data changed).

The pristine WindDesk 1.5 ``web/ultra-data.js`` embeds every base64-encoded
feature matrix in one JS literal (about 42 MB).  This step separates those
lossless binary payloads into ``web/data/ultra-x/<turbine>.f32`` and rewrites
``ultra-data.js`` with the same metadata/actuals but without the huge strings.
The engine decodes the original base64 into identical little-endian float32
bytes, so the binary files contain byte-for-byte the same IEEE-754 values.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from windpower.fleet.winddesk_packaging import prepare_web_assets as prepare  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.candidate), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Thin CLI wrapper for building the WindDesk unified Windows x64 client package.

All reusable security scanning, external-input validation, overlay assembly,
and archive generation live in ``windpower.fleet.winddesk_security`` and
``windpower.fleet.winddesk_packaging``.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from windpower.fleet import winddesk_packaging as _pkg  # noqa: E402
from windpower.fleet import winddesk_security as _sec  # noqa: E402

DEFAULT_CANDIDATE_MODELS_DIR = Path("runs/winddesk15/original/候选模型")
DEFAULT_OUTPUT_NAME = _pkg.DEFAULT_OUTPUT_NAME
CANDIDATE_MODEL_NAMES = _pkg.CANDIDATE_MODEL_NAMES
FORBIDDEN_STATION_TOKEN = _sec.FORBIDDEN_STATION_TOKEN
FORBIDDEN_STATION_FULL = _sec.FORBIDDEN_STATION_FULL
NEUTRAL_STATION_LABEL = _sec.NEUTRAL_STATION_LABEL
GRID_TOKEN_PREFIX = _sec.GRID_TOKEN_PREFIX

sha256 = _sec.sha256
grid_token = _sec.grid_token
deidentify_grid_json_bytes = _sec.deidentify_grid_json_bytes
assert_no_coord_pair_leak = _sec.assert_no_coord_pair_leak
assert_no_station_leak = _sec.assert_no_station_leak
safe_bytes = _sec.safe_bytes
deidentify_office_zip = _sec.deidentify_office_zip
patch_original_web_deidentify = _sec.patch_original_web_deidentify
compact_builtin_models = _pkg.compact_builtin_models
load_candidate_models = _pkg.load_candidate_models
refresh_candidate = _pkg.refresh_candidate
build_exe = _pkg.build_exe
write_zip = _pkg.write_zip
source_files = _pkg.source_files
inspect_external_inputs = _pkg.inspect_external_inputs
resolve_webview2_dll = _pkg.resolve_webview2_dll
resolve_tauri_exe = _pkg.resolve_tauri_exe
build = _pkg.build_package


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-dir", type=Path, default=None,
                        help="clean extracted original WindDesk 1.5 dir (preferred over pre-assembled --candidate)")
    parser.add_argument("--atlas-assets-dir", type=Path, default=None,
                        help="external dir holding day/medium/ultra/model/reference/request.json")
    parser.add_argument("--portable-dir", type=Path, default=None,
                        help="external dir holding exported champion portable artifacts (default: runs/champion_portable)")
    parser.add_argument("--candidate", type=Path, default=Path("runs/winddesk15/candidate"))
    parser.add_argument("--tools", type=Path, default=Path("runs/winddesk15/tools"))
    parser.add_argument("--base-payload", type=Path, default=Path("runs/winddesk15/build/payload.zip"))
    parser.add_argument("--tauri-exe", type=Path, default=None)
    parser.add_argument("--webview2-dll", type=Path, default=None)
    parser.add_argument("--build-root", type=Path, default=Path("runs/winddesk15/champion_package"))
    parser.add_argument("--output", type=Path,
                        default=Path("周进展/2026-W51（12-14～12-20）/归档/本地交付"))
    parser.add_argument("--output-name", type=str, default=DEFAULT_OUTPUT_NAME,
                        help="output unified ZIP stem (without .zip); prevents overwriting prior deliveries")
    parser.add_argument("--candidate-models-dir", type=Path, default=DEFAULT_CANDIDATE_MODELS_DIR,
                        help="local ignored directory holding the four original 候选模型/*.wdmodel files")
    parser.add_argument("--only", choices=("all", "tauri", "unified"), default="all",
                        help="tauri/unified: write only the unified Tauri Windows zip; keeps existing packages untouched")
    parser.add_argument("--check-inputs", action="store_true",
                        help="validate external input manifest and exit without building")
    args = parser.parse_args()

    if args.check_inputs:
        checks = inspect_external_inputs(
            original_dir=args.original_dir,
            candidate_dir=None if args.original_dir else args.candidate,
            atlas_assets_dir=args.atlas_assets_dir,
            candidate_models_dir=args.candidate_models_dir,
            base_payload=args.base_payload,
            tools_dir=args.tools,
            tauri_exe=args.tauri_exe,
            webview2_dll=args.webview2_dll,
            require_tauri=args.only in ("all", "tauri", "unified"),
        )
        ok = all(item.ok or not item.required for item in checks)
        print(json.dumps({"ok": ok, "checks": [dataclasses.asdict(c) for c in checks]},
                         ensure_ascii=False, indent=2))
        return 0 if ok else 2

    result = build(args)
    report = args.build_root / "package-report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

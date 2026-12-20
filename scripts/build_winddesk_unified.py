"""Unified one-click build entrypoint for WindDesk unified Windows x64 client.

Usage (validate external assets only):
    uv run python scripts/build_winddesk_unified.py --check-only

Usage (build from explicit external directories into an isolated build root):
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/build_winddesk_unified.py \
        --original-dir runs/winddesk15/original \
        --atlas-assets-dir runs/winddesk15/candidate/atlas \
        --candidate-models-dir runs/winddesk15/original/候选模型 \
        --base-payload runs/winddesk15/build/payload.zip \
        --tools runs/winddesk15/tools \
        --portable-dir runs/champion_portable \
        --build-root runs/winddesk15/unified_maintainable_build \
        --output-name WindDesk-Tauri-Unified-win-x64-Maintainable
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from windpower.fleet import winddesk_packaging as pkg  # noqa: E402


def _default_path(env_name: str, fallback: str) -> Path:
    return Path(os.environ.get(env_name, fallback))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-dir", type=Path,
                        default=_default_path("WINDDESK_ORIGINAL_DIR", "runs/winddesk15/original"))
    parser.add_argument("--atlas-assets-dir", type=Path,
                        default=_default_path("WINDDESK_ATLAS_ASSETS_DIR", "runs/winddesk15/candidate/atlas"))
    parser.add_argument("--candidate-models-dir", type=Path,
                        default=_default_path("WINDDESK_CANDIDATE_MODELS_DIR", "runs/winddesk15/original/候选模型"))
    parser.add_argument("--portable-dir", type=Path,
                        default=_default_path("WINDDESK_PORTABLE_DIR", "runs/champion_portable"))
    parser.add_argument("--base-payload", type=Path,
                        default=_default_path("WINDDESK_BASE_PAYLOAD", "runs/winddesk15/build/payload.zip"))
    parser.add_argument("--tools", type=Path,
                        default=_default_path("WINDDESK_DOTNET_TOOLS", "runs/winddesk15/tools"))
    parser.add_argument("--tauri-exe", type=Path, default=None)
    parser.add_argument("--webview2-dll", type=Path, default=None)
    parser.add_argument("--build-tauri", action="store_true",
                        help="invoke scripts/build_winddesk_tauri_windows.sh before packaging")
    parser.add_argument("--build-root", type=Path, default=Path("runs/winddesk15/unified_maintainable_build"))
    parser.add_argument("--output", type=Path,
                        default=Path("周进展/2026-W51（12-14～12-20）/归档/本地交付"))
    parser.add_argument("--output-name", type=str, default=pkg.DEFAULT_OUTPUT_NAME)
    parser.add_argument("--only", choices=("unified", "tauri", "all"), default="unified")
    parser.add_argument("--check-only", action="store_true",
                        help="validate external input manifest and print JSON report without building")
    args = parser.parse_args()

    if args.build_tauri:
        subprocess.run(["bash", str(ROOT / "scripts/build_winddesk_tauri_windows.sh")], cwd=ROOT, check=True)

    checks = pkg.inspect_external_inputs(
        original_dir=args.original_dir,
        atlas_assets_dir=args.atlas_assets_dir,
        candidate_models_dir=args.candidate_models_dir,
        base_payload=args.base_payload,
        tools_dir=args.tools,
        tauri_exe=args.tauri_exe,
        webview2_dll=args.webview2_dll,
        require_tauri=args.only in ("all", "tauri", "unified"),
    )
    ok = all(item.ok or not item.required for item in checks)
    if args.check_only or not ok:
        print(json.dumps({
            "ok": ok,
            "checks": [dataclasses.asdict(c) for c in checks],
            "note": "外部私有资源与工具链不入 git，请按 docs/部署与工程/WindDesk接手与构建指南.md 准备。",
        }, ensure_ascii=False, indent=2))
        return 0 if ok else 2

    ns = argparse.Namespace(
        original_dir=args.original_dir,
        candidate=args.original_dir,
        atlas_assets_dir=args.atlas_assets_dir,
        portable_dir=args.portable_dir,
        candidate_models_dir=args.candidate_models_dir,
        base_payload=args.base_payload,
        tools=args.tools,
        tauri_exe=args.tauri_exe,
        webview2_dll=args.webview2_dll,
        build_root=args.build_root,
        output=args.output,
        output_name=args.output_name,
        only=args.only,
    )
    result = pkg.build_package(ns, repo_root=ROOT)
    report = args.build_root / "package-report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

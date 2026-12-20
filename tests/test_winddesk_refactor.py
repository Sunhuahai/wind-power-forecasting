"""Regression tests for the WindDesk maintainability refactoring.

Covers:
- unified declarative algorithm registry and adding a synthetic algorithm without
  touching UI, DB, or packaging code
- portable runner registry dispatch
- external input manifest validation & dynamic WebView2Loader.dll discovery
- absence of cross-script imports among WindDesk entry scripts
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from windpower.fleet import algorithm_registry as reg
from windpower.fleet import champion_portable, champion_runtime
from windpower.fleet import winddesk_packaging as pkg

ROOT = Path(__file__).resolve().parents[1]


def test_default_algorithm_registry_matches_runtime_constants():
    doc = reg.load_registry()
    assert doc["schema"] == reg.REGISTRY_SCHEMA
    assert set(champion_runtime.CHAMPIONS) == {"ultra_short", "day_ahead", "medium_term"}
    assert set(champion_runtime.TASK_NAMES) == {"ultra_short", "day_ahead", "medium_term"}
    assert reg.task_step_metadata("ultra_short") == {"step_minutes": 10, "step_hours": 10 / 60.0}
    assert reg.task_step_metadata("day_ahead") == {"step_minutes": 60, "step_hours": 1.0}
    assert reg.task_step_metadata("medium_term") == {"step_minutes": 60, "step_hours": 1.0}
    assert reg.default_lead_for("ultra_short", [10, 60, 120]) == 60
    assert reg.default_lead_for("medium_term", [1, 4, 7]) == 4
    assert reg.default_lead_for("day_ahead", [0, 1]) == 0


def test_synthetic_algorithm_registers_without_ui_or_db_changes(tmp_path: Path):
    base = json.loads((ROOT / "src/windpower/fleet/algorithm_registry.json").read_text(encoding="utf-8"))
    base["models"].append({
        "id": "synthetic_d1_01_demo_algo",
        "task": "day_ahead",
        "display_name": "合成示例对照",
        "role": "comparison",
        "curve_key": "SYN1",
    })
    base["curve_names"]["SYN1"] = "合成示例曲线"
    custom = tmp_path / "custom_registry.json"
    custom.write_text(json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8")

    payload = champion_runtime.status_payload(registry_path=custom)
    assert payload["curve_names"]["SYN1"] == "合成示例曲线"
    day_models = payload["models"]["day_ahead"]["models"]
    assert any(m["id"] == "synthetic_d1_01_demo_algo" and m["name"] == "合成示例对照" for m in day_models)
    assert payload["models"]["day_ahead"]["replay_task"] == "day"
    assert payload["models"]["ultra_short"]["step_minutes"] == 10


def test_algorithm_registry_rejects_duplicate_or_missing_champion():
    base = json.loads((ROOT / "src/windpower/fleet/algorithm_registry.json").read_text(encoding="utf-8"))
    bad = json.loads(json.dumps(base))
    bad["models"].append(dict(bad["models"][0]))
    with pytest.raises(ValueError, match="Duplicate model id"):
        reg.validate_registry(bad)

    bad2 = json.loads(json.dumps(base))
    bad2["models"] = [m for m in bad2["models"] if not (m["task"] == "day_ahead" and m["role"] == "champion")]
    with pytest.raises(ValueError, match="exactly one champion"):
        reg.validate_registry(bad2)


def test_portable_runner_registry_dispatches_custom_runner():
    captured = {}

    def dummy_runner(state, artifact, input_path, output_path):
        captured["called"] = True
        return {"ok": True, "runner": "synthetic_test_runner"}

    champion_portable.register_portable_runner("synthetic_test_runner", dummy_runner)
    try:
        assert "synthetic_test_runner" in champion_portable.registered_portable_runners()
        resolved = champion_portable._resolve_portable_runner({"portable_runner": "synthetic_test_runner"})
        assert resolved(None, None, None, None) == {"ok": True, "runner": "synthetic_test_runner"}
        assert captured["called"] is True
        with pytest.raises(ValueError, match="未注册"):
            champion_portable._resolve_portable_runner({"portable_runner": "does_not_exist"})
    finally:
        champion_portable._PORTABLE_RUNNERS.pop("synthetic_test_runner", None)


def test_external_input_diagnostics_and_webview2_discovery(tmp_path: Path):
    checks = pkg.inspect_external_inputs(
        original_dir=tmp_path / "missing_orig",
        atlas_assets_dir=tmp_path / "missing_atlas",
        candidate_models_dir=tmp_path / "missing_models",
        base_payload=tmp_path / "missing.zip",
        tools_dir=tmp_path / "missing_tools",
        tauri_exe=tmp_path / "missing.exe",
        webview2_dll=tmp_path / "missing.dll",
    )
    by_name = {item.name: item for item in checks}
    assert not by_name["original_or_candidate_dir"].ok
    assert not by_name["atlas_assets_dir"].ok
    assert not by_name["candidate_models_dir"].ok
    assert not by_name["base_payload"].ok
    assert not by_name["dotnet_toolset"].ok
    assert not by_name["tauri_exe"].ok
    assert not by_name["webview2_dll"].ok

    # Dynamic discovery finds WebView2Loader.dll under any registry hash.
    dll = tmp_path / "cargo/registry/src/any-hash-123/webview2-com-sys-0.40.0/x64/WebView2Loader.dll"
    dll.parent.mkdir(parents=True)
    dll.write_bytes(b"MZ")
    found = pkg.resolve_webview2_dll(cross_dir=tmp_path)
    assert found == dll


def test_winddesk_scripts_do_not_cross_import():
    for rel in (
        "scripts/package_winddesk_champion.py",
        "scripts/build_winddesk_unified.py",
        "scripts/verify_winddesk_webstyle.py",
    ):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "from scripts." not in text and "import scripts." not in text, rel


def test_js_syntax_with_node_if_available():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    import subprocess
    for rel in (
        "deploy/winddesk/ui-shared/winddesk-shared.js",
        "deploy/winddesk/ui-original/champion-inline-curve.js",
        "deploy/winddesk/ui-original/champion-inline.js",
        "deploy/winddesk/ui-atlas/atlas-cockpit-charts.js",
        "deploy/winddesk/ui-atlas/atlas-cockpit-panels.js",
        "deploy/winddesk/ui-atlas/atlas-cockpit-bridge.js",
        "deploy/winddesk/ui-atlas/atlas-cockpit-app.js",
    ):
        subprocess.run([node, "--check", str(ROOT / rel)], check=True)

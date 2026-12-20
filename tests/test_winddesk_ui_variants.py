from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_two_ui_variants_share_backend_and_keep_demo_masking():
    original = ROOT / "deploy/winddesk/ui-original"
    shared = ROOT / "deploy/winddesk/ui-shared"
    web = ROOT / "deploy/winddesk/ui-atlas"
    assert (shared / "winddesk-shared.js").is_file()
    for name in ("index.html", "app.js", "engine.js", "ui.js", "records.js",
                 "live.js", "champion-inline-curve.js", "champion-inline.js", "champion-inline.css"):
        assert (original / name).is_file()
    for name in ("atlas.html", "atlas-app.js", "atlas-full.css",
                 "unified.css", "winddesk-client.js",
                 "atlas-cockpit.html", "atlas-cockpit-charts.js",
                 "atlas-cockpit-panels.js", "atlas-cockpit-bridge.js",
                 "atlas-cockpit-app.js",
                 "atlas-instruments.js", "screen.css"):
        assert (web / name).is_file()
    original_html = (original / "index.html").read_text(encoding="utf-8")
    shared_js = (shared / "winddesk-shared.js").read_text(encoding="utf-8")
    original_curve_js = (original / "champion-inline-curve.js").read_text(encoding="utf-8")
    original_js = (original / "champion-inline.js").read_text(encoding="utf-8")
    original_combined = "\n".join((shared_js, original_curve_js, original_js))
    original_ui = (original / "ui.js").read_text(encoding="utf-8")
    original_records = (original / "records.js").read_text(encoding="utf-8")
    original_app = (original / "app.js").read_text(encoding="utf-8")
    web_js = (web / "atlas-app.js").read_text(encoding="utf-8")
    web_html = (web / "atlas.html").read_text(encoding="utf-8")
    web_css = (web / "atlas-full.css").read_text(encoding="utf-8")
    cockpit_html = (web / "atlas-cockpit.html").read_text(encoding="utf-8")
    cockpit_js = "\n".join((
        shared_js,
        (web / "atlas-cockpit-charts.js").read_text(encoding="utf-8"),
        (web / "atlas-cockpit-panels.js").read_text(encoding="utf-8"),
        (web / "atlas-cockpit-bridge.js").read_text(encoding="utf-8"),
        (web / "atlas-cockpit-app.js").read_text(encoding="utf-8"),
    ))
    client_js = (web / "winddesk-client.js").read_text(encoding="utf-8")
    unified_css = (web / "unified.css").read_text(encoding="utf-8")
    # Original style keeps its native navigation and places the compact panel in-place.
    assert "championInline" in original_html
    assert "id=\"atlas\"" not in original_html
    assert "winddesk-shared.js" in original_html and "champion-inline-curve.js" in original_html
    assert "champion-inline.js" in original_html
    assert "示范风电场" in original_combined and "机组" in original_combined and "24\\.75" in original_combined and "109\\.75" in original_combined
    # Web style keeps the fleet-dashboard black avionics palette and masks demo display text.
    assert "atlas-screen.css" in web_html
    assert "atlas-full.css" in web_html
    assert "atlas-instruments.js" in web_html
    assert "body.atlas-full" in web_css
    for token in ("--canvas: #000", "--surface: #030508", "--primary: #38bdf8",
                  "--normal: #10b981", "--text: #fff"):
        assert token in web_css
    # Shared champion panel + winddesk-shared.js own display-only dirty-node masking
    # and isolated submission contexts; WebStyle no longer rescans from its shell.
    assert "示范风电场" in original_combined and "24\\.75" in original_combined and "109\\.75" in original_combined
    assert "record.addedNodes" in original_combined and "record.type === 'characterData'" in original_combined
    assert "state.observer" in shared_js
    assert "state.contexts" in original_combined and "job.job_id !== submission.jobId" in original_combined
    assert "const ctx = contextFor()" in original_js
    assert "导出时验证最大差" in original_combined and "不是本次推理的独立实测" in original_combined
    assert "v !== null && v !== undefined" in original_combined
    assert "ciLead" in original_combined and "series_by_lead" in original_combined
    assert "renderCurve" in original_combined and "live_steps" in original_combined
    assert "stepHoursFromSeries" in original_combined and "energyFromSeries" in original_combined
    assert "step_minutes" in original_combined and "step_hours" in original_combined and "lead_days" in original_combined
    assert "hourly_mean' ? 1 : 0.25" not in original_combined
    assert "leadUnitTitle" in original_combined
    assert "maskText" not in web_js and "applyShellMask" not in web_js
    assert "clockDate.nodeValue" in web_js
    assert "/api/atlas" in web_js
    # WebStyle embeds every WindDesk 1.5 feature in-place; it must not depend on
    # or link out to the separate original-style index page.
    assert "/index.html#" not in web_html
    assert "原版独立入口" not in web_html
    assert "原版独立入口" not in web_js
    # Unified WindDesk client: one DOM/state for classic + avionics full view,
    # and a kept-alive cockpit frame, with compact two-way switches on all bars.
    for token in ("classicAside", "classicHeader", "waUiSwitch", "classicUiSwitch",
                  "cockpitFrameWrap", "cockpitFrame", "unified.css", "winddesk-client.js",
                  "data-ui-choice=\"atlas\"", "data-ui-choice=\"classic\""):
        assert token in web_html, token
    assert web_html.count('data-ui-choice="atlas"') == 2
    assert web_html.count('data-ui-choice="classic"') == 2
    assert "风迹航电" in web_html and "WindDesk 经典" in web_html
    for token in ("/api/ui-preference", "applyUi", "atlasView", "cockpit-active",
                  "atlasScreenCss", "atlasFullCss", "winddesk-ui-state", "winddesk-view",
                  "winddesk-ui", "postMessage", "location.origin"):
        assert token in client_js, token
    assert "#cockpitFrameWrap" in unified_css and "body.ui-classic .wa-chrome" in unified_css
    assert "body.cockpit-active #cockpitFrameWrap" in unified_css
    assert "localStorage" in client_js and "location.protocol === 'file:'" in client_js
    # The restored original avionics three-column prediction view remains a
    # first-class black-avionics view and links to the 12-module full console.
    assert 'href="/atlas-cockpit.html"' in web_html and "waCockpit" in web_html
    assert "/index.html" not in cockpit_html and 'href="/atlas.html"' in cockpit_html
    assert "fullConsoleLink" in cockpit_html and "atlas-cockpit-app.js" in cockpit_html
    assert "atlas-screen.css" in cockpit_html and "atlas-instruments.js" in cockpit_html
    for token in ('class="grid"', 'id="dashboard"', 'id="station"', 'id="center"',
                  'id="aside"', 'id="matrix"', 'id="controls"', 'id="leadBox"',
                  'id="days"', 'id="day"', 'id="modeSwitch"'):
        if token == 'id="day"':
            continue
        assert token in cockpit_html
    for token in ("series_by_lead", "currentResultView", "state.contexts",
                  "job_id !== submission.jobId", "referenceDiffText",
                  "导出时验证最大差", "renderMatrix", "cellColor",
                  "state.leadChoices", "formatLeadLabel",
                  "stepHoursFromSeries", "energyFromSeries", "step_hours",
                  "step_minutes", "lead_days", "预计电量",
                  "cockpitUiSwitch", "window.parent !== window", "winddesk-ui-state",
                  "winddesk-view", "winddesk-ui"):
        assert token in cockpit_js, token
    for token in ("cockpitUiSwitch", "unified.css", "data-ui-choice=\"atlas\"",
                  'data-ui-choice="classic"'):
        assert token in cockpit_html
    assert "hourly_mean' ? 1 : 0.25" not in cockpit_js
    # Native WindDesk 15-minute forecast energy keeps its explicit 0.25 h step.
    assert "p.reduce((v,x)=>v+x,0)/4" in original_ui
    for page_id in ("workspace", "units", "data", "library", "settings", "analysis",
                    "auto", "gx", "stage15", "month14", "lab", "championInline",
                    "actionBar", "runBar", "progressBox", "liveFlag", "modal"):
        assert f'id="{page_id}"' in web_html
    for script in ("ultra-model.js", "ultra-data.js", "engine.js", "ui.js", "batch.js",
                   "records.js", "workbench.js", "windows.js", "demo.js", "live.js",
                   "app.js", "import.js", "safety.js", "champion-inline.js",
                   "atlas-instruments.js", "atlas-app.js"):
        assert f'src="{script}"' in web_html
    # WebStyle masks unit archive searches that use the displayed alias as well as raw ids.
    assert "webstyleShowUnits" in web_js and "shellState.aliases" in web_js
    # Request/mode sequences and stale error guards protect replay, switching and lazy pages.
    assert "modeNo=0" in original_ui and "const seq=++modeNo" in original_ui
    assert "if(seq!==modeNo)return" in original_ui
    assert "const seq=++requestNo" in original_records and "if(seq!==requestNo)return" in original_records
    assert "if(seq!==requestNo)return\n  sourceTagUpdate();notice" in original_records
    assert "if(document.body.dataset.page===k)notice(e.message)" in original_app
    # Rust shell bounds the sidecar startup handshake and cleans up the child on failure.
    sidecar_rs = (ROOT / "deploy/winddesk/tauri/src/sidecar.rs").read_text(encoding="utf-8")
    tauri_main = (ROOT / "deploy/winddesk/tauri/src/main.rs").read_text(encoding="utf-8")
    assert "recv_timeout" in sidecar_rs and "pub fn stop_child" in sidecar_rs
    assert "read_first_line(stdout, startup_timeout())" in tauri_main
    assert "stop_child(&mut child)" in tauri_main and "MIN_STARTUP_TIMEOUT" in sidecar_rs
    # Package produces independently launched Windows x64 Tauri zips.
    package = (ROOT / "scripts/package_winddesk_champion.py").read_text(encoding="utf-8") + "\n" + (
        ROOT / "src/windpower/fleet/winddesk_packaging.py"
    ).read_text(encoding="utf-8")
    assert "WindDesk-Tauri-Unified-win-x64" in package
    assert 'prefix = "WindDesk-Tauri-Unified"' in package
    assert "WindDesk-Tauri-OriginalStyle-win-x64-EnergyFix" not in package
    assert "WindDesk-Tauri-WebStyle-win-x64-EnergyFix" not in package
    assert '"WindDesk-Tauri-OriginalStyle-win-x64-Perf":' not in package
    assert '"WindDesk-Tauri-WebStyle-win-x64-FullLeadFix":' not in package
    assert '"WindDesk-Tauri-WebStyle-win-x64-Models":' not in package
    assert '"WindDesk-Tauri-WebStyle-win-x64-Cockpit":' not in package
    assert "atlas-cockpit.html" in package and "atlas-cockpit-app.js" in package
    assert "winddesk-client.js" in package and "unified.css" in package
    assert "--candidate-models-dir" in package and "候选模型" in package
    assert "runs/winddesk15/original/候选模型" in package
    assert "depth: only 4" not in package
    assert "--only" in package and "tauri" in package and "unified" in package
    assert "WINDDESK_PROFILE=workspace" in package
    assert "demo12.seed.zst" in package and "compresslevel=9" in package
    assert "ui-atlas/atlas-full.css" in package
    assert "url.set_path(\"/atlas.html\")" in tauri_main
    assert "WindDesk 1.5 增强版" in tauri_main
    # The old Tauri package name is preserved (never overwritten by the new variants).
    assert 'out / "WindDesk-Tauri-win-x64.zip"' not in package
    server_py = (ROOT / "deploy/winddesk/server.py").read_text(encoding="utf-8")
    for token in ("UI_PREFERENCE_FILE", "ui_preference_path", "read_ui_preference",
                  "write_ui_preference", "demo12.seed.zst", "materialize_demo_seed",
                  "SAMEORIGIN", "'/atlas.html'"):
        assert token in server_py, token
    assert "DB.parent / UI_PREFERENCE_FILE" in server_py
    assert "旗开风电场" not in original_html + original_js + web_js + web_html


def test_webstyle_regression_contract_and_mapping_cover_full_feature_surface():
    script = (ROOT / "scripts/verify_winddesk_webstyle.py").read_text(encoding="utf-8")
    doc = (ROOT / "docs/部署与工程/WindDesk界面功能一致性.md").read_text(encoding="utf-8")
    # Regression is self-contained (no scripts/ -> scripts/ imports) and covers
    # all pages, viewports, downloads, model operations and champion paths.
    assert "benchmark_winddesk" not in script
    for token in ("1366", "1093", "911", "champion", "V7_simulated_live",
                  "V38_day_ahead", "V33_medium_term", "backup", "restore",
                  "shutdown", "new_run", "quick_run", "analysis", "stage15",
                  "month14", "lab", "gx", "units", "data", "models", "settings",
                  "record_race", "mode_race", "champion_cross_task",
                  "original_style", "导出时验证最大差", "ciLead", "missing_diff",
                  "model_management", "候选模型", "WindDesk-Atlas-History",
                  "cockpit_suite", "atlas-cockpit.html", "cockpit_view",
                  "task_isolation", "replay_day_ahead", "replay_ultra_leads",
                  "replay_medium_leads", "V7_fixed", "V38_day_ahead",
                  "V33_medium_term", "stale ultra-short result",
                  "constant_power_suite", "constant_power_energy",
                  "expected_energy_mwh", "missing_step", "energy_mwh",
                  "305.5", "56.3", "6.7", "40.0", "lead_days",
                  "unified_client_suite", "switching_state", "in_progress_switch",
                  "cockpit_state_switch", "restart_persistence", "audit_classic_page",
                  "set_ui_preference", "demo_workspace_isolated", "saved_batch_preserved",
                  "ui-preference", "WindDesk 经典", "风迹航电"):
        assert token in script
    for label in ("综合驾驶舱", "功率预测", "批次对比", "自动运行", "广西考核",
                  "双目标验证", "整月验证", "模型评估", "风机管理", "数据管理",
                  "模型管理", "系统设置"):
        assert label in doc
    for token in ("原版独立入口", "atlas-full.css", "atlas-app.js",
                  "atlas-cockpit.html", "atlas-cockpit-app.js", "航电三栏",
                  "step_hours", "lead_days", "305.5", "56.3", "EnergyFix",
                  "统一客户端", "WindDesk 经典", "风迹航电", "ui-preference",
                  "unified.css", "winddesk-client.js", "zstd",
                  "verify_winddesk_webstyle.py", "Windows", "未验证"):
        assert token in doc


def test_prepare_web_assets_splits_binary_and_is_idempotent(tmp_path):
    import base64
    import json
    import struct

    from scripts.prepare_winddesk_web_assets import prepare

    web = tmp_path / "web"
    web.mkdir()
    raw1 = struct.pack("<ff", 1.5, -2.25)
    raw2 = struct.pack("<ff", 3.0, 4.5)
    data = {
        "F01": {"times": ["t1", "t2"], "x": base64.b64encode(raw1 + raw2).decode(), "a": [[1, 2]]},
        "cluster": {"times": ["t1", "t2"], "x": base64.b64encode(raw2).decode(), "a": [[3, 4]]},
    }
    (web / "ultra-data.js").write_text("const samples=" + json.dumps(data) + ";", encoding="utf-8")
    info = prepare(tmp_path)
    assert info["prepared"] is True and info["files"] == 2
    assert (web / "data/ultra-x/F01.f32").read_bytes() == raw1 + raw2
    assert (web / "data/ultra-x/cluster.f32").read_bytes() == raw2
    core = (web / "ultra-data.js").read_text(encoding="utf-8")
    assert core.startswith("const samples={")
    parsed = json.loads(core[len("const samples="):-1])
    assert "x" not in parsed["F01"] and parsed["F01"]["a"] == [[1, 2]]
    assert prepare(tmp_path)["prepared"] is False

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_two_ui_variants_share_backend_and_keep_demo_masking():
    original = ROOT / "deploy/winddesk/ui-original"
    web = ROOT / "deploy/winddesk/ui-atlas"
    for name in ("index.html", "app.js", "champion-inline.js", "champion-inline.css"):
        assert (original / name).is_file()
    for name in ("atlas.html", "atlas-app.js", "atlas-instruments.js", "screen.css"):
        assert (web / name).is_file()
    original_html = (original / "index.html").read_text(encoding="utf-8")
    original_js = (original / "champion-inline.js").read_text(encoding="utf-8")
    web_js = (web / "atlas-app.js").read_text(encoding="utf-8")
    web_html = (web / "atlas.html").read_text(encoding="utf-8")
    # Original style keeps its native navigation and places the compact panel in-place.
    assert "championInline" in original_html
    assert "id=\"atlas\"" not in original_html
    assert "champion-inline.js" in original_html
    assert "示范风电场" in original_js and "机组" in original_js and "24\\.75" in original_js and "109\\.75" in original_js
    # Web style reuses the live fleet-dashboard design assets and keeps original reachable.
    assert "atlas-screen.css" in web_html
    assert "atlas-instruments.js" in web_html
    assert "/index.html#dashboard" in web_html or "/index.html#" in web_html
    assert "示范风电场" in web_js and "24\\.75" in web_js and "109\\.75" in web_js
    assert "/api/atlas" in web_js
    # Package produces two independently launched Windows x64 Tauri zips.
    package = (ROOT / "scripts/package_winddesk_champion.py").read_text(encoding="utf-8")
    assert "WindDesk-Tauri-OriginalStyle-win-x64" in package
    assert "WindDesk-Tauri-WebStyle-win-x64" in package
    assert "WINDDESK_PROFILE=workspace" in package
    assert "ui_mode_atlas" in package
    # The old Tauri package name is preserved (never overwritten by the new variants).
    assert 'out / "WindDesk-Tauri-win-x64.zip"' not in package
    assert "旗开风电场" not in original_html + original_js + web_js + web_html

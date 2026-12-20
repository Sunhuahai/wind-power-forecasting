import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_NAMES = ["day-R3.wdmodel", "ET-Local-R2.wdmodel", "ultra-R3.wdmodel", "XGB-Residual-R2.wdmodel"]


def _fake_model(version: str, task: str = "ultra") -> bytes:
    manifest = {"format": "winddesk-model-1", "task": task, "version": version}
    body = {"manifest": manifest, "models": {}}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    pack = dict(body, sha256=hashlib.sha256(canonical).hexdigest())
    return json.dumps(pack, separators=(",", ":")).encode()


def test_candidate_model_loader_requires_exact_original_four(tmp_path):
    from scripts.package_winddesk_champion import CANDIDATE_MODEL_NAMES, load_candidate_models

    assert list(CANDIDATE_MODEL_NAMES) == CANDIDATE_NAMES
    for name in CANDIDATE_NAMES:
        (tmp_path / name).write_bytes(_fake_model(name.replace(".wdmodel", "")))
    loaded = load_candidate_models(tmp_path)
    assert sorted(loaded) == sorted(f"候选模型/{name}" for name in CANDIDATE_NAMES)

    bad = tmp_path / "candidate-missing"
    bad.mkdir()
    for name in CANDIDATE_NAMES[:-1]:
        (bad / name).write_bytes(_fake_model(name.replace(".wdmodel", "")))
    with pytest.raises(ValueError, match="四个原始 wdmodel"):
        load_candidate_models(bad)

    extra = tmp_path / "candidate-extra"
    extra.mkdir()
    for name in CANDIDATE_NAMES:
        (extra / name).write_bytes(_fake_model(name.replace(".wdmodel", "")))
    (extra / "readme.txt").write_text("not a model", encoding="utf-8")
    with pytest.raises(ValueError, match="四个原始 wdmodel"):
        load_candidate_models(extra)

    corrupt = tmp_path / "candidate-corrupt"
    corrupt.mkdir()
    for name in CANDIDATE_NAMES:
        data = _fake_model(name.replace(".wdmodel", ""))
        if name == "day-R3.wdmodel":
            obj = json.loads(data)
            obj["manifest"]["version"] = "tampered"
            data = json.dumps(obj, separators=(",", ":")).encode()
        (corrupt / name).write_bytes(data)
    with pytest.raises(ValueError, match="sha256"):
        load_candidate_models(corrupt)


@pytest.mark.skipif(
    not Path("runs/winddesk15/original/predictor.py").is_file()
    or not Path("runs/winddesk15/original/models").is_dir()
    or not Path("runs/winddesk15/original/候选模型").is_dir(),
    reason="local ignored WindDesk model fixtures not extracted",
)
def test_six_builtin_and_four_candidate_models_are_compatible():
    predictor_path = ROOT / "runs/winddesk15/original/predictor.py"
    spec = importlib.util.spec_from_file_location("winddesk_original_predictor", predictor_path)
    predictor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(predictor)
    builtin = {
        "ultra.wdmodel": "XGB-B", "ultra14.wdmodel": "GX-ultra-R4", "ultra15.wdmodel": "GX-ultra-R5",
        "day.wdmodel": "ET-1", "day14.wdmodel": "GX-day-R4", "day15.wdmodel": "GX-day-R5",
    }
    candidates = {
        "day-R3.wdmodel": "GX-day-R3", "ET-Local-R2.wdmodel": "ET-Local-R2",
        "ultra-R3.wdmodel": "GX-ultra-R3", "XGB-Residual-R2.wdmodel": "XGB-Residual-R2",
    }
    original_models = ROOT / "runs/winddesk15/original/models"
    candidate_models = ROOT / "runs/winddesk15/original/候选模型"
    assert sorted(p.name for p in original_models.glob("*.wdmodel")) == sorted(builtin)
    assert sorted(p.name for p in candidate_models.glob("*.wdmodel")) == sorted(candidates)
    for folder, expected in ((original_models, builtin), (candidate_models, candidates)):
        for name, version in expected.items():
            pack = json.loads((folder / name).read_bytes())
            model = predictor.Model(pack)
            assert model.meta["version"] == version
            assert model.key == pack["sha256"]
            assert predictor.digest({"manifest": pack["manifest"], "models": pack["models"]}) == model.key


def test_windows_packages_include_external_candidate_models_and_document_isolation():
    package = (ROOT / "scripts/package_winddesk_champion.py").read_text(encoding="utf-8") + "\n" + (
        ROOT / "src/windpower/fleet/winddesk_packaging.py"
    ).read_text(encoding="utf-8")
    server = (ROOT / "deploy/winddesk/server.py").read_text(encoding="utf-8")
    for token in ("day-R3.wdmodel", "ET-Local-R2.wdmodel", "ultra-R3.wdmodel", "XGB-Residual-R2.wdmodel",
                  "CANDIDATE_NOTE", "**candidate_models", "files.update(candidate_models)",
                  "WindDesk-Tauri-Unified-win-x64", "WindDesk-Tauri-Unified",
                  "atlas-cockpit.html", "atlas-cockpit-app.js", "winddesk-client.js", "unified.css"):
        assert token in package
    for token in ("WindDesk-Atlas", "WindDesk-Atlas-History", "WindDesk-History-1.5"):
        assert token in package
    assert "'WindDesk-Atlas' / 'workspace.sqlite3'" in server
    assert "'WindDesk-Atlas-History'" in server
    assert "=='WindDesk-Atlas-History'" in server

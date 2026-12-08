import pytest

from scripts.check_repository import violations


@pytest.mark.parametrize("name", [
    "data/raw/private.csv",
    "backups/dev.dump",
    "runs/d1_baseline/manifest.json",
    "src/.env.local",
    ".venv/lib/windpower.py",
    "artifacts/checkpoint.joblib",
    "docs/stray.md",
    "docs/extra/notes.md",
    "docs/周进展/2026-W49/00_本周总览.md",
    "周进展/2025-W53（附注）/00_本周总览.md",
    "周进展/2026-W49/附件/图片.png",
    "周进展/2026-W49/图片.png",
])
def test_rejects_files_that_bypass_repository_boundaries(name):
    assert len(violations([name])) == 1


def test_accepts_research_evidence_and_document_locations():
    assert violations([
        ".env.example",
        "artifacts/f01/per_lead.csv",
        "docs/README.md",
        "docs/研究记录/evaluation.md",
        "周进展/README.md",
        "周进展/2026-W49/00_本周总览.md",
        "周进展/2026-W49/归档/图片.png",
    ]) == []

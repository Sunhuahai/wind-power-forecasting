import pytest

from scripts.project_notes import SignedNote, _hash, _render


COMMIT = "a" * 40
METADATA = (
    "type: project-core-note\nsource_repository: wind-power-forecasting\n"
    f'source_commit: "{COMMIT}"\nsources:\n  - "README.md"\n'
)
BODY = "\n# 研究\n\n原始实测。\n"


def signed():
    return _render(METADATA + f'managed_sha256: "{_hash(METADATA, BODY)}"\n', BODY)


def test_replacement_has_verified_signature_and_new_source_commit():
    note = SignedNote.parse(signed())
    replacement = note.replacement("\n# 已更新\n", ("docs/README.md",), "b" * 40)
    updated = SignedNote.parse(replacement)
    assert note.source_commit == COMMIT
    assert updated.source_commit == "b" * 40
    assert updated.body == "\n# 已更新\n"
    assert '  - "docs/README.md"\n' in updated.metadata


def test_signature_accepts_wire_line_endings_but_rejects_modified_body():
    crlf = signed().replace("\n", "\r\n")
    assert SignedNote.parse(crlf).original == crlf
    with pytest.raises(ValueError, match="managed_sha256"):
        SignedNote.parse(signed().replace("实测", "预测"))

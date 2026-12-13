"""Check the published validation deck without opening any private run files."""

from xml.etree import ElementTree as ET
from zipfile import ZipFile

from scripts import build_v8_closure_deck as deck


def _paragraphs(archive, part):
    root = ET.fromstring(archive.read(part))
    return ["".join(p.itertext()) for p in root.findall(".//a:p", deck.NS)]


def test_w50_report_matches_validation_script():
    with ZipFile(deck.OUTPUT) as archive:
        slides = ET.fromstring(archive.read("ppt/presentation.xml")).find("p:sldIdLst", deck.NS)
        assert len(slides) == len(deck.NOTES) == len(deck.PAGES) + 1
        for page, (script, questions) in enumerate(deck.NOTES, 1):
            text = _paragraphs(archive, f"ppt/slides/slide{page}.xml")
            notes = _paragraphs(archive, f"ppt/notesSlides/notesSlide{page}.xml")
            root = ET.fromstring(archive.read(f"ppt/notesSlides/notesSlide{page}.xml"))
            for kind in ("body", "sldImg"):
                shape = next(s for s in root.findall(".//p:sp", deck.NS)
                             if s.find(".//p:ph", deck.NS).get("type") == kind)
                extent = shape.find("p:spPr/a:xfrm/a:ext", deck.NS)
                assert extent is not None and min(int(extent.get(k)) for k in ("cx", "cy")) > 0
            assert "讲稿" in notes and "可能提问" in notes
            assert all(line in notes for line in script.splitlines())
            assert len(questions) == 2
            for question, answer in questions:
                assert f"问：{question}" in notes and f"答：{answer}" in notes
            if page > 1:
                assert deck.FRAMES[page][0] in text
                assert all(label in text for label in deck.SECTIONS)
            assert not any(marker in line for line in text + notes
                           for marker in ("〔填写", "http://", "https://", "封存测试", "独立测试"))


def test_w50_optimization_notes_explain_each_plotted_step():
    for draw, stages in (
        (deck.progress, deck.ROLLING_STAGES),
        (deck.day_ahead_progress, deck.DAY_AHEAD_STAGES),
        (deck.day_four_progress, deck.DAY_FOUR_STAGES),
    ):
        script, _ = deck.NOTES[deck.PAGES.index(draw) + 1]
        for (_, previous, _), (version, score, _) in zip(stages, stages[1:]):
            paragraph = next(line for line in script.splitlines() if version in line)
            assert f"{score - previous:.3f} 个百分点" in paragraph
            assert "达标" in paragraph

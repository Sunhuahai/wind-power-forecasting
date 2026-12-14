"""Check the published validation deck without opening any private run files."""

from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest

from scripts import build_v8_closure_deck as deck


def _paragraphs(archive, part):
    root = ET.fromstring(archive.read(part))
    return ["".join(p.itertext()) for p in root.findall(".//a:p", deck.NS)]


@pytest.mark.parametrize("output,pages,notes_by_page,frames,sections", [
    (deck.OUTPUT, deck.PAGES, deck.NOTES, deck.FRAMES, deck.SECTIONS),
    (deck.SHORT_OUTPUT, deck.SHORT_PAGES, deck.SHORT_NOTES, deck.SHORT_FRAMES, deck.SHORT_SECTIONS),
])
def test_w50_report_matches_validation_script(output, pages, notes_by_page, frames, sections):
    with ZipFile(output) as archive:
        slides = ET.fromstring(archive.read("ppt/presentation.xml")).find("p:sldIdLst", deck.NS)
        assert len(slides) == len(notes_by_page) == len(pages) + 1
        for page, (script, questions) in enumerate(notes_by_page, 1):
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
            assert len(questions) == (8 if output == deck.SHORT_OUTPUT and page == 1 else 2)
            for question, answer in questions:
                assert f"问：{question}" in notes and f"答：{answer}" in notes
            if page > 1:
                assert frames[page][0] in text
                assert all(label in text for label in sections)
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


def test_published_thresholds_and_rolling_diagrams():
    with ZipFile(deck.OUTPUT) as archive:
        overview = _paragraphs(archive, "ppt/slides/slide13.xml")
        assert "141 / 162" in overview
        assert any("65%、60%、40%" in line for line in overview)
    with ZipFile(deck.SHORT_OUTPUT) as archive:
        assert len(deck.SHORT_NOTES) == 12
        opening = _paragraphs(archive, "ppt/slides/slide2.xml")
        assert {"超短期预测验证结果", "75.22%", "139 天", "2.831 MW"} <= set(opening)
        assert any("75.22%" in line for line in _paragraphs(archive, "ppt/slides/slide1.xml"))
        storage = _paragraphs(archive, "ppt/slides/slide4.xml")
        assert {"TimescaleDB 数据压缩与读取性能", "739.98 MiB", "130.23 MiB", "节省 82.4%",
                "1.4526", "1.4275", "1.8212", "1.9246", "耗时增加 5.7%"} <= set(storage)
        inventory = _paragraphs(archive, "ppt/slides/slide3.xml")
        for source in ("SCADA", "GFS", "IFS ENS", "GEFS", "AIFS Single"):
            assert any(source in line for line in inventory)
        assert inventory.count("2023-12-11") == 4
        assert {"2025-07-21", "2025-10-20", "截至 2026-04-19"} <= set(inventory)
        flow = _paragraphs(archive, "ppt/slides/slide8.xml")
        assert {"共享编码器", "单机特征直连", "共享特征", "10 × 64", "24 × 64",
                "10 × 24 × 64", "10 × 24", "预测头", "调整比例"} <= set(flow)
        assert flow.count("+") == 4
        assert ET.fromstring(archive.read("ppt/slides/slide8.xml")).findall(".//p:cxnSp", deck.NS)
        case = _paragraphs(archive, "ppt/slides/slide6.xml")
        for predictions in ([deck.CASE_BASELINE] * 24, deck.CASE_V7):
            mae = sum(abs(a - b) for a, b in zip(deck.CASE_ACTUAL, predictions, strict=True)) / 24
            assert f"{mae:.2f} MW" in case
        assert any("优选案例" in line and "91 批" in line for line in case)
        assert {"有功", "机舱", "U、V", "均值", "标准差", "分位数", "九点"} <= set(inventory)
        assert len(deck.CASE_ACTUAL) == len(deck.CASE_V7) == 24
        assert "ppt/media/closure-ultra-case.png" in archive.namelist()
        results = _paragraphs(archive, "ppt/slides/slide11.xml")
        assert {"75.219%", "75.218%", "2.831", "2.972", "LightGBM + 十机统计"} <= set(results)
        summary = _paragraphs(archive, "ppt/slides/slide12.xml")
        example = _paragraphs(archive, "ppt/slides/slide9.xml")
        assert {"约 3.04 MW", "约 4.16 MW"} <= set(example)
        assert any("5.317 MW" in line and "F01" in line for line in example)
        assert "5316.73" in deck.SHORT_NOTES[8][0]
        assert {"下周工作计划", "超短期", "日前", "中期", "天气预报的生成式局地降尺度调研"} <= set(summary)
        assert archive.read("ppt/media/flow-matching.png") == deck.DOWNSCALING_IMAGE.read_bytes()
        cover = _paragraphs(archive, "ppt/notesSlides/notesSlide1.xml")
        questions = [line for line in cover[cover.index("可能提问"):] if line.startswith("问：")]
        for source in ("SCADA", "美国 GFS", "IFS ENS", "GEFS", "欧洲 IFS 12Z", "AIFS Single 12Z"):
            assert any(source in question for question in questions)
        for page in range(1, 13):
            visible = _paragraphs(archive, f"ppt/slides/slide{page}.xml")
            assert not any("？" in line or "?" in line or "细则" in line for line in visible)
        assert not any("日前" in script or "中期" in script for script, _ in deck.SHORT_NOTES[:-1])

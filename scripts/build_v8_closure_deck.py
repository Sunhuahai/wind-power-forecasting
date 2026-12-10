"""生成 W50 阶段汇报，使用 ca7230b 台账的既有汇总和版本化融合权重。

运行 uv run python scripts/build_v8_closure_deck.py。传入 --refresh-template
时同步重建模板的四种内页，原样保留 W49 封面及其备注。
"""

import argparse
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import matplotlib as mpl

mpl.use("Agg")

from matplotlib import font_manager as fm, pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import MultipleLocator
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / ".agents/skills/wind-forecast-report/assets/template.pptx"
REPORT_TITLE = "V1–V8 算法框架与阶段验证"
OUTPUT = (
    ROOT / "周进展/2026-W50（12-07～12-13）/归档"
    / "W50_孙华海_风电功率预测_V1-V8算法框架与阶段验证.pptx"
)
ALPHA_CONFIG = ROOT / "configs/experiments/v7_us_01_ifs_spatial_3x3_rolling.json"

WIDTH, HEIGHT = 40 / 3, 7.5
LEFT, RIGHT = .64, 12.69
CONTENT = RIGHT - LEFT
TOP = 1.66
GAP = .22
HALF = (CONTENT - GAP) / 2
SECOND = LEFT + HALF + GAP
CANVAS, WHITE, GRID = "#F8F9FB", "#FFFFFF", "#E2E8F0"
INK, AXIS, GRAY, MUTED = "#1E293B", "#475569", "#64748B", "#94A3B8"
PURPLE, TEAL, AMBER, RED = "#660874", "#0F766E", "#D97706", "#DC2626"
PALE_PURPLE, PALE_TEAL, PALE_AMBER, PALE_RED = "#F6EFF8", "#F0FDFA", "#FFFBEB", "#FEF2F2"
SECTIONS = ("一、预测架构与数据集", "二、三类预测算法与演进", "三、反证消融与工程收官")
DEFAULT_SECTIONS = ("目前数据的情况", "模型的输入与输出", "算法的优化")

# 各版自身评分与同样本累计增量是两种口径，尤其是日前覆盖发生变化时。
US = (61.564, 68.280, 71.124, 72.514, 73.830, 73.830, 75.050, 75.219, 75.219)
D1 = (53.975, 55.656, 55.984, 55.984, 55.984, 58.980, 59.557, 59.557, 59.557)
D4 = (51.675, 53.042, 53.137, 53.137, 53.137, 56.358, 56.835, 56.835, 56.835)
INDEPENDENT = (
    ("日前 D+1", 3.337, 2.400, 4.294, "58.481% → 61.818%", "49 → 52", "95/183"),
    ("超短期", 4.263, 2.366, 6.375, "66.268% → 70.531%", "60 → 79", "117/183"),
    ("中期 D+4", 2.601, .996, 4.212, "54.192% → 56.793%", "43 → 51", "119/183"),
)
V8 = (
    ("超短期 GFS 3×3", "v8_us_01_gfs_spatial_3x3_rolling", (75.219, 75.107),
     "−0.112", (74.98, 75.33), (75.0, 75.1, 75.2, 75.3), "161/182", "99.990%",
     "139 → 137", "−2.20 kW", True),
    ("日前边界层切变与阵风", "v8_d1_01_pbl_shear_gust", (59.557, 59.279),
     "−0.277", (59.12, 59.76), (59.2, 59.4, 59.6), "162/182", "99.884%",
     "85 → 81", "+97.63 kW", False),
)

FONT_PREFERENCES = (
    "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "Microsoft YaHei",
    "WenQuanYi Micro Hei", "SimHei", "Noto Sans SC", "Heiti SC",
    "Hiragino Sans GB", "Arial Unicode MS",
)

EMU = 914400
NS = {
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
    "ct": "http://schemas.openxmlformats.org/package/2006/content-types",
    "ep": "http://schemas.openxmlformats.org/officeDocument/2006/extended-properties",
    "cp": "http://schemas.openxmlformats.org/package/2006/metadata/core-properties",
    "dc": "http://purl.org/dc/elements/1.1/",
}
for prefix in ("p", "a", "r", "ep", "cp", "dc"):
    ET.register_namespace(prefix, NS[prefix])


def tag(name):
    prefix, local = name.split(":")
    return f"{{{NS[prefix]}}}{local}"


def add(parent, element, **attrs):
    return ET.SubElement(parent, tag(element), {k: str(v) for k, v in attrs.items()})


def xml(root):
    if root.tag in (tag("ct:Types"), tag("rel:Relationships")):
        ET.register_namespace("", root.tag.partition("}")[0][1:])
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def solid(parent, color):
    add(add(parent, "a:solidFill"), "a:srgbClr", val=color.lstrip("#"))


def set_position(transform, x, y, width, height):
    for name, keys, values in (
        ("a:off", ("x", "y"), (x, y)),
        ("a:ext", ("cx", "cy"), (width, height)),
    ):
        for key, value in zip(keys, values, strict=True):
            transform.find(name, NS).set(key, str(round(value * EMU)))


def transform(parent, x, y, width, height):
    result = add(parent, "a:xfrm")
    add(result, "a:off")
    add(result, "a:ext")
    set_position(result, x, y, width, height)


def explicit_text(body, lines, font, size, color, bold=False, align="l"):
    for paragraph in body.findall("a:p", NS):
        body.remove(paragraph)
    for line in lines.split("\n"):
        paragraph = add(body, "a:p")
        add(add(paragraph, "a:pPr", algn=align), "a:buNone")
        run = add(paragraph, "a:r")
        style = add(run, "a:rPr", lang="zh-CN", sz=round(size * 100), b=int(bold))
        solid(style, color)
        for script in ("a:latin", "a:ea", "a:cs"):
            add(style, script, typeface=font)
        add(run, "a:t").text = line


class Slide:
    """从项目 PPTX 的现有包生成可编辑形状，保留封面、主题和备注母版。"""

    def __init__(self, root, font, relationships, media=None):
        self.root = root
        self.font = font
        self.common = root.find("p:cSld", NS)
        self.tree = self.common.find("p:spTree", NS)
        self.relationships = relationships
        self.media = {} if media is None else media
        self.next_id = 1 + max(int(node.get("id")) for node in self.tree.iter(tag("p:cNvPr")))

    def background(self, color):
        for old in self.common.findall("p:bg", NS):
            self.common.remove(old)
        bg = ET.Element(tag("p:bg"))
        props = add(bg, "p:bgPr")
        solid(props, color)
        add(props, "a:effectLst")
        self.common.insert(0, bg)

    def replace(self, shape_id, value, size, color, bold=False, align="l"):
        shape = next(
            item for item in self.tree.findall("p:sp", NS)
            if item.find("p:nvSpPr/p:cNvPr", NS).get("id") == str(shape_id)
        )
        shape.find("p:nvSpPr/p:cNvPr", NS).set("name", value.split("\n")[0])
        explicit_text(shape.find("p:txBody", NS), value, self.font, size, color, bold, align)
        return shape

    def _name(self, parent, label):
        add(parent, "p:cNvPr", id=self.next_id, name=label)
        self.next_id += 1

    def box(self, x, y, w, h, value="", *, size=15, color=INK, fill=None, stroke=None,
            radius=0, bold=False, align="l", font=None, name=None):
        shape = add(self.tree, "p:sp")
        nv = add(shape, "p:nvSpPr")
        self._name(nv, name or value.split("\n")[0] or "容器")
        add(nv, "p:cNvSpPr", txBox=int(fill is None))
        add(nv, "p:nvPr")
        props = add(shape, "p:spPr")
        transform(props, x, y, w, h)
        geom = add(props, "a:prstGeom", prst="roundRect" if radius else "rect")
        adj = add(geom, "a:avLst")
        if radius:
            add(adj, "a:gd", name="adj", fmla=f"val {round(100000 * min(.5, radius / (72 * min(w, h))))}")
        if fill is None:
            add(props, "a:noFill")
        else:
            solid(props, fill)
        line = add(props, "a:ln", w=9525)
        if stroke:
            solid(line, stroke)
        else:
            add(line, "a:noFill")
        if value:
            body = add(shape, "p:txBody")
            add(body, "a:bodyPr", wrap="none", anchor="ctr", lIns=0, rIns=0, tIns=0, bIns=0)
            add(body, "a:lstStyle")
            explicit_text(body, value, font or self.font, size, color, bold, align)
        return shape

    def card(self, x, y, w, h, title=None):
        self.box(x, y, w, h, fill=WHITE, stroke=GRID, radius=7, name=title or "白色卡片")
        if title:
            self.box(x + .23, y + .17, w - .46, .30, title, size=15, bold=True)

    def pill(self, x, y, w, value, *, color=TEAL, fill=PALE_TEAL, h=.29, size=10.5):
        self.box(x, y, w, h, value, size=size, color=color, fill=fill, radius=20, bold=True, align="ctr")

    def plot(self, name, draw, x, y, w, h, description):
        filename = f"ppt/media/closure-{name}.png"
        image_id = f"rIdChart{len(self.media) + 1}"
        fig = draw(w, h)
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message=r"Glyph .* missing from font")
                with BytesIO() as image:
                    fig.savefig(image, format="png", dpi=300, transparent=True)
                    self.media[filename] = image.getvalue()
        finally:
            plt.close(fig)
        add(self.relationships, "rel:Relationship", Id=image_id,
            Type=f"{NS['r']}/image", Target=f"/{filename}")
        picture = add(self.tree, "p:pic")
        nv = add(picture, "p:nvPicPr")
        self._name(nv, description)
        nv.find("p:cNvPr", NS).set("descr", description)
        add(add(nv, "p:cNvPicPr"), "a:picLocks", noChangeAspect=1)
        add(nv, "p:nvPr")
        contents = add(picture, "p:blipFill")
        add(contents, "a:blip").set(tag("r:embed"), image_id)
        add(add(contents, "a:stretch"), "a:fillRect")
        props = add(picture, "p:spPr")
        transform(props, x, y, w, h)
        add(add(props, "a:prstGeom", prst="rect"), "a:avLst")


def configure_fonts():
    installed = {face.name for face in fm.fontManager.ttflist}
    family = next((name for name in FONT_PREFERENCES if name in installed), None)
    if family is None:
        raise RuntimeError("缺少可用中文字体。请安装 Noto Sans CJK SC 后重试。")
    mpl.rcParams.update({
        "font.family": [family, "DejaVu Sans"],
        "font.size": 11,
        "axes.unicode_minus": True,
        "text.color": INK,
        "axes.labelcolor": AXIS,
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": .7,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": .7,
        "xtick.major.size": 3,
        "ytick.major.size": 0,
    })
    return family


def plot_axes(w, h, bounds=(.12, .16, .84, .79), grid="y"):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes(bounds)
    ax.grid(axis=grid)
    return fig, ax


def point_label(ax, x, y, value, color=INK, offset=(0, 7), size=10, align="center"):
    ax.annotate(
        value, (x, y), xytext=offset, textcoords="offset points", ha=align,
        va="bottom" if offset[1] >= 0 else "top", color=color, fontsize=size, weight="bold",
    )


def fade_under(ax, x, y, bottom):
    """透明度从基线渐变到 10%，图层裁剪到曲线下方。"""
    area = ax.fill_between(x, bottom, y, facecolor="none", edgecolor="none")
    gradient = np.empty((256, 1, 4))
    gradient[:, :, :3] = mpl.colors.to_rgb(PURPLE)
    gradient[:, :, 3] = np.linspace(0, .10, 256)[:, None]
    fill = ax.imshow(gradient, origin="lower", aspect="auto", interpolation="bilinear",
                     extent=(min(x), max(x), bottom, max(y)), zorder=1)
    fill.set_clip_path(area.get_paths()[0], ax.transData)


def chart_periods(w, h):
    fig, ax = plot_axes(w, h, (.17, .16, .78, .79), "x")
    rows = (
        ("训练", 678, "2023-12-11 至 2025-10-18", AXIS),
        ("验证", 182, "2025-10-20 至 2026-04-19", PURPLE),
        ("封存测试", 183, "2026-04-20 至 2026-10-19", AMBER),
    )
    # 用屏幕比例校正端点圆角，使不同横纵数据尺度下仍为胶囊形。
    ax.set(xlim=(0, 775), ylim=(-.42, 2.60), xticks=[0, 200, 400, 600],
           yticks=[2, 1, 0], yticklabels=[row[0] for row in rows], xlabel="日历天")
    scale = ax.get_data_ratio() * ax.bbox.width / ax.bbox.height
    for y, (_, days, dates, color) in zip((2, 1, 0), rows, strict=True):
        ax.add_patch(FancyBboxPatch(
            (0, y - .07), days, .245, boxstyle=f"round,pad=0,rounding_size={.12 / scale}",
            mutation_aspect=scale, facecolor=color, edgecolor="none", zorder=3,
        ))
        ax.annotate(str(days), (days, y + .053), xytext=(7, 0), textcoords="offset points",
                    color=color, fontsize=11, weight="bold", va="center")
        ax.text(0, y - .28, dates, va="center", fontsize=10.5, color=AXIS)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", pad=10)
    return fig


def chart_weight(w, h):
    fig, ax = plot_axes(w, h, (.13, .17, .81, .78))
    x = np.linspace(0, 100, 501)
    y = 1 / np.maximum(x / 100, .2) ** 2
    ax.axvspan(0, 20, color=PALE_PURPLE, zorder=0)
    fade_under(ax, x, y, 0)
    ax.axvline(20, ymax=25/29, color=PURPLE, lw=.8, ls=(0, (3, 3)), alpha=.7)
    ax.axhline(1, color=GRAY, lw=.8, ls=(0, (3, 3)))
    ax.plot(x, y, color=PURPLE, lw=2.5)
    ax.scatter([20, 100], [25, 1], color=[PURPLE, GRAY], s=25, zorder=4)
    point_label(ax, 20, 25, "25× 权重放大", PURPLE, (7, 5), 12, "left")
    point_label(ax, 100, 1, "1× 基准", GRAY, (-3, 8), 11, "right")
    ax.text(10, 13, "<20%\n低出力区", color=PURPLE, ha="center", va="center", fontsize=10)
    ax.set(xlim=(0, 104), ylim=(0, 29), xticks=range(0, 101, 20),
           yticks=range(0, 26, 5), xlabel="实测功率 / 容量（%）", ylabel="相对平方权重")
    return fig


def chart_causality(w, h):
    fig = plt.figure(figsize=(w, h))
    # 分轨使用各自的北京时间刻度。超短期在隔夜位置断轴，保留 10 分钟边界。
    tracks = (
        ("超短期", "04-15 10:30 起报", (-3, 5.1), -1/6, 0, 1/6, 4,
         [-3, -.5, 0, 1.5, 3, 4], ["04-14 08:00", "04-15 10:00", "10:30", "12:00", "13:30", "14:30"],
         (-3, -2.12), "IFS ENS 9h", "t−10m", "10:40–14:30  ·  24 档"),
        ("日前 D+1", "04-14 08:45 截止", (-53, 26), -48, -15.25, 0, 23 + 5/6,
         [-48, -24, -15.25, 0, 12, 24], ["04-13 00:00", "04-14 00:00", "08:45", "04-15 00:00", "12:00", "24:00"],
         (-40, -31), "IFS ENS 9h", "D−1 08:45", "00:00–23:50  ·  144 点"),
        ("中期 D+4", "04-11 08:45 截止", (-126, 27), -120, -87.25, 0, 23 + 5/6,
         [-120, -96, -72, -48, -24, 0, 24], ["04-10 00:00", "04-11", "04-12", "04-13", "04-14", "04-15", "24:00"],
         (-112, -103), "IFS ENS / GEFS 9h", "D−4 08:45", "00:00–23:50  ·  第 73–96h"),
    )
    for i, (task, issue_text, limits, observed, issue, start, end, ticks, tick_text,
            (init, available), weather, cutoff, result) in enumerate(tracks):
        y0 = .73 - .305 * i
        ax = fig.add_axes((.155, y0, .815, .247))
        fig.text(.008, y0 + .133, task, fontsize=15, weight="bold", color=INK)
        fig.text(.008, y0 + .039, issue_text, fontsize=10.5, color=AXIS)
        ax.set(xlim=limits, ylim=(0, 1), xticks=ticks, xticklabels=tick_text, yticks=[])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", labelsize=9.3, pad=3)

        history_end = observed + 23 + 5/6 if i else observed
        history_start = observed if i else -.98
        ax.plot([history_start, history_end], [.28, .28], lw=7, color="#CBD5E1", solid_capstyle="round")
        ax.scatter(history_end, .28, color=GRAY, s=20, zorder=4)
        if i:
            ax.text(history_start, .02, f"目标前 {48 if i == 1 else 120}h 的 SCADA",
                    fontsize=9.7, color=AXIS, va="bottom")
        else:
            ax.text(-.90, .34, "历史 SCADA", ha="right", fontsize=9.7, color=GRAY)
            for split in (-1.7, -1.6):
                ax.plot([split, split + .1], [-.04, .07], color=GRAY, lw=.75, clip_on=False)
            ax.vlines(observed, .10, .54, color=RED, linewidth=1.15, linestyles="--")
            ax.text(observed - .085, .13, "10:20  /  t−10m", color=RED, fontsize=9.7, ha="right")
        ax.plot([init, available], [.76, .76], color=AMBER, lw=1.45, marker="|", ms=7)
        ax.scatter(available, .76, color=AMBER, s=17, zorder=4)
        if i == 2:
            ax.text(init, .87, weather, color=AXIS, fontsize=9.6, va="bottom")
        else:
            ax.text((init + available) / 2, .87, weather, color=AXIS, fontsize=9.6,
                    ha="center", va="bottom")
        if i == 0:
            ax.text(available, .50, "17:00 可用", color=AXIS, fontsize=9.2, ha="center")
        gfs = ("四循环 GFS", "GFS 18Z / 12Z  ·  36h 上下文", "同批次 GFS 18Z / 12Z")[i]
        ax.text(issue - (limits[1] - limits[0]) * .018, .55, gfs,
                color=AXIS, fontsize=9.5, ha="right")
        ax.axvline(issue, ymin=.12, ymax=.85, color=PURPLE, lw=1.45)
        if i:
            ax.text(issue + (limits[1] - limits[0]) * .012, .55, cutoff,
                    color=PURPLE, fontsize=10, weight="bold")
        ax.plot([start, end], [.28, .28], lw=9, color=TEAL, solid_capstyle="round")
        ax.text((start + end) / 2, .45, result, color=TEAL, fontsize=10.2, weight="bold", ha="center")
    return fig


def chart_evolution(w, h):
    fig, ax = plot_axes(w, h, (.095, .13, .82, .77))
    x = np.arange(9)
    fade_under(ax, x, US, 48)
    for limit, color in ((65, GRAY), (60, AMBER)):
        ax.axhline(limit, color=color, lw=.9, ls=(0, (4, 4)), alpha=.72)
        ax.text(8.94, limit + (.63 if limit == 60 else .22), f"{limit}% 日线",
                ha="right", color=color, fontsize=9)
    series = (
        (US, PURPLE, 2.8, "超短期", [0, 1, 2, 3, 4, 6], (13, 9, 9, 10, 9, -12)),
        (D1, TEAL, 2.4, "日前 D+1", [0, 1, 2, 5], (7, 8, 7, 9)),
        (D4, GRAY, 2.0, "中期 D+4", [0, 1, 2, 5], (5, -8, -7, -9)),
    )
    for data, color, lw, label, indices, offsets in series:
        ax.plot(x, data, color=color, lw=lw, marker="o", ms=4.2, label=label, zorder=3)
        for i, dy in zip(indices, offsets, strict=True):
            dx = -3 if i == 0 and data is US else 0
            point_label(ax, i, data[i], f"{data[i]:.3f}", color, (dx, dy), 9.4)
        ax.scatter(x[-1], data[-1], s=86, color=color, edgecolor=WHITE, lw=1.5, zorder=5)
        dy = 19 if data is D1 else -10 if data is D4 else 9
        point_label(ax, x[-1], data[-1], f"{data[-1]:.3f}%", color, (10, dy), 12.3)
    ax.set(xlim=(-.36, 9.11), ylim=(48, 80), xticks=x,
           xticklabels=["基线", *(f"V{i}" for i in x[1:])], yticks=range(50, 76, 5))
    ax.legend(loc="lower left", bbox_to_anchor=(-.015, 1), frameon=False, ncols=3,
              fontsize=10, handlelength=2, columnspacing=1.45)
    return fig


def chart_waterfall(w, h):
    fig, ax = plot_axes(w, h)
    bottom = 58.5
    ax.bar(0, US[0] - bottom, bottom=bottom, width=.60, color=GRAY, zorder=3)
    ax.bar(8, US[7] - bottom, bottom=bottom, width=.60, color=PURPLE, zorder=3)
    point_label(ax, 0, US[0], f"{US[0]:.3f}%", AXIS, size=10)
    point_label(ax, 8, US[7], f"{US[7]:.3f}%", PURPLE, (0, 16), 11)
    for i in range(1, 8):
        previous, current = US[i - 1:i + 1]
        ax.hlines(previous, i - .70, i - .30, color=MUTED, lw=.8, ls="--")
        ax.bar(i, current - previous, bottom=previous, width=.60, color=TEAL, zorder=3)
        ax.hlines(current, i - .30, i + .30, color=TEAL, lw=1.1, zorder=4)
        point_label(ax, i, current, f"{current - previous:+.3f}", TEAL,
                    (0, 13 if i in (4, 5) else 7), 9.5)
    ax.hlines(US[7], 7.30, 7.70, color=MUTED, lw=.8, ls="--")
    ax.set(xlim=(-.62, 8.74), ylim=(bottom, 80), xticks=range(9),
           xticklabels=[*(f"V{i}" for i in range(8)), "终态"], yticks=[60, 65, 70, 75, 80],
           ylabel="日均准确率（%）")
    return fig


def chart_alpha(w, h):
    fig, ax = plot_axes(w, h, (.12, .28, .83, .64))
    alpha = json.loads(ALPHA_CONFIG.read_text())["product"]["lead_blend"]["frozen_alpha"]
    if len(alpha) != 24 or alpha[18:] != [1.0] * 6:
        raise ValueError("V7 冻结逐提前量融合权重与归档不一致")
    leads = np.arange(10, 241, 10)
    ax.axvspan(190, 240, color=PALE_PURPLE, zorder=0)
    fade_under(ax, leads, alpha, 0)
    ax.plot(leads, alpha, color=PURPLE, marker="o", ms=3.1, lw=2.2)
    point_label(ax, 10, alpha[0], "0.035", PURPLE, (3, 23), 10, "left")
    point_label(ax, 214, 1, "190–240m = 1.0", PURPLE, (0, -13), 10)
    ax.set(xlim=(0, 246), ylim=(0, 1.12), yticks=[0, .5, 1],
           xticks=[10, 60, 120, 180, 240], xlabel="提前量（分钟）", ylabel="网络权重 α")
    return fig


def chart_bias(w, h):
    fig, ax = plot_axes(w, h, (.12, .24, .82, .70))
    vals = (-4.495, -3.791, -3.017)
    ax.step(range(3), vals, where="mid", color=TEAL, lw=1.6)
    ax.scatter(range(3), vals, color=TEAL, s=35, edgecolor=WHITE, lw=.65, zorder=4)
    for i, val in enumerate(vals):
        point_label(ax, i, val, f"{val:.3f}", TEAL, (0, 4), 10.5)
    ax.set(xlim=(-.28, 2.29), ylim=(-4.85, -2.53), yticks=[-4.5, -3.5, -2.5],
           xticks=range(3), xticklabels=["无锚定", "1.0 锚定", "1.5 锚定 + IFS 3×3 等"])
    ax.tick_params(axis="both", labelsize=9.5)
    return fig


def chart_day_ahead(w, h):
    fig, ax = plot_axes(w, h, (.105, .15, .78, .75))
    x = np.arange(5)
    values = [D1[i] for i in [0, 1, 2, 5, 6]]
    days = [52, 68, 68, 82, 85]
    colors = [GRAY, "#D6C2DC", "#B895C1", "#93619D", PURPLE]
    ax.bar(x, np.array(values) - 50, bottom=50, width=.57, color=colors, zorder=2)
    ax.set(xlim=(-.58, 4.58), ylim=(50, 65), xticks=x,
           xticklabels=["W49", "V1", "V2", "V5", "V6"], yticks=range(50, 66, 5),
           ylabel="准确率（%）")
    ax.axhline(60, ls=(0, (3, 3)), color=AMBER, lw=.9)
    ax.text(-.40, 60.2, "60% 日线", color=AMBER, fontsize=8.7)
    for i, value in enumerate(values):
        color = WHITE if i in (0, 3, 4) else PURPLE
        point_label(ax, i, value, f"{value:.3f}", color, (0, -8), 10)
    other = ax.twinx()
    other.spines[["left", "bottom"]].set_visible(False)
    other.spines["right"].set_visible(True)
    other.plot(x, days, color=TEAL, marker="o", lw=2.2, ms=5, mec=WHITE, mew=.7)
    other.set(ylim=(5, 104), yticks=[20, 40, 60, 80, 100], ylabel="达标日（天）")
    other.tick_params(axis="y", colors=TEAL)
    other.yaxis.label.set_color(TEAL)
    for i, day in enumerate(days):
        point_label(other, i, day, f"{day}/{144 if i == 0 else 162}", TEAL,
                    (4, -11) if i in (1, 2) else (0, 6), 10)
    return fig


def chart_bands(w, h):
    fig, ax = plot_axes(w, h, (.23, .15, .70, .75), "x")
    ax.axvline(0, color=MUTED, lw=.75)
    errors = [(3.934, 3.989), (2.296, 2.008), (13.653, 11.236), (-11.411, -8.683)]
    for y, (old, new) in zip((3, 2, 1, 0), errors, strict=True):
        color = AMBER if y == 3 else TEAL
        ax.plot([old, new], [y, y], color=MUTED, lw=1.4, zorder=2)
        if y <= 1:
            ax.annotate("", (new, y), (old, y), arrowprops={
                "arrowstyle": "-|>", "color": GRAY, "lw": 1.05, "shrinkA": 4, "shrinkB": 4,
            })
        ax.scatter(old, y, color=GRAY, marker="s", s=51, zorder=3)
        ax.scatter(new, y, color=color, s=36, edgecolor=WHITE, lw=.7, zorder=4)
        point_label(ax, old, y, f"{old:.3f}", GRAY, (0, 8), 10.3)
        point_label(ax, new, y, f"{new:.3f}", color, (0, -8), 10.3)
    ax.set(xlim=(-15, 17), ylim=(-.48, 3.54), xticks=[-10, 0, 10],
           yticks=[3, 2, 1, 0], yticklabels=["低段 RMSE", "低段 Bias", "中段 RMSE", "中段 Bias"],
           xlabel="误差（MW）")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", pad=9)
    return fig


def chart_marginal(w, h, days=False):
    fig, ax = plot_axes(w, h, (.27, .16, .68, .80), "x")
    ax.axvline(0, color=GRAY, lw=.7)
    labels = ["GFS 3×3", "IFS ENS 点统计", "IFS ENS 3×3", "NOAA GEFS"]
    data = ([0, 14, 3, -3], [2, 10, 3, 5]) if days else (
        [.328, 2.996, .577, -.003], [.095, 3.220, .147, .330],
    )
    for i, (series, color) in enumerate(zip(data, (GRAY, PURPLE), strict=True)):
        yy = np.arange(3, -1, -1) + (.16 if i == 0 else -.16)
        for y, value in zip(yy, series, strict=True):
            ink = AMBER if value < 0 else color
            ax.barh(y, value, height=.19, color=ink, zorder=3)
            if abs(value) < .01:
                ax.scatter(value, y, color=ink, s=15, zorder=4)
            left = value <= 0
            amount = f"{value:+d}" if days else f"{value:+.3f}"
            ax.annotate(amount, (value, y), xytext=(-7 if left else 6, 0),
                        textcoords="offset points", ha="right" if left else "left",
                        va="center", color=ink, fontsize=10.5, weight="bold")
    limits = (-5.65, 16.5) if days else (-.81, 3.87)
    split = 7.2 if days else 1.12
    ax.add_patch(Rectangle((limits[0] + .04, -.005), split - limits[0], .38,
                           fc=PALE_AMBER, ec="#F6DEAA", lw=.65, zorder=0))
    ax.add_patch(Rectangle((limits[0] + .04, -.385), split - limits[0], .38,
                           fc=PALE_PURPLE, ec="#E9D8ED", lw=.65, zorder=0))
    ax.set(xlim=limits, ylim=(-.56, 3.55), xticks=[-5, 0, 5, 10, 15] if days else [0, 1, 2, 3],
           yticks=[3, 2, 1, 0], yticklabels=labels,
           xlabel="配对增量（天）" if days else "配对增量（pp）")
    ax.spines["left"].set_visible(False)
    return fig


def chart_independent(w, h):
    fig, ax = plot_axes(w, h, (.07, .16, .90, .84), "x")
    ax.axvline(0, color=GRAY, lw=.85, ls=(0, (4, 3)))
    for y, (_, delta, low, high, *_) in zip((2, 1, 0), INDEPENDENT, strict=True):
        ax.errorbar(delta, y, xerr=[[delta - low], [high - delta]], fmt="D",
                    ms=8, mec=WHITE, mew=1, color=TEAL, elinewidth=1.8, capsize=4, zorder=3)
    ax.set(xlim=(-.27, 6.72), ylim=(-.5, 2.5), yticks=[], xticks=range(7),
           xlabel="准确率增量（pp）  /  7 天日历块 Bootstrap 95% CI")
    ax.spines["left"].set_visible(False)
    return fig


MECHANISMS = (
    ("冗余输入", "同源梯度、跨源交互与\n近层切变的净信息有限", PURPLE),
    ("表达容量", "日前 d=96 扩容与图注意力\n均未改善验证得分", GRAY),
    ("工况代理", "可用度硬解耦与高风低发\n代理误判可能抵消收益", AMBER),
    ("日线阈值", "局部点误差下降时，\n日均准确率仍可能下降", RED),
)


def chart_ablations(w, h):
    fig = plt.figure(figsize=(w, h))
    panels = (
        ((-.049, .066), (-.35, .13), .025, [
            (-.019, -.016, "v4_us_01a", 2, (-.040, -.075)),
            (-.012, -.287, "v7_us_02", 1, (.022, -.287)),
            (.028, -.089, "v5_us_01b", 2, (.063, -.050)),
            (-.003, -.112, "v8_us_01", 3, (.034, -.175)),
        ]),
        ((-.073, .34), (-.98, .19), .10, [
            (.264, -.255, "v7_d1_02", 0, (.322, -.115)),
            (.148, -.879, "v7_d1_03", 1, (.308, -.835)),
            (.152, -.277, "v8_d1_01", 0, (.118, -.455)),
        ]),
    )
    for i, (xlim, ylim, step, cases) in enumerate(panels):
        ax = fig.add_axes((.085 + .49 * i, .18, .397, .79))
        ax.grid()
        ax.fill_between([xlim[0], 0], 0, ylim[1], color=PALE_TEAL, zorder=0)
        ax.axhline(0, color=GRAY, lw=.8, ls="--")
        ax.axvline(0, color=GRAY, lw=.8, ls="--")
        if i == 0:
            ax.text(xlim[0] + .002, .085, "双门禁晋级区",
                    fontsize=8.8, color=TEAL, weight="bold")
        for x, y, name, mechanism, label_at in cases:
            color = MECHANISMS[mechanism][2]
            ax.scatter(x, y, color=color, marker="o" if i == 0 else "D",
                       s=46, edgecolor=WHITE, lw=.7, zorder=4)
            ax.annotate(f"{name}\n{y:+.3f} pp", xy=(x, y), xytext=label_at,
                        fontsize=9.3, color=color, weight="bold",
                        ha="left" if label_at[0] < x else "right", va="center",
                        bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": .94, "pad": 1.3},
                        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": .65})
        ax.set(xlim=xlim, ylim=ylim)
        ax.tick_params(labelsize=9)
        ax.xaxis.set_major_locator(MultipleLocator(step))
        ax.yaxis.set_major_locator(MultipleLocator(.1 if i == 0 else .25))
    fig.text(.53, .008, "Δ 中出力 RMSE（MW）", ha="center", color=AXIS, fontsize=10.5)
    return fig


def chart_v8(w, h, values, limits, ticks):
    fig, ax = plot_axes(w, h, (.135, .25, .81, .72), "x")
    for y, value, color in zip((1, 0), values, (GRAY, RED), strict=True):
        ax.barh(y, value - limits[0], left=limits[0], color=color, height=.42, zorder=3)
        ax.annotate(f"{value:.3f}%", (value, y), xytext=(6, 0), textcoords="offset points",
                    va="center", color=color, fontsize=12, weight="bold")
    ax.set(xlim=limits, ylim=(-.46, 1.46), yticks=[1, 0], yticklabels=["对照", "V8"],
           xticks=ticks)
    ax.spines["left"].set_visible(False)
    return fig


FRAMES = {
    2: ("预测架构与数据集",
        "十台风机共用数据底座，超短期、日前和中期分别建模。",
        "W49 十机数据记录 §1、§11   /   V1–V8 研究台账 §1、§13"),
    3: ("广西评分与验证口径",
        "用十机求和的原生 10 分钟功率计算研究代理分数，按共同完整日比较方案。",
        "研究台账 §1、§4、§8、§13   /   official_site_accuracy = null"),
    4: ("三类预测任务的输入、输出与发布因果",
        "以 2026-04-15 为目标日。历史观测按各任务的截止规则进入模型，未来窗口用同一时刻的实测评分。",
        "研究台账 §3、§4、§10–12   /   缺口保留掩码   /   容量、标准化、早停及融合校准在训练侧拟合"),
    5: ("V1–V8 验证演进与最终 Champion",
        "验证选型期 2025-10-20 至 2026-04-19（182 天）。三类任务均为原生 10 分钟广西研究代理准确率。",
        "研究台账 §13.3   /   虚线为每日达标阈值   /   pp = 百分点"),
    6: ("超短期联合残差、实时同化与空间梯度",
        "24 个提前量对齐到同一目标后取均值。共同 161/182 个完整日，达标阈值 65%。",
        "研究台账 §7、§9、§11–13   /   权重取自 v7_us_01 的 frozen_alpha   /   Bias = 预测 − 实测"),
    7: ("日前 D+1 异构融合与双源空间上下文",
        "DayTransformer（0.6888）学习整日风场演变，LightGBM（0.3112）补充逐点映射。",
        "研究台账 §4、§10、§11、§13.3   /   图中为各版本自身样本   /   低段端点来自两次验证 metrics.json"),
    8: ("中期 D+4 多中心集合的边际价值",
        "每项增量相对于上一配置。日前与 D+4 的各项局部对照均有 162/182 个共同完整日。",
        "研究台账 §6、§10、§11   /   7 天日历块 Bootstrap   /   D+4 考核窗口为 73–96h"),
    9: ("V1 独立测试一次验收与防泄漏审计",
        "先冻结方案，再对留出期 2026-04-20 至 2026-10-19（183 天）做一次评分。",
        "研究台账 §4–5、§13   /   相同实测哈希、日期、风机与起报键   /   原生 10 分钟广西研究代理"),
    10: ("反证消融与未通过门禁的四类路线",
         "每点与当轮对照同样本配对。超短期 161/182 日，日前 162/182 日。",
         "研究台账 §8、§10、§12、§13.4   /   横纵轴刻度按任务分别设置   /   Δ = 候选减该轮对照"),
    11: ("V8 两项零调参验证与工程复核",
         "超短期补四循环 GFS 3×3，日前补边界层切变与阵风。训练超参数与融合权重沿用冻结值。",
         "研究台账 §11–13   /   验证期 182 天   /   耗时为 RTX 4060 上的历史整轮记录"),
    12: ("阶段总结与后续物理突破",
         "当前交付冻结三类验证选型。后续以更细的气象数据和真实调度标记补充可检验的物理信息。",
         "研究台账 §10–13   /   采用原生 10 分钟研究代理   /   正式场站准确率字段保持 null"),
}


def cover(slide):
    slide.replace(4, "项目阶段汇报   ·   2026 W50", 12, WHITE, True, "ctr")
    title = slide.replace(5, f"广西十机风电功率预测：\n{REPORT_TITLE}", 35, WHITE, True)
    set_position(title.find("p:spPr/a:xfrm", NS), .82, 1.89, 7.05, 1.42)
    subtitle = slide.replace(6, "超短期 10–240 分钟  ·  日前 D+1  ·  中期 D+1～D+7", 17, "#F4ECF7")
    set_position(subtitle.find("p:spPr/a:xfrm", NS), .86, 3.35, 7.05, .40)
    slide.box(.88, 4.24, 6.82, .31, "预测架构   机组实测与天气预报接入三类预测模型", size=13.5, color=WHITE)
    slide.box(.88, 4.66, 6.82, .31, "数据划分   678 天训练、182 天验证、183 天封存测试", size=13.5, color=WHITE)
    presenter = slide.replace(8, "汇报人  孙华海", 12, "#F4ECF7")
    set_position(presenter.find("p:spPr/a:xfrm", NS), .86, 5.28, 4.0, .30)
    slide.replace(9, "2026 年 12 月", 12, "#F4ECF7")


CHROME = ("导航白底", "导航底线")


def body_frame(slide, page, section, title, subtitle, source, *, sections=SECTIONS, example=False):
    if example:
        slide.background(CANVAS)
        slide.box(0, 0, WIDTH, .42, fill=WHITE, name=CHROME[0])
        slide.box(0, .42, WIDTH, .75/72, fill=GRID, name=CHROME[1])

    cell = WIDTH / 3
    for index, label in enumerate(sections):
        active = index == section
        slide.box(cell * index, .035, cell, .30, label, size=13.2,
                  color=PURPLE if active else GRAY, bold=active, align="ctr")
    slide.box(cell * (section + .5) - .27, .36, .54, 2.5/72, fill=PURPLE,
              radius=2, name="当前章节指示条")
    slide.box(LEFT, .66, CONTENT, .56, title, size=30, bold=True)
    slide.box(LEFT, 1.29, CONTENT, .24, subtitle, size=13.1, color=AXIS)
    slide.box(LEFT, 7.08, 11.50, .21, source, size=9.5, color=MUTED)
    slide.box(RIGHT - .55, 7.08, .55, .21, f"{page:02d}", size=10, color=MUTED, align="r")


def caption(slide, value, *, y=6.71, x=LEFT, w=CONTENT, size=11):
    slide.box(x, y, w, .25, value, size=size, color=AXIS)


def page_architecture(slide):
    left_w = 6.30
    x = LEFT + left_w + GAP
    right_w = RIGHT - x
    slide.card(LEFT, TOP, left_w, 4.94, "从原始输入到三类功率预测")
    slide.card(x, TOP, right_w, 4.94, "训练、验证与封存时间窗")
    slide.pill(x + right_w - 1.79, TOP + .17, 1.54, "装机 52.16 MW",
               color=PURPLE, fill=PALE_PURPLE)
    slide.plot("periods", chart_periods, x + .08, 2.54, right_w - .24, 3.46,
               "训练 678 天、验证 182 天、封存测试 183 天")
    caption(slide, "2025-10-19 为拟合间隔，仅作为可见历史。", y=6.14, x=x + .23, w=right_w - .45)

    diagram_left = LEFT + .23
    diagram_w = left_w - .46
    center = diagram_left + diagram_w / 2
    input_w = (diagram_w - .18) / 2
    slide.box(center - (diagram_w + .18) / 4, 3.39, (diagram_w + .18) / 2, 1/72, fill=MUTED)
    slide.box(center, 3.39, 1/72, .25, fill=MUTED)
    for i, (title, detail) in enumerate((
        ("机组 SCADA 实测", "10 台 · 1,441,296 条原始记录"),
        ("数值天气预报", "GFS / IFS ENS / GEFS"),
    )):
        xx = diagram_left + i * (input_w + .18)
        slide.box(xx + input_w / 2, 3.12, 1/72, .28, fill=MUTED)
        slide.card(xx, 2.38, input_w, .76)
        slide.box(xx + .14, 2.51, input_w - .28, .22, title, size=12.5, bold=True, align="ctr")
        slide.box(xx + .14, 2.82, input_w - .28, .20, detail, size=10.3, color=AXIS, align="ctr")

    slide.box(center, 4.42, 1/72, .33, fill=MUTED)
    branch_w = (diagram_w - .36) / 3
    branch_span = 2 * (branch_w + .18)
    slide.box(center - branch_span / 2, 4.74, branch_span, 1/72, fill=MUTED)
    slide.card(diagram_left, 3.64, diagram_w, .80)
    slide.box(diagram_left, 3.76, diagram_w, .25, "时空对齐与按截止取数", size=13.4, bold=True, align="ctr")
    slide.box(diagram_left, 4.11, diagram_w, .20, "PostgreSQL 数据快照 · 清洗重复键 · 保留缺失掩码",
              size=10.9, color=AXIS, align="ctr")
    products = (
        ("超短期", "10–240 分钟", "持续法 + 残差网络"),
        ("日前", "D+1", "树模型 + 日序列网络"),
        ("中期", "D+1～D+7", "按提前日融合"),
    )
    for i, (task, horizon, model) in enumerate(products):
        xx = diagram_left + i * (branch_w + .18)
        slide.box(xx + branch_w / 2, 4.74, 1/72, .27, fill=MUTED)
        slide.card(xx, 5.00, branch_w, .91)
        slide.box(xx, 5.10, branch_w, .25, task, size=12.8, color=PURPLE, bold=True, align="ctr")
        slide.box(xx, 5.40, branch_w, .18, horizon, size=10.7, bold=True, align="ctr")
        slide.box(xx, 5.66, branch_w, .17, model, size=9.8, color=AXIS, align="ctr")
    caption(slide, "原生 10 分钟输出   /   中期重点考核 D+4", y=6.14, x=diagram_left, w=diagram_w)
    caption(slide, "SCADA 为监控与数据采集系统。十台机组标称容量合计为 8 × 5.27 MW + 2 × 5.0 MW。")


def page_scoring(slide):
    slide.card(LEFT, TOP, HALF, 4.94, "广西误差相对权重")
    slide.plot("weight", chart_weight, LEFT + .23, 2.30, HALF - .46, 3.69,
               "以满发权重为 1，20% 及以下出力的相对平方权重为 25")
    caption(slide, "误差按 max(P_true, 0.2C) 归一化，C 为容量。", y=6.13, x=LEFT + .24, w=HALF - .48)
    slide.card(SECOND, TOP, HALF, 4.94, "训练、选型与独立检验")
    steps = (
        ("训练集", "拟合标准化、容量代理、早停及融合权重。\n日前早期对高风低发训练记录使用 0.25 倍权重。"),
        ("验证集", "在相同有效点和共同完整日比较。\n同时看准确率、达标日、整体与中段 RMSE、负 Bias。"),
        ("独立测试", "冻结 V1 后一次验收，随后封存。\nV2–V8 的选型结论均来自验证集。"),
    )
    for i, (title, detail) in enumerate(steps):
        y = 2.32 + i * 1.31
        xx = SECOND + .23
        if i:
            slide.box(xx, y - .13, HALF - .46, .75/72, fill=GRID)
        slide.box(xx, y, HALF - .46, .32, title, size=14.5, color=PURPLE, bold=True)
        slide.box(xx, y + .39, HALF - .46, .59, detail, size=12.6, color=AXIS)
    caption(slide, "正式场站口径还需并网点 15 分钟实测和核定容量。")


def page_causality(slide):
    slide.card(LEFT, TOP, CONTENT, 4.97, "从截止前可用信息到未来评分窗口")
    slide.box(6.25, 1.86, 6.16, .24,
              "GFS 公开时标 public_at ≤ 截止   /   IFS ENS、GEFS 起报后 9h 可用",
              size=10.8, color=AXIS, align="r")
    slide.plot("causality", chart_causality, .88, 2.44, 11.53, 3.77,
               "三轨因果时间轴。冷灰为历史 SCADA，紫色为发布截止，绿色为未来评分窗口，琥珀为集合延迟。")
    caption(slide, "横轴为北京时间，各轨独立刻度，超短期在隔夜处断轴。Z 为 UTC，73–96h 为产品提前日编号。",
            y=6.32, x=.89, w=11.62, size=10.5)
    caption(slide, "集合归档采用 9h 保守可用规则，逐批历史公开时标待核验。")


def page_evolution(slide):
    w = 8.14
    slide.card(LEFT, TOP, w, 4.94, "十机求和日均准确率（%）")
    slide.plot("evolution", chart_evolution, .87, 2.41, w - .48, 3.91,
               "超短期、日前、中期 D+4 的基线至 V8 验证轨迹，平段为沿用上一代配置。")
    cards = (
        ("超短期 10–240m   /   V7", "75.219%", "+13.655 pp", "139/161 达标日", PURPLE),
        ("日前 D+1   /   V6", "59.557%", "+6.341 pp", "85/162 达标日", TEAL),
        ("中期 D+4   /   V6", "56.835%", "+5.160 pp", "72/162 达标日", GRAY),
    )
    x = LEFT + w + GAP
    for i, (label, value, delta, days, color) in enumerate(cards):
        y = TOP + i * 1.72
        slide.card(x, y, RIGHT - x, 1.50)
        slide.box(x + .12, y + .17, 3/72, 1.16, fill=color, radius=2)
        slide.box(x + .31, y + .15, 3.11, .22, label, size=12, color=AXIS, bold=True)
        slide.box(x + .30, y + .39, 3.14, .62, value, size=32, color=PURPLE, bold=True,
                  font="DejaVu Sans Mono")
        slide.pill(x + .31, y + 1.10, 1.12, delta)
        slide.box(x + 1.58, y + 1.10, 1.77, .29, days, size=11.4, color=AXIS)
    caption(slide, "折线为各版本自身得分。右侧增量与初始基线配对，共同完整日依次为 161、144、162。")


def page_ultra_short(slide):
    x, w = 7.60, RIGHT - 7.60
    slide.card(LEFT, TOP, x - LEFT - GAP, 4.94, "V0–V7 验证准确率瀑布")
    slide.pill(4.69, TOP + .17, 2.38, "+13.655 pp   /   66 → 139 天")
    slide.plot("waterfall", chart_waterfall, .86, 2.43, 6.23, 3.63,
               "超短期从 V0 的 61.564% 到 V7 的 75.219%，共同 161 日提高 13.655 pp。")
    caption(slide, "V5 沿用 V4。浮动柱标注相邻代际变化（pp）。", y=6.19, x=.88, w=6.20)
    slide.card(x, TOP, w, 2.73, "24 档冻结软融合权重")
    slide.plot("alpha", chart_alpha, x + .17, 2.24, w - .33, 2.07, "frozen_alpha 随提前量增加，190–240 分钟权重为 1.0。")
    slide.card(x, 4.59, w, 2.01, "中出力 Bias（MW）")
    slide.plot("bias", chart_bias, x + .21, 5.13, w - .43, 1.42,
               "中出力平均偏差从 −4.495 收窄至 −3.791 和 −3.017 MW。")
    caption(slide, "短档以上一时刻功率为主，长档逐步交给联合残差网络。")


def page_day_ahead(slide):
    slide.card(LEFT, TOP, HALF, 4.94, "准确率与达标日")
    slide.card(SECOND, TOP, HALF, 4.94, "分出力段误差")
    slide.plot("day-ahead", chart_day_ahead, .90, 2.41, HALF - .55, 3.92,
               "W49、V1、V2、V5、V6 的研究代理准确率与各自完整日内达标天数。")
    slide.box(SECOND + 3.08, 1.85, 2.60, .24, "■ W49    ● V6", size=10.7, color=GRAY, align="r")
    slide.plot("bands", chart_bands, SECOND + .21, 2.41, HALF - .45, 3.92,
               "W49 至 V6 的中段 RMSE 从 13.653 降到 11.236 MW，Bias 从 −11.411 收至 −8.683 MW。")
    caption(slide, "共同 144 日 +6.341 pp。共同点低段 RMSE −0.023 MW，中段 RMSE −2.396 MW。")


def page_midterm(slide):
    slide.card(LEFT, TOP, HALF, 4.34, "准确率边际变化（pp）")
    slide.card(SECOND, TOP, HALF, 4.34, "达标天数边际变化")
    slide.pill(4.19, TOP + .17, 1.00, "日前 D+1", color=GRAY, fill=CANVAS)
    slide.pill(5.28, TOP + .17, 1.03, "中期 D+4", color=PURPLE, fill=PALE_PURPLE)
    slide.plot("marginal-score", chart_marginal, .84, 2.32, HALF - .39, 3.52,
               "NOAA GEFS 在 D+1 准确率 −0.003 pp，在 D+4 准确率 +0.330 pp。")
    slide.plot("marginal-days", lambda w, h: chart_marginal(w, h, days=True),
               SECOND + .19, 2.32, HALF - .38, 3.52,
               "NOAA GEFS 在 D+1 少 3 个达标日，在 D+4 多 5 个达标日。")
    slide.card(LEFT, 6.20, CONTENT, .60)
    slide.box(.87, 6.35, 1.41, .28, "NOAA GEFS", size=13.7, bold=True)
    slide.pill(2.39, 6.36, 2.42, "D+1   −0.003 pp   /   −3 天", color=AMBER, fill=PALE_AMBER)
    slide.pill(4.99, 6.36, 2.42, "D+4   +0.330 pp   /   +5 天", color=PURPLE, fill=PALE_PURPLE)
    slide.box(7.73, 6.36, 4.49, .29, "D+4 的 95% CI 为 [+0.029, +0.661] pp", size=11.5, color=AXIS)


def page_independent(slide):
    slide.card(LEFT, TOP, CONTENT, 4.98, "冻结 V1 相对初始基线的配对增益")
    slide.pill(9.02, 1.83, 3.41, "测试集已永久封存 · V2–V8 零接触",
               color=PURPLE, fill=PALE_PURPLE, h=.32)
    plot_y, plot_h = 2.71, 3.63
    slide.plot("independent", chart_independent, 2.17, plot_y, 5.06, plot_h,
               "已入账的 V1 一次验收结果。三类任务的配对置信区间均位于零线右侧。")
    cols = ((7.43, 1.68, "增量与区间（pp）"), (9.30, 1.86, "基线 → V1 准确率"), (11.40, 1.04, "达标日"))
    slide.box(.89, 2.32, 1.3, .23, "预测任务", size=10.6, color=GRAY, bold=True)
    for x, w, label in cols:
        slide.box(x, 2.32, w, .23, label, size=10.6, color=GRAY, bold=True)
    slide.box(.88, 2.63, 11.56, .75/72, fill=GRID)
    for index, (label, delta, low, high, accuracy, days, coverage) in enumerate(INDEPENDENT):
        mid = plot_y + plot_h * .84 * (index + .5) / 3
        slide.box(.89, mid - .22, 1.27, .25, label, size=13.2, bold=True)
        slide.box(.89, mid + .08, 1.27, .25, f"共同 {coverage}", size=9.8, color=GRAY)
        slide.box(7.43, mid - .22, 1.68, .26, f"+{delta:.3f} pp", size=14, color=TEAL, bold=True)
        slide.box(7.43, mid + .08, 1.83, .22, f"[{low:+.3f}, {high:+.3f}]", size=10.5, color=AXIS)
        slide.box(9.30, mid - .13, 1.96, .26, accuracy, size=11.2)
        slide.box(11.40, mid - .13, 1.04, .26, days, size=12.5, bold=True)
        if index < 2:
            slide.box(.88, mid + .505, 11.56, .75/72, fill=GRID)
    caption(slide, "三条配对区间下限均高于零。V2–V8 的选型证据来自验证集。")


def page_ablations(slide):
    card_w = 8.72
    slide.card(LEFT, TOP, card_w, 4.98, "日均准确率与中出力误差的配对变化")
    slide.box(.93, 2.22, 2.16, .22, "超短期", size=12.5, bold=True)
    slide.box(5.12, 2.22, 2.16, .22, "日前 D+1", size=12.5, bold=True)
    slide.box(.93, 2.52, 2.43, .20, "Δ 准确率（pp）", size=9.7, color=AXIS)
    slide.plot("ablations", chart_ablations, .88, 2.79, 8.20, 3.37,
               "超短期和日前分面象限。左上为准确率上升且中出力 RMSE 下降。")
    caption(slide, "晋级还需核对过线日、整体误差、负 Bias、覆盖与耗时。", y=6.20, x=.91, w=8.11)
    x = LEFT + card_w + GAP
    for i, (title, body, color) in enumerate(MECHANISMS):
        y = TOP + i * 1.275
        slide.card(x, y, RIGHT - x, 1.15)
        slide.box(x + .20, y + .23, .10, .10, fill=color, radius=8)
        slide.box(x + .40, y + .14, 2.48, .26, title, size=13.8, bold=True)
        slide.box(x + .40, y + .49, 2.56, .49, body, size=10.7, color=AXIS)
    caption(slide, "右侧四类机制解释基于本场站与本验证窗。")


def page_v8(slide):
    for x, (title, exp, values, delta, limits, ticks, coverage, fields, days, rmse, structure) in zip(
        (LEFT, SECOND), V8, strict=True,
    ):
        slide.card(x, TOP, HALF, 4.07, title)
        slide.pill(x + HALF - 1.40, TOP + .16, 1.17, f"{delta} pp", color=RED, fill=PALE_RED)
        slide.box(x + .24, 2.18, HALF - .46, .23, exp, size=10.4, color=GRAY)
        slide.plot(exp.split("_", 3)[1], lambda w, h: chart_v8(w, h, values, limits, ticks),
                   x + .19, 2.57, HALF - .38, 1.65, f"{title}：对照与 V8 配对准确率，采用局部刻度。")
        slide.box(x + .23, 4.26, HALF - .46, .75/72, fill=GRID)
        slide.box(x + .24, 4.40, HALF - .46, .23, f"共同完整日 {coverage}     新增字段覆盖 {fields}",
                  size=11.7, color=AXIS)
        slide.box(x + .24, 4.76, HALF - .46, .23, f"达标日 {days}     整体 ΔRMSE {rmse}",
                  size=11.7, color=AXIS)
        slide.pill(x + .23, 5.20, 1.17, "精度 FAIL", color=RED, fill=PALE_RED)
        slide.pill(x + 1.53, 5.20, 1.31, "结构 PASS" if structure else "结构 FAIL",
                   color=TEAL if structure else RED, fill=PALE_TEAL if structure else PALE_RED)
    badges = (("268 passed", "历史全量测试 · 7 skipped"),
              ("逐字节复现", "关闭开关回归"),
              ("102–109 s/轮", "最终三类方案"))
    w = (CONTENT - 2 * GAP) / 3
    for i, (value, description) in enumerate(badges):
        x = LEFT + i * (w + GAP)
        slide.card(x, 5.94, w, .66)
        slide.box(x + .21, 6.10, 1.65, .28, value, size=14, color=PURPLE, bold=True)
        slide.box(x + 1.86, 6.11, 1.84, .27, description, size=9.9, color=AXIS, align="r")
    caption(slide, "条形使用各任务局部准确率刻度。差值使用未舍入值。覆盖分母分别为滚动目标位置与截止前 18Z 小时槽。",
            size=10.7)


def roadmap(slide, labels, details, y):
    w = (CONTENT - 2 * GAP) / 3
    start = LEFT + .24
    slide.box(start + .20, y + .225, 2 * (w + GAP), 1.15/72, fill=GRID)
    for i, (label, detail) in enumerate(zip(labels, details, strict=True)):
        x = start + i * (w + GAP)
        slide.box(x, y, .47, .47, f"{i+1:02d}", size=12, color=PURPLE, fill=WHITE,
                  stroke=GRID, radius=24, align="ctr", bold=True)
        slide.box(x, y + .65, w - .35, .34, label, size=15.3, bold=True)
        slide.box(x, y + 1.08, w - .35, .38, detail, size=11.7, color=AXIS)


def conclusion_cards(slide, cards, y, h):
    w = (CONTENT - 2 * GAP) / 3
    for i, (title, lines) in enumerate(cards):
        x = LEFT + i * (w + GAP)
        slide.card(x, y, w, h)
        slide.box(x + .24, y + .20, .45, 3/72, fill=PURPLE, radius=2)
        slide.box(x + .24, y + .38, w - .48, .30, title, size=15.2, bold=True)
        for line_index, line in enumerate(lines):
            slide.box(x + .24, y + .91 + line_index * .35, w - .48, .29, line, size=13.2,
                      color=PURPLE if i == 1 else AXIS, bold=i == 1)


def page_closure(slide):
    cards = (
        ("建模方法", ("按发布边界增加信息", "按广西误差权重对齐目标", "用精度与偏置双门禁复核")),
        ("验证成绩", ("超短期   75.219%", "日前 D+1   59.557%", "中期 D+4   56.835%")),
        ("工程复现", ("冻结配置与数据快照", "保留同样本报告与门禁收据", "关闭开关可逐字节复核")),
    )
    conclusion_cards(slide, cards, TOP, 2.09)
    slide.card(LEFT, 4.02, CONTENT, 2.59, "下一阶段的物理验证")
    roadmap(slide, ("3–9 km 中尺度 NWP", "真实限电与检修标记", "新的未见时间窗"),
            ("对照 0.25° 网格，量化局地风场信息。", "用调度记录校验可用度与代理误判。",
             "预注册在线独立检验与评分。"), 4.76)
    caption(slide, "先用共同样本量化局地风场与可用度信息的增量，再开展前瞻检验。")


def template_examples(slide, index):
    if index == 0:
        w = 8.20
        slide.card(LEFT, TOP, w, 4.94, "〔主要数据图〕")
        slide.box(LEFT + .27, 2.40, w - .54, 3.92, "〔置入趋势图或主对照图〕",
                  size=14, color=GRAY, align="ctr")
        x = LEFT + w + GAP
        for i, label in enumerate(("关键数值", "共同样本", "配对增益")):
            y = TOP + i * 1.72
            slide.card(x, y, RIGHT - x, 1.50)
            slide.box(x + .12, y + .17, 3/72, 1.16, fill=(PURPLE, GRAY, TEAL)[i], radius=2)
            slide.box(x + .31, y + .24, 2.85, .28, label, size=13.5, bold=True)
            slide.box(x + .31, y + .68, 2.85, .42, "〔填写〕", size=21, color=PURPLE, bold=True)
    elif index == 1:
        for x, title, prompt in ((LEFT, "〔主结果〕", "〔选择主比较，标明单位与样本〕"),
                                 (SECOND, "〔分解分析〕", "〔分段误差、子群对比或结构图〕")):
            slide.card(x, TOP, HALF, 4.94, title)
            slide.box(x + .25, 2.40, HALF - .50, 3.92, prompt, size=14, color=GRAY, align="ctr")
    elif index == 2:
        slide.card(LEFT, TOP, CONTENT, 4.94, "〔流程或时间轴〕")
        for i, label in enumerate(("历史输入", "可用时标与截止", "目标窗口与实测对照")):
            y = 2.60 + i * 1.14
            slide.box(.89, y, 2.64, .25, label, size=13, bold=True)
            slide.box(3.85, y + .12, 8.50, 1/72, fill=GRID)
            slide.box(4.34 + i * 2.70, y + .075, .10, .10, fill=PURPLE, radius=6)
            slide.box(3.85, y + .34, 8.50, .23, "〔填写来源、关键时点或目标范围〕", size=11, color=GRAY)
    else:
        conclusion_cards(slide, (("方法", ("〔填写保留机制〕",)), ("成绩", ("〔填写主要指标〕",)),
                                 ("证据", ("〔填写验证口径〕",))), TOP, 1.80)
        slide.card(LEFT, 3.72, CONTENT, 2.88, "〔后续验证路线〕")
        roadmap(slide, ("〔补齐观测〕", "〔共同样本验证〕", "〔独立检验〕"),
                ("〔填写数据与时标〕", "〔填写核对指标〕", "〔填写验证窗口〕"), 4.56)


# One substantial narration and one or two audience questions per slide.
NOTES = (
    (
        "今天汇报广西十台风机 V1–V8 的阶段验证结果。我们把机组实测和天气预报接到三类任务上，"
        "分别预测未来十分钟至四小时、次日整日和未来一至七天，中期重点看第 4 日。"
        "先介绍数据怎样进入预测流水线，以及 678 天训练、182 天验证、183 天封存测试的划分，再讲各代的改动和 V8 复核。"
        "指标统一按场站十机求和的原生 10 分钟研究代理口径展示。V1 的一次验收与后续各代验证选型在汇报中分开展示。",
        (
            ("三类产品是否共用一个预测模型？",
             "三类任务有各自的输入截止、提前量和选型配置。它们共用数据因果、配对评估和发布审计协议。"),
        ),
    ),
    (
        "左边是数据到预测的流程。SCADA 是风机监控与数据采集系统，交付的 30 个文件共含 1,441,296 条原始十分钟记录，"
        "十台机组标称容量合计 52.16 MW。数值天气预报来源包括美国全球预报系统 GFS、欧洲中期天气预报中心集合 IFS ENS"
        "和美国全球集合预报系统 GEFS，本轮分别用到 IFS ENS 的 51 个成员和 GEFS 的 31 个成员。"
        "时空对齐后，从 PostgreSQL 快照按各任务截止取数并保留缺失掩码。超短期融合持续法与残差网络，"
        "日前融合 LightGBM 和 DayTransformer，中期在未来七天上按提前日融合，重点看 D+4。"
        "右边是 678 天训练、182 天验证和 183 天封存测试。2025 年 10 月 19 日只作为后续可见历史。",
        (
            ("这些 SCADA 记录都进入了模型吗？",
             "1,441,296 条是交付的原始行数。清洗时归并重复机组时刻键，训练与评分按各任务的有效点和完整日计算。"),
            ("为什么此处有 183 天测试，但报告中的共同完整日更少？",
             "183 是留出期的日历长度，配对评分只使用同一任务下实测和两侧预测都完整的日期。"),
        ),
    ),
    (
        "左图按考核分母 max(P_true, 0.2C) 的反比平方计算，以满发权重为 1。"
        "对相同大小的功率误差，出力在容量 20% 及以下时，平方项权重是满发的 25 倍。"
        "平均绝对误差（MAE）是绝对误差的均值，均方根误差（RMSE）是均方误差的平方根，Bias 为预测减实测的均值。"
        "验证同时查看整体和中段 RMSE 与负 Bias，以识别中段持续欠预测。"
        "训练侧用前向折的折外预测（OOF）校准融合。超短期 V2 的 30 天扩展重训在验证期同样本配对中增加 0.199 pp，"
        "95% 区间为 [+0.051, +0.341] pp。V1 冻结后仅验收一次，后续选型都在验证集完成。",
        (
            ("为什么 20% 以下的曲线是平台？",
             "分母的下限为 0.2 倍容量。出力继续降低时，平方权重维持 25 倍。"),
            ("为什么现在报的是研究代理分数？",
             "52.16 MW 是机组型号的标称合计。正式口径需要并网点 15 分钟实测和核定容量。"),
        ),
    ),
    (
        "用 4 月 15 日举例，超短期在 10:30 起报时最晚读取 10:20 的 SCADA，"
        "四循环 GFS 只从已公开批次中选择，IFS ENS 00Z 起报加 9 小时后才具备保守可用资格。"
        "它输出 10:40 至 14:30 的 24 个提前量。日前在 4 月 14 日 08:45 截止，使用 GFS 18Z 主通道、12Z 前缀、"
        "4 月 13 日 00Z 的 IFS ENS，以及目标时刻提前 48 小时的 SCADA，预测 4 月 15 日的 144 个点。"
        "中期在 4 月 11 日 08:45 截止，天气批次进一步前移并叠加 4 月 10 日 00Z 的 IFS ENS 和 GEFS。"
        "GEFS 和 IFS ENS 使用 9 小时保守延迟，GFS 用可核对的实际公开时标。未来拿同一目标时刻的实测做对照。",
        (
            ("为什么中期写 73–96 小时，但业务截止时钟是 08:45？",
             "73–96 小时是第 4 日产品的名义提前日编号。图上同时给出实际北京时间截止和目标日，"
             "两种标记服务于不同的时间计量。"),
            ("历史集合的实际发布时间能逐批证明吗？",
             "当前快照无法核对逐批公开或现场收报时刻。研究使用保守的起报后 9 小时可用时标，"
             "实际运营时可用本地收报日志进一步核对。"),
        ),
    ),
    (
        "这张图汇总验证窗上的实际晋级路径，横轴平段表示沿用已经入选的方案。"
        "超短期最显著的一步是 V1 的分提前量路由，V4 的实时同化组合与 V6 接入 IFS ENS 继续提分。"
        "日前和中期在 V5 接入 IFS ENS 点统计时出现共同跃迁。最终三类得分分别为 75.219%、59.557% 和 56.835%，"
        "对应 139/161、85/162 和 72/162 个达标日。右侧增量来自最终配置对初始基线的直接配对，日前只使用共同 144 日。"
        "虚线代表单日考核阈值，达标日数逐日判定。",
        (
            ("为什么日前 59.557% 减 53.975% 得不到 +6.341 pp？",
             "59.557% 来自 V6 自身完整的 162 日。直接配对使用基线也完整的 144 日，"
             "V6 在共同日上的得分是 60.316%，两者相差 +6.341 pp。"),
            ("W49 的 51.93% 能和这条日前曲线对比吗？",
             "51.93% 是逐台等权日均准确率。图中 53.975% 是同一 W49 锚点的十机求和日均准确率。"),
        ),
    ),
    (
        "左图每一级的浮动柱表示该代相邻验证成绩之差。基线是最近可见功率持续法，最后达到 75.219%，"
        "对同一批 161 日累计提高 13.655 个百分点，达标从 66 天升到 139 天。V3 联合十台风机预测功率残差，"
        "并逐档混合持续法和网络。V4 把残差有界化，引入起报前最后一格机舱风速与 GFS 风的差值作为同化信息，"
        "V6–V7 再加入 IFS 的集合点统计与空间梯度。右图的权重来自冻结配置，前 10 分钟网络贡献约 3.5%，"
        "190 分钟后网络权重为 1。下图从无锚定到 1.0 锚定再到 1.5 锚定加 V4–V7 组合，"
        "中出力 Bias 依次缩小到 −4.495、−3.791 和 −3.017 MW。",
        (
            ("最后一次 Bias 改善能归因于锚定从 1.0 加到 1.5 吗？",
             "无锚定与 1.0 是可直接对照的权重修补。最后一点叠加了 1.5 锚定、有界残差、"
             "同化和两代 IFS 输入，体现整条演进路径的净结果。"),
            ("为什么不用短期硬路由？",
             "同为 1.0 锚定时，切回硬路由少 2 个达标日，准确率低 0.171 pp。"
             "冻结软融合保留短档持续法的优势，同时让网络随提前量逐步接管。"),
        ),
    ),
    (
        "日前的结构是轻量异构融合。DayTransformer 读同批次 36 小时上下文并学习整日与多机相关性，"
        "LightGBM 负责目标 24 小时的逐点非线性映射。约 11 万参数的序列成员权重是 0.6888，"
        "树成员权重是 0.3112，来自训练内前向折。GFS 18Z 与 12Z 提供主通道和前缀，"
        "加入 GFS 与 IFS 的空间梯度后，中出力 RMSE 从 13.653 降到 11.236 MW，"
        "Bias 从 −11.411 收窄到 −8.683 MW。左图按各模型自身完整日显示 52/144 至 85/162。"
        "右图也展示各版本自身样本的端点，独立覆盖变化会影响低段 RMSE。共同样本下低段 RMSE 下降 0.023 MW，"
        "中段下降 2.396 MW。达标日同口径对比是 52 到 78 天。",
        (
            ("低出力 RMSE 的圆点为什么略向右？",
             "两份运行的自身覆盖为 14,311 与 14,509 个低段点，端点分别为 3.934 与 3.989 MW。"
             "同一批 14,311 个共同点上，低段 RMSE 降 0.023 MW，低段 Bias 降 0.327 MW。"),
            ("序列成员的权重能继续提高吗？",
             "V7 的重标定把序列权重调低后，整体 RMSE 仍增加 0.33 kW。扩大到 d=96 也降低准确率，"
             "因此保留已验证的冻结权重和模型宽度。"),
        ),
    ),
    (
        "四组均是相对于上一步配置的边际增量。GFS 3×3 在日前提高 0.328 个百分点，在 D+4 提高 0.095。"
        "最大的一步来自 IFS ENS 点统计，日前增加 2.996 个百分点和 14 个达标日，"
        "D+4 增加 3.220 个百分点和 10 个达标日。后续 IFS ENS 3×3 给两类任务各增加 3 个达标日。"
        "31 成员的 GEFS 在日前几乎不改变平均得分并少 3 个达标日，D+4 则提高 0.330 个百分点且多 5 天。"
        "对本项目，一种物理解释是提前期越长，初值误差和模式差异逐步增长，跨中心集合更有机会提供互补的风场信息。"
        "这仍是当前场站和验证窗上的证据。",
        (
            ("D+4 增加 GEFS 后，所有误差项都改善了吗？",
             "整体 RMSE 降 1.32 kW，但中段 RMSE 增加 0.051 MW，整体负 Bias 扩大 48.42 kW。"
             "当轮门禁采用准确率、达标日、覆盖和整体 RMSE，因此方案通过。"),
            ("能把 GEFS 的增益自动推广到其他提前日吗？",
             "该实验仅改变 D+4，其余六个提前日的预测逐行一致。其他提前日需要单独的同样本验证。"),
        ),
    ),
    (
        "这一页只复述在研究台账中保存的 V1 一次验收结果。先冻结三份配置、权重和方案，再用 183 天独立留出期"
        "对每份候选和初始基线各评分一次。对照使用相同的实测哈希、日期、机组和起报键。"
        "通过 7 天日历块重采样估计配对增量的 95% 置信区间，三条区间全部位于零的右侧。"
        "三个产品的达标日、MAE 和 RMSE 均改善，汇总 Bias 的绝对值则均增加。"
        "到这里完成了 V1 的独立验收，之后 V2–V8 的结论只来自验证集，历史测试窗永久封存。",
        (
            ("为什么 183 天只比较 95、117 和 119 个完整日？",
             "183 是留出窗口的日历日数。配对准确率只用两侧预测和实测都完整的日期，"
             "避免把单侧覆盖扩张与准确率变化混在一起。"),
            ("现有结果能支持 V8 的独立泛化结论吗？",
             "这三项区间对应 V1 冻结配置。当前各代方案的独立泛化仍需要新的未见时间窗。"),
        ),
    ),
    (
        "横轴为候选相对当轮对照的中出力 RMSE 变化，越靠左表示越小。纵轴越高表示日均准确率增益越大。"
        "绿区给出两个核心指标的方向，实际门禁还会检查达标日、Bias、覆盖与耗时。"
        "超短期的图注意力、V4 软降权和 V8 GFS 空间特征都有中段 RMSE 局部降低，但日均准确率均下降。"
        "日前扩容、显式跨源组合和垂直切变代理同时降低得分并增加中段 RMSE。"
        "观察可归为四类：输入冗余、容量与样本不匹配、训练工况代理误判、非加权点误差和达标阈值背离。"
        "这些是与数据现象一致的解释，单个消融无法确认全部物理因果。",
        (
            ("图注意力为什么未入选？",
             "中出力 RMSE 约降 0.012 MW，但准确率降 0.287 pp，达标 139 降到 136，"
             "且 142.89 秒超过 130 秒的耗时限制。"),
            ("可用度硬解耦能解释功率，为什么仍被淘汰？",
             "V5 的代理可用度合成版达标由 132 降到 128，中段 RMSE 增 0.028 MW，"
             "并超过当轮耗时限制。后续需要真实状态记录检验代理的命中率。"),
        ),
    ),
    (
        "V8 把最后两个数据缺口补齐后做了两项零调参对照。超短期 GFS 滚动瓦片覆盖 99.990% 的目标位置，"
        "具有 55,168 条归档预报小时，准确率从 75.219% 降到 75.107%，达标少 2 天。"
        "日前切变与阵风的 18Z 槽位截止前覆盖 99.884%，准确率从 59.557% 降到 59.279%，达标少 4 天，"
        "整体 RMSE 增加 97.63 kW。两项没有晋级。关闭功能开关后，两个回归的预测 Parquet、指标 JSON 和逐日 CSV"
        "与原产物逐字节一致。历史全量测试通过 268 项、跳过 7 项。最终三个配置单轮分别约 109、107、102 秒。",
        (
            ("为什么日前两个显示值相减与表中差值相差 0.001 pp？",
             "台账用未舍入的配对结果计算差值。先把两个绝对值显示到三位再相减，会放大末位舍入误差。"),
            ("两种覆盖率能直接比较吗？",
             "超短期分母是滚动起报的所有未来目标位置。日前分母是所审计的 18Z 小时槽位，"
             "两种覆盖率用来检查各自的输入质量。"),
        ),
    ),
    (
        "阶段交付包括三部分。第一是按发布时标组织输入、按广西误差几何对齐的建模方法。第二是冻结验证选型，"
        "超短期 75.219%，日前 59.557%，中期 D+4 56.835%。第三是配置、快照、配对比较和关闭开关的回归证据。"
        "下一阶段先把 3–9 km 中尺度数值天气预报接入，量化比 0.25° 全球网格更细的局地风场是否能带来有效增量。"
        "同时引入实际限电和检修记录，核对高风低发属于天气偏差还是调度事件。最后预注册新时间窗的在线独立检验，"
        "以同样本的达标日和分出力段误差验证新增物理信息的效果。",
        (
            ("先补哪项数据最可能解释当前误差？",
             "高分辨率天气能检验空间解析度。真实限电与检修标记能检验高风低发原因。"
             "两路信息回答不同问题，接入后先用单变量配对量化增益。"),
            ("新窗口如何避免再次被用于调参？",
             "提前冻结配置、数据可用规则和门禁，登记窗口的起止时间，保留预测与发布日志，"
             "到期仅按预注册条件独立评分。"),
        ),
    ),
)


def speaker_notes(template, script, questions, font):
    notes = deepcopy(template)
    shape = next(
        item for item in notes.findall(".//p:sp", NS)
        if item.find(".//p:ph", NS).get("type") == "body"
    )
    lines = ["讲稿", script, "", "可能提问"]
    for question, answer in questions:
        lines.extend((f"问：{question}", f"答：{answer}"))
    body = shape.find("p:txBody", NS)
    explicit_text(body, "\n".join(lines), font, 12, INK)
    for paragraph in body.findall("a:p", NS):
        value = paragraph.find("a:r/a:t", NS).text
        if value in {"讲稿", "可能提问"}:
            paragraph.find("a:r/a:rPr", NS).set("b", "1")
    return notes


def update_presentation_parts(parts, page_count, title, author):
    presentation = ET.fromstring(parts["ppt/presentation.xml"])
    size = presentation.find("p:sldSz", NS)
    if (int(size.get("cx")), int(size.get("cy"))) != (round(WIDTH * EMU), round(HEIGHT * EMU)):
        raise ValueError("项目模板画布尺寸已改变，需要复核布局")
    slide_list = presentation.find("p:sldIdLst", NS)
    slide_list.clear()
    relationships = ET.fromstring(parts["ppt/_rels/presentation.xml.rels"])
    for relationship in list(relationships):
        if relationship.get("Type") == f"{NS['r']}/slide":
            relationships.remove(relationship)
    content_types = ET.fromstring(parts["[Content_Types].xml"])
    for item in list(content_types):
        if item.get("PartName", "").startswith(("/ppt/slides/", "/ppt/notesSlides/", "/ppt/embeddings/")):
            content_types.remove(item)
        elif item.get("Extension") == "xlsx":
            content_types.remove(item)
    if not any(item.get("Extension") == "png" for item in content_types):
        add(content_types, "ct:Default", Extension="png", ContentType="image/png")
    for page in range(1, page_count + 1):
        rel_id = f"rIdReportSlide{page}"
        add(slide_list, "p:sldId", id=255 + page).set(tag("r:id"), rel_id)
        add(relationships, "rel:Relationship", Id=rel_id, Type=f"{NS['r']}/slide",
            Target=f"/ppt/slides/slide{page}.xml")
        for folder, stem in (("slides", "slide"), ("notesSlides", "notesSlide")):
            add(content_types, "ct:Override", PartName=f"/ppt/{folder}/{stem}{page}.xml",
                ContentType=f"application/vnd.openxmlformats-officedocument.presentationml.{stem}+xml")
    parts["ppt/presentation.xml"] = xml(presentation)
    parts["ppt/_rels/presentation.xml.rels"] = xml(relationships)
    parts["[Content_Types].xml"] = xml(content_types)
    app = ET.fromstring(parts["docProps/app.xml"])
    for field in ("Slides", "Notes"):
        prop = app.find(f"ep:{field}", NS)
        if prop is None:
            prop = add(app, f"ep:{field}")
        prop.text = str(page_count)
    parts["docProps/app.xml"] = xml(app)
    core = ET.Element(tag("cp:coreProperties"))
    add(core, "dc:title").text = title
    add(core, "dc:creator").text = author
    parts["docProps/core.xml"] = xml(core)


def package_shell(originals, page_count, title, author):
    parts = {name: data for name, data in originals.items()
             if not name.startswith(("ppt/slides/", "ppt/notesSlides/", "ppt/embeddings/"))}
    for part in ("slides/slide", "slides/_rels/slide", "notesSlides/notesSlide", "notesSlides/_rels/notesSlide"):
        ext = ".xml.rels" if "/_rels/" in part else ".xml"
        name = f"ppt/{part}1{ext}"
        parts[name] = originals[name]
    update_presentation_parts(parts, page_count, title, author)
    return parts


def redirect(relationships, kind, target):
    rel = next(item for item in relationships if item.get("Type") == f"{NS['r']}/{kind}")
    rel.set("Target", target)


def new_body(originals, page, font, *, example):
    rels = ET.fromstring(originals["ppt/slides/_rels/slide2.xml.rels"])
    redirect(rels, "notesSlide", f"/ppt/notesSlides/notesSlide{page}.xml")
    root = ET.fromstring(originals["ppt/slides/slide2.xml"])
    slide = Slide(root, font, rels)
    retained = []
    for shape in list(slide.tree)[2:]:
        name = next(shape.iter(tag("p:cNvPr"))).get("name")
        if not example and name in CHROME:
            retained.append(name)
        else:
            slide.tree.remove(shape)
    if not example and set(retained) != set(CHROME):
        raise ValueError("模板内页缺少新版导航。请先使用 --refresh-template 重建模板。")
    slide.next_id = 1 + max(int(node.get("id")) for node in slide.tree.iter(tag("p:cNvPr")))
    return slide


def save_page(parts, originals, slide, page, narration, questions):
    slide_part = f"ppt/slides/slide{page}.xml"
    note_template = ET.fromstring(originals["ppt/notesSlides/notesSlide2.xml"])
    note_rels = ET.fromstring(originals["ppt/notesSlides/_rels/notesSlide2.xml.rels"])
    redirect(note_rels, "slide", f"/{slide_part}")
    parts[slide_part] = xml(slide.root)
    parts[f"ppt/slides/_rels/slide{page}.xml.rels"] = xml(slide.relationships)
    parts[f"ppt/notesSlides/notesSlide{page}.xml"] = xml(
        speaker_notes(note_template, narration, questions, slide.font)
    )
    parts[f"ppt/notesSlides/_rels/notesSlide{page}.xml.rels"] = xml(note_rels)
    parts.update(slide.media)


def build_template(originals, font):
    parts = package_shell(originals, 5, "风电功率预测项目汇报模板", "风电功率预测项目")
    titles = ("主图与关键指标", "两项证据对照", "预测流程与时间轴", "阶段结论与验证路线")
    subtitles = (
        "用主图解释变化，用侧卡标出读者最需要核对的结果。",
        "在两张卡片中对齐比较对象、单位和样本范围。",
        "按时序标出历史输入、可用时标和未来评分窗口。",
        "列出已验证结论，并说明接下来如何补充证据。",
    )
    for i, (title, subtitle, section) in enumerate(zip(titles, subtitles, (0, 1, 1, 2), strict=True)):
        page = i + 2
        slide = new_body(originals, page, font, example=True)
        body_frame(slide, page, section, title, subtitle, "〔填写台账来源或评估口径〕",
                   sections=DEFAULT_SECTIONS, example=True)
        template_examples(slide, i)
        save_page(parts, originals, slide, page, subtitle,
                  (("图中的结论如何复核？", "〔填写样本范围、口径和台账位置〕"),))
    return parts


def build_report(originals, font):
    parts = package_shell(originals, 12, f"广西十机风电功率预测：{REPORT_TITLE}", "孙华海")
    first = Slide(ET.fromstring(originals["ppt/slides/slide1.xml"]), font,
                  ET.fromstring(originals["ppt/slides/_rels/slide1.xml.rels"]))
    cover(first)
    save_page(parts, originals, first, 1, *NOTES[0])
    pages = (
        page_architecture, page_scoring, page_causality, page_evolution, page_ultra_short,
        page_day_ahead, page_midterm, page_independent, page_ablations, page_v8, page_closure,
    )
    for page, draw in enumerate(pages, 2):
        slide = new_body(originals, page, font, example=False)
        section = 0 if page <= 4 else 1 if page <= 9 else 2
        body_frame(slide, page, section, *FRAMES[page])
        draw(slide)
        save_page(parts, originals, slide, page, *NOTES[page - 1])
    return parts


def write_package(output, parts):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".w50-deck-", dir=output.parent) as staging:
        candidate = Path(staging) / output.name
        with ZipFile(candidate, "w") as archive:
            for name, data in sorted(parts.items()):
                archive.writestr(ZipInfo(name), data, ZIP_DEFLATED, compresslevel=6)
        candidate.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--refresh-template", action="store_true", help="同步重建项目模板内页")
    args = parser.parse_args()
    if args.output.resolve() == TEMPLATE.resolve():
        parser.error("--output 必须与项目模板路径不同")
    with ZipFile(TEMPLATE) as template:
        originals = {name: template.read(name) for name in template.namelist()}
    font = configure_fonts()
    if args.refresh_template:
        originals = build_template(originals, font)
    report = build_report(originals, font)
    if args.refresh_template:
        write_package(TEMPLATE, originals)
        print(TEMPLATE)
    write_package(args.output, report)
    print(args.output)


if __name__ == "__main__":
    main()

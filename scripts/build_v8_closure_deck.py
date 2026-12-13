"""生成 W50 阶段汇报，使用 V1–V8 验证集台账和同样本配对汇总。

运行 uv run python scripts/build_v8_closure_deck.py。传入 --refresh-template
时同步重建模板的四种内页，原样保留 W49 封面及其备注。
"""

import argparse
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import matplotlib as mpl

mpl.use("Agg")

from matplotlib import font_manager as fm, pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / ".agents/skills/wind-forecast-report/assets/template.pptx"
REPORT_TITLE = "V1–V8 算法框架与阶段验证"
OUTPUT = (
    ROOT / "周进展/2026-W50（12-07～12-13）/归档"
    / "W50_孙华海_风电功率预测_V1-V8算法框架与阶段验证.pptx"
)
WIDTH, HEIGHT = 40 / 3, 7.5
LEFT, RIGHT = .64, 12.69
CONTENT = RIGHT - LEFT
TOP = 1.66
GAP = .22
HALF = (CONTENT - GAP) / 2
SECOND = LEFT + HALF + GAP
CANVAS, WHITE, GRID = "#F8F9FB", "#FFFFFF", "#E2E8F0"
INK, AXIS, GRAY, MUTED = "#1E293B", "#475569", "#64748B", "#94A3B8"
PURPLE, TEAL, RED = "#660874", "#0F766E", "#DC2626"
PALE_AMBER = "#FFFBEB"
SECTIONS = ("预测结果与数据", "模型与天气预报", "误差分析与下一步")
DEFAULT_SECTIONS = ("目前数据的情况", "模型的输入与输出", "算法的优化")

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


def point_label(ax, x, y, value, color=INK, offset=(0, 7), size=10, align="center", background="none"):
    ax.annotate(
        value, (x, y), xytext=offset, textcoords="offset points", ha=align,
        va="bottom" if offset[1] >= 0 else "top", color=color, fontsize=size, weight="bold",
        bbox={"facecolor": background, "edgecolor": "none", "pad": .6},
    )


# 数值来自验证集，保留汇总快照，便于没有本机 runs 的同事复现汇报。
# 第 2 页为 compare_experiments(各自初始对照, 入选配置) 的同日差及 7 天块区间。
TASKS = ("超短期", "日前 D+1", "中期 D+4")
GAINS = ((13.655, 11.755, 15.608), (6.341, 4.133, 8.288), (5.160, 3.503, 6.790))
# v6_d1_01_ifs_ens_spatial_3x3 验证首日，十机求和，每小时 6 点平均，单位 MW。
OBSERVED = (12.04, 11.14, 10.13, 11.28, 2.65, 7.70, 16.93, 16.98, 16.96, 14.91, -.01, -.06,
            3.22, 7.20, 7.17, 14.22, 18.46, 18.78, 18.51, 21.96, 21.75, 19.74, 19.55, 19.55)
FORECAST = (18.27, 17.91, 17.64, 17.34, 17.39, 17.36, 16.75, 16.70, 14.97, 13.64, 12.85, 12.65,
            12.43, 12.13, 12.41, 12.95, 15.25, 17.44, 20.86, 22.26, 21.35, 21.26, 20.55, 19.76)
# w5_02_ultra_short_baseline 与 v7_us_01_ifs_spatial_3x3_rolling，按提前量分别计分。
PERSISTENCE = (85.306, 82.059, 79.320, 76.425, 73.334, 70.486, 67.858, 65.417, 63.037, 60.675, 58.427, 56.367,
               54.386, 52.447, 50.582, 48.609, 46.810, 45.099, 43.423, 41.802, 40.259, 38.744, 37.335, 35.959)
ROLLING = (85.368, 82.330, 80.052, 78.098, 76.277, 75.030, 74.177, 73.391, 72.479, 71.786, 71.060, 70.494,
           69.845, 69.183, 68.530, 67.915, 67.408, 67.140, 66.573, 66.072, 65.637, 65.367, 64.986, 64.820)


def axes(w, h, bounds, grid="y"):
    fig, ax = plot_axes(w, h, bounds, grid)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, labelsize=12)
    return fig, ax


def interval_chart(w, h, labels, data, limits, ticks):
    fig, ax = axes(w, h, (.22, .20, .74, .78), "x")
    n = len(labels)
    ax.set(xlim=limits, ylim=(-.55, n - .35), yticks=range(n), yticklabels=labels[::-1], xticks=ticks)
    ax.axvline(0, color=MUTED, lw=1.1)
    for i, (value, lo, hi) in enumerate(reversed(data)):
        color = PURPLE if value > 0 else AXIS
        ax.plot([lo, hi], [i, i], color=color, lw=3.2, solid_capstyle="round")
        ax.scatter(value, i, s=105, color=color, edgecolors=WHITE, linewidths=1.4, zorder=3)
        ax.text(value, i + .14, f"{value:+.3f}".replace("-", "−"), ha="center", va="bottom",
                color=color, weight="bold", fontsize=15)
    ax.set_xlabel("日均准确率变化（百分点）", labelpad=8, fontsize=12)
    return fig


def chart_sample(w, h):
    fig, ax = axes(w, h, (.081, .17, .89, .78))
    hours = np.arange(24)
    ax.set(xlim=(-.2, 23.2), ylim=(-1, 25), yticks=range(0, 26, 5),
           xticks=range(0, 24, 3), xticklabels=[f"{hour:02d}:00" for hour in range(0, 24, 3)])
    ax.set_ylabel("十机功率（MW）", labelpad=9, fontsize=12)
    ax.axvspan(9.55, 11.45, color=PALE_AMBER, zorder=-1)
    ax.fill_between(hours, OBSERVED, FORECAST, color=PURPLE, alpha=.055)
    for values, label, color, ls in ((OBSERVED, "实测功率", TEAL, "-"), (FORECAST, "日前预测", PURPLE, "--")):
        ax.plot(hours, values, label=label, color=color, lw=2.6, ls=ls, marker="o", ms=3.5)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=12, handlelength=2.4)
    ax.text(10.5, 18.5, "10 时至 12 时，实测接近零", color=INK, ha="center", fontsize=13, weight="bold")
    return fig


def chart_horizon(w, h):
    fig, ax = axes(w, h, (.096, .19, .855, .77))
    minutes = np.arange(10, 241, 10)
    ax.set(xlim=(8, 248), ylim=(30, 91), yticks=range(30, 91, 15), xticks=[10, 60, 120, 180, 240])
    ax.set_xlabel("预测提前量（分钟）", labelpad=7, fontsize=12)
    ax.fill_between(minutes, PERSISTENCE, ROLLING, color=PURPLE, alpha=.065)
    for values, label, color, ls in ((ROLLING, "滚动模型 V7", PURPLE, "-"), (PERSISTENCE, "持续法", GRAY, "--")):
        ax.plot(minutes, values, label=label, color=color, lw=2.5, ls=ls)
        ax.scatter(minutes[[5, 11, 23]], np.array(values)[[5, 11, 23]], s=38, color=color, zorder=3)
        ax.annotate(f"{values[-1]:.2f}%", (240, values[-1]), xytext=(0, 17 if values is PERSISTENCE else 9), textcoords="offset points",
                    color=color, ha="right", fontsize=13, weight="bold")
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=12)
    return fig


# 研究台账 §13.3，逐步核对各版本 compare-exp 的十机求和行。
ROLLING_STAGES = (
    ("持续法", 61.564, "沿用最近一次\n实测功率"),
    ("V1", 68.280, "按提前量\n切换模型"),
    ("V2", 71.124, "滚动更新天气\n定期重训模型"),
    ("V3", 72.514, "十机联合训练\n按提前量加权"),
    ("V4", 73.830, "限制功率变化幅度\n引入机舱风速"),
    ("V6", 75.050, "加入欧洲\n集合预报"),
    ("V7", 75.219, "加入周边九个\n格点的风况"),
)


# 保留逐日验证表均值的精度，避免对已舍入的分数作差。
DAY_AHEAD_STAGES = (
    ("单时次融合", 54.866081, "树模型与序列模型\n只用 18Z 预报"),
    ("V1", 55.656098, "加入 12Z 预报\n比较两次预报变化"),
    ("V2", 55.984123, "加入美国预报的\n邻域风况"),
    ("V5", 58.980164, "加入欧洲集合预报\n估计风速分歧"),
    ("V6", 59.556751, "加入欧洲预报的\n邻域风况"),
)
DAY_FOUR_STAGES = (
    ("逐台树模型", 51.674835, "按提前日分别训练\nLightGBM"),
    ("V1", 53.041974, "融合两次预报和\n整日序列模型"),
    ("V2", 53.137447, "加入美国预报的\n邻域风况"),
    ("V5", 56.357831, "加入欧洲集合预报\n估计风速分歧"),
    ("V6 第一步", 56.505129, "加入欧洲预报的\n邻域风况"),
    ("V6 第二步", 56.835107, "再加入美国\n集合预报"),
)


def chart_progress(w, h, stages, limits, ticks, uncertain):
    fig, ax = axes(w, h, (.055, .12, .935, .86))
    ax.grid(False)
    versions, scores, actions = zip(*stages)
    positions = range(len(scores))
    ax.set(xlim=(-.57, len(scores)-.43), ylim=limits, yticks=ticks,
           xticks=list(positions), xticklabels=versions)
    ax.plot(positions, scores, color=PURPLE, lw=2.6, marker="o", ms=8, mec=WHITE, mew=1.3)
    for i, (score, action) in enumerate(zip(scores, actions)):
        side = 1 if i % 2 == 0 else -1
        color = GRAY if i == 0 or versions[i] in uncertain else TEAL
        ax.annotate(f"{score:.2f}%", (i, score), xytext=(0, -side*14),
                    textcoords="offset points", ha="center", va="center",
                    weight="bold", fontsize=12, color=PURPLE)
        ax.annotate(action, (i, score), xytext=(0, side*43), textcoords="offset points",
                    ha="center", va="center", fontsize=11.5, linespacing=1.25,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.25, shrinkB=5))
        if i:
            ax.annotate(f"+{score-scores[i-1]:.3f}", (i, score), xytext=(0, side*67),
                        textcoords="offset points", ha="center", va="center",
                        color=color, weight="bold", fontsize=13)
    return fig


def progress_panel(slide, key, task, stages, limits, ticks, uncertain):
    def draw(w, h):
        return chart_progress(w, h, stages, limits, ticks, uncertain)

    slide.card(LEFT, TOP, CONTENT, 4.94, f"{task}十机日均准确率（%）及相邻版本增幅（百分点）")
    description = "，".join(f"{v} {a.replace(chr(10), '')} {s:.3f}%" for v, s, a in stages)
    slide.plot(key, draw, LEFT+.13, TOP+.53, CONTENT-.26, 4.33, description)


def progress(slide):
    progress_panel(slide, "progress", "超短期", ROLLING_STAGES, (58.7, 83.6), range(60, 81, 5), {"V7"})
    caption(slide, "V5 沿用 V4，V8 沿用 V7。前五步增幅的 95% 置信区间均高于零，V7 的区间为 −0.239 至 +0.546 个百分点，增益仍不确定。")


def day_ahead_progress(slide):
    progress_panel(slide, "day-ahead", "日前", DAY_AHEAD_STAGES, (50.8, 63.8), range(52, 63, 2), {"V2", "V6"})
    caption(slide, "绿色增幅的 95% 置信区间高于零，灰色增幅的区间包含零。V3、V4 沿用 V2，V7、V8 沿用 V6。")


def day_four_progress(slide):
    progress_panel(slide, "day-four", "中期第 4 日", DAY_FOUR_STAGES, (48.7, 60.8), range(50, 61, 2),
                   {"V2", "V6 第一步"})
    caption(slide, "绿色增幅的 95% 置信区间高于零，灰色增幅的区间包含零。V6 分两步展示，V7、V8 沿用 V6 的最终方案。")


def chart_weather(w, h):
    # 台账 §10–11，最后一点为增加 GEFS 的候选，日前未采用。
    fig, ax = axes(w, h, (.08, .18, .86, .77))
    ax.set(xlim=(-.14, 3.16), ylim=(46, 94), yticks=range(50, 91, 10),
           xticks=range(4), xticklabels=["仅用 GFS", "加入 IFS 单点", "加入 IFS 邻域", "再加 GEFS"])
    for values, color, label, offset in (((68, 82, 85, 82), PURPLE, "日前 D+1", 9),
                                          ((54, 64, 67, 72), TEAL, "中期 D+4", -9)):
        ax.plot(range(4), values, label=label, lw=2.6, color=color, marker="o", ms=7, mec=WHITE)
        for x, y in enumerate(values):
            point_label(ax, x, y, str(y), color=color, offset=(0, offset), size=14, background=WHITE)
    ax.legend(loc="lower right", ncol=2, frameon=True, fontsize=11.5,
              facecolor=WHITE, edgecolor="none", framealpha=1, borderaxespad=.9)
    return fig


def chart_bias(w, h):
    # §13.3，各入选配置在自身全部有效点上的分段平均偏差。
    fig, ax = axes(w, h, (.165, .19, .81, .77), "x")
    ax.set(xlim=(-13, 5), xticks=[-12, -9, -6, -3, 0, 3], ylim=(-.6, 2.6),
           yticks=[2, 1, 0], yticklabels=TASKS)
    ax.axvline(0, color=GRAY, lw=1)
    for i, (mid, low) in enumerate(((-3.017, .986), (-8.683, 2.008), (-10.310, 2.100))):
        for v, color, side in ((mid, PURPLE, -1), (low, TEAL, 1)):
            ax.barh(2-i, v, height=.26, color=color)
            ax.text(v + .26 * side, 2-i, f"{v:+.2f}".replace("-", "−"), va="center", fontsize=13,
                    weight="bold", ha="left" if side > 0 else "right", color=color)
    ax.set_xlabel("平均偏差（MW）", fontsize=12, labelpad=8)
    return fig


FRAMES = {
    2: ("三类预测均有提升，超短期增幅最大",
        "与各自的初始模型相比，超短期多达标 73 天，日前多达标 26 天，中期第 4 日多达标 27 天。",
        "验证期为 2025 年 10 月 20 日至 2026 年 4 月 19 日，共 182 天。十机求和，采用广西原生 10 分钟研究代理评分。"),
    3: ("日前模型漏报了验证首日上午的功率骤降",
        "验证首日上午，十台风机合计实测功率一度接近零，日前模型仍预测约 13 MW。晚间两条曲线重新接近。",
        "2025 年 10 月 20 日，十机实测及 V6 日前预测共 144 对有效点。图中按小时取均值，评分仍用原生 10 分钟数据。"),
    4: ("预测同一时段，三类模型能用哪些信息？",
        "以 10 月 20 日 10 时至 12 时为例。起报越早，能用的现场观测离目标越远，模型越依赖天气预报。",
        "示例时刻均为北京时间。气象输入按可用时刻筛选，集合预报按起报后 9 小时可用的研究假设回测。"),
    5: ("提前 4 小时，滚动模型比持续法高 28.86 个百分点",
        "持续法沿用最近实测功率。十机联合网络预测功率变化，提前 10 分钟只采用预测变化的 3.5%，到 4 小时则全部采用。",
        "左图按提前量分别评分，10–150 分钟有 162 个共同完整日，160–240 分钟有 161 个。右侧按 24 次预测均值评分，共 161 天。"),
    6: ("哪些优化真正有效？超短期准确率从 61.56% 升至 75.22%",
        "提升最大的一步是按提前量选择模型。前 30 分钟沿用实测功率，之后融合树模型和神经网络，日均准确率提高 6.72 个百分点。",
        "验证集 161 个共同完整日，十机求和。每个目标时刻先平均 24 次预测，再按广西原生 10 分钟研究代理口径评分。"),
    7: ("日前和中期如何从风况预测全天功率？",
        "两种模型各自预测十台风机的功率，再按提前日加权。日前和中期第 4 日都更依赖整日序列模型。",
        "权重来自训练期的时间分折，验证时固定。双时次对照采用 162 个共同完整日，按十机求和的 10 分钟研究代理评分。"),
    8: ("日前准确率从 54.87% 升至 59.56%，哪一步提升最大？",
        "加入欧洲集合预报后，日均准确率提高 2.996 个百分点，达标日从 68 天增至 82 天。再加入周边九个格点的风况，多达标 3 天。",
        "验证集 162 个共同完整日，十机求和，广西 10 分钟研究代理评分。起点为单时次融合模型，W49 基线仅覆盖 144 天，见第 2 页。"),
    9: ("中期第 4 日准确率从 51.67% 升至 56.84%",
        "欧洲集合预报带来最大增幅，日均准确率提高 3.220 个百分点。加入邻域风况后，再引入美国集合预报又多达标 5 天。",
        "验证集 162 个共同完整日，十机求和，广西 10 分钟研究代理评分。只比较第 4 日，增幅按舍入前的准确率计算。"),
    10: ("引入欧洲集合预报后，日前和中期达标日增幅最大",
        "欧洲集合预报（IFS ENS）用 51 组模拟给出平均风况和风速分歧。加入这些信息后，日前多达标 14 天，第 4 日多达标 10 天。",
        "各步均在相同的 162 个完整日上比较，达标线为 60%。最后一步展示两项候选结果，日前保留前一步的配置。"),
    11: ("V8 增加气象特征后，超短期和日前达标天数下降",
        "超短期增加 GFS 邻域风场，日前增加风切变和阵风。两项试验都沿用原有训练参数和融合权重。",
        "超短期在 161 个共同完整日上比较，达标线为 65%。日前在 162 个共同完整日上比较，达标线为 60%。"),
    12: ("中等出力时，日前低估 8.68 MW，中期低估 10.31 MW",
        "按实测功率分组后，三类模型都在低出力时高估，在中等出力时低估。两种误差在总体平均值中部分抵消。",
        "出力按实测功率占训练期容量代理的比例分组。超短期有 25,212 个有效点，日前和中期各有 25,754 个。"),
    13: ("下一步先查清中等出力时为什么低估",
        "固定当前入选模型，先区分风速预报偏差和风速到功率的转换误差，再决定是否修正模型。",
        "下一轮仍在验证集上选型。正式考核还需原生 15 分钟并网点实测、核定容量和对应报送版本。"),
}


def cover(slide):
    slide.replace(4, "项目阶段汇报   ·   2026 W50", 12, WHITE, True, "ctr")
    title = slide.replace(5, f"广西十机风电功率预测\n{REPORT_TITLE}", 35, WHITE, True)
    set_position(title.find("p:spPr/a:xfrm", NS), .82, 1.89, 7.05, 1.42)
    subtitle = slide.replace(6, "超短期 10–240 分钟  ·  日前 D+1  ·  中期 D+1～D+7", 17, "#F4ECF7")
    set_position(subtitle.find("p:spPr/a:xfrm", NS), .86, 3.35, 7.05, .40)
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
    slide.box(LEFT, 1.29, CONTENT, .24, subtitle, size=14, color=AXIS)
    slide.box(LEFT, 7.08, 11.50, .21, source, size=9.5, color=MUTED)
    slide.box(RIGHT - .55, 7.08, .55, .21, f"{page:02d}", size=10, color=MUTED, align="r")


def caption(slide, value, *, y=6.71, x=LEFT, w=CONTENT, size=11):
    slide.box(x, y, w, .25, value, size=size, color=AXIS)


def overview(slide):
    slide.card(LEFT, TOP, 7.92, 4.94, "相对初始基线的提升")
    slide.plot("gains", lambda w, h: interval_chart(w, h, TASKS, GAINS, (0, 17), range(0, 17, 4)),
               .82, 2.25, 7.48, 3.60, "共同完整日上的日均准确率增量和 95% 置信区间")
    caption(slide, "圆点为同日配对增量，横线为 95% 置信区间。", x=.91, y=6.04, w=7.3, size=12)
    for i, (task, value, days) in enumerate(zip(TASKS, ("75.22%", "59.56%", "56.84%"),
                                                ("139 / 161", "85 / 162", "72 / 162"), strict=True)):
        x, y = 8.78, TOP + i * 1.72
        slide.card(x, y, RIGHT - x, 1.50)
        slide.box(x+.23, y+.17, 3.44, .29, task, size=15, bold=True)
        slide.box(x+.22, y+.56, 1.98, .59, value, size=30, color=PURPLE, bold=True)
        slide.box(x+2.22, y+.57, 1.45, .27, days, size=14, bold=True, align="r")
        slide.box(x+2.12, y+.92, 1.55, .25, "达标日 / 完整日", size=11, color=AXIS, align="r")
    caption(slide, "左图的共同完整日依次为 161、144 和 162 天。右侧按各模型全部完整日计分，超短期达标线为 65%，日前和中期为 60%。")


def sample(slide):
    slide.card(LEFT, TOP, CONTENT, 4.94, "验证首日的十机功率曲线")
    slide.box(8.3, 1.84, 4.1, .30, "2025 年 10 月 20 日（北京时间）", size=12.5, color=AXIS, align="r")
    slide.plot("sample", chart_sample, .85, 2.29, 11.58, 4.02, "验证首日逐小时平均实测功率和日前预测功率")
    caption(slide, "仅凭功率曲线，无法判断这次骤降源于风况变化、限电还是机组停运。", size=12)


def inputs(slide):
    slide.card(LEFT, TOP, CONTENT, 4.94, "三类模型都使用十台机组的实测记录和天气预报")
    columns = ((.93, 1.78), (2.84, 2.42), (5.41, 3.53), (9.07, 3.36))
    rows = (
        ("任务", "起报或截止时刻", "可用的历史功率与模型", "预测范围"),
        ("超短期", "10 月 20 日 09:50", "实测截至当天 09:40\n持续法与残差网络融合", "10:00 至 13:50\n每 10 分钟滚动起报"),
        ("日前 D+1", "10 月 19 日 08:45", "取目标前 48 小时的功率\n树模型与整日序列模型融合", "10 月 20 日全天\n共 144 个时点"),
        ("中期 D+4", "10 月 16 日 08:45", "取目标前 120 小时的功率\n按提前日分别拟合", "连续预测 7 天\n第 4 天为 10 月 20 日"),
    )
    for j, (x, width) in enumerate(columns):
        slide.box(x, 2.45, width, .31, rows[0][j], size=13, color=GRAY, bold=True)
    for i, row in enumerate(rows[1:]):
        y = 2.94 + i * 1.14
        slide.box(.92, y, 11.46, .012, fill=GRID)
        for j, (x, width) in enumerate(columns):
            slide.box(x, y+.11, width, .87, row[j], color=PURPLE if j == 0 else INK,
                      size=15.2 if j < 2 else 14, bold=j == 0)
    caption(slide, "目标时刻的实测功率只用于事后评分。预测时只能使用当时已经取得的观测与已发布的预报。", size=12)


def main_plot(slide, title, key, draw, description, facts):
    slide.card(LEFT, TOP, 8.22, 4.94, title)
    slide.plot(key, draw, .84, 2.38, 7.80, 3.99, description)
    slide.card(9.08, TOP, 3.61, 4.94)
    for i, (label, value, detail) in enumerate(facts):
        y = TOP + .42 + 2.18 * i
        slide.box(9.36, y, 3.10, .33, label, size=14.5, color=AXIS, bold=True)
        slide.box(9.34, y+.40, 3.13, .58, value, size=25, bold=True,
                  color=TEAL if key == "bias" and i == 1 else PURPLE)
        slide.box(9.36, y+1.13, 3.12, .63, detail, size=13, color=AXIS)
    slide.box(9.35, 4.12, 3.04, .012, fill=GRID)


def horizon(slide):
    main_plot(slide, "各提前量的十机日均准确率（%）", "horizon", chart_horizon,
              "超短期 V7 与持续法在 24 个提前量上的日均准确率",
              (("限制功率变化并引入机舱风速", "+0.754 个百分点", "网络根据实测风速与预报的差异\n调整预测，达标日从 126 增至 132。"),
               ("再加入欧洲集合预报", "+1.220 个百分点", "网络结构和融合权重保持不变，\n达标日从 132 增至 138。")))
    caption(slide, "右侧两步分别比较 V4 的 05a 与 05c、V4 的 05c 与 V6。左图的 28.86 个百分点来自 V7 与持续法的整体对比。")


def daily_models(slide):
    for x, title, detail, weights in (
        (LEFT, "LightGBM 逐台预测每个时点",
         "每台风机单独训练一组决策树，根据历史功率、\n预报风速和风向，估计该机组在目标时刻的出力。",
         "日前权重 31%     第 4 日权重 11%"),
        (SECOND, "Transformer 联合预测全天曲线",
         "模型结合前后时段的逐小时风况和历史功率，\n为每台机组预测全天 144 个时点的出力。",
         "日前权重 69%     第 4 日权重 89%"),
    ):
        slide.card(x, TOP, HALF, 2.50, title)
        slide.box(x+.26, TOP+.66, HALF-.50, .89, detail, size=14, color=AXIS)
        slide.box(x+.26, TOP+1.67, HALF-.50, .51, weights, size=18, bold=True, color=PURPLE)
    slide.card(LEFT, 4.44, CONTENT, 2.16, "同时使用两次天气预报，日前预测改善更明显")
    slide.box(.91, 5.07, 11.48, .40,
              "在美国全球预报系统（GFS）18Z 预报的基础上，加入早 6 小时起报的 12Z 预报，让模型看到风况预报的修订。",
              size=14, color=AXIS)
    for x, label, result, color in (
        (LEFT, "日前", "+0.790 个百分点，达标日从 63 增至 68", TEAL),
        (SECOND, "第 4 日", "+0.062 个百分点，达标日从 49 增至 52", INK),
    ):
        slide.box(x+.26, 5.67, HALF-.45, .60, f"{label}  {result}", size=15, bold=True, color=color)
    caption(slide, "7 天块重采样的 95% 置信区间为日前 +0.322 至 +1.272 个百分点，第 4 日 −0.465 至 +0.570 个百分点。第 4 日的增益仍不确定。")


def weather(slide):
    main_plot(slide, "逐步加入天气信息后的达标天数（天）", "weather", chart_weather,
              "日前和中期从美国全球预报系统 GFS 起步，依次加入欧洲集合单点、邻域和美国集合预报",
              (("日前加入欧洲集合预报", "+2.996 个百分点", "再加邻域风况后有 85 天达标，\n继续加入美国集合预报则少 3 天。"),
               ("第 4 日加入欧洲集合预报", "+3.220 个百分点", "再加邻域风况后有 67 天达标，\n美国集合预报又增加 5 天。")))
    caption(slide, "GFS 为美国全球预报系统，GEFS 为其集合预报。IFS 邻域使用场站周边 3×3 个格点的风况。")


def candidates(slide):
    def accuracy(w, h):
        return interval_chart(w, h, ("超短期", "日前 D+1"),
                              ((-.112, -.354, .127), (-.277, -.692, .092)), (-.8, .25), [-.8, -.6, -.4, -.2, 0, .2])
    def days(w, h):
        fig, ax = axes(w, h, (.22, .20, .74, .78), "x")
        ax.set(xlim=(-7.7, 3.8), ylim=(-.55, 1.65), yticks=[1, 0], yticklabels=TASKS[:2], xticks=[-6, -4, -2, 0, 2])
        ax.axvline(0, color=MUTED, lw=1.1)
        for y, lost, gained in ((1, -3, 1), (0, -6, 2)):
            for v, color in ((lost, RED), (gained, TEAL)):
                ax.barh(y, v, height=.22, color=color, alpha=.86)
                ax.text(v + .25 * np.sign(v), y, f"{v:+d}".replace("-", "−"), color=color, fontsize=14,
                        ha="right" if v < 0 else "left", va="center", weight="bold")
        ax.set_xlabel("达标状态发生变化的天数（天）", labelpad=8, fontsize=12)
        return fig

    for x, title, key, draw, detail in (
        (LEFT, "新特征对日均准确率的影响", "v8", accuracy, "两组增量的 95% 置信区间均包含零。"),
        (SECOND, "失去的达标日多于新增达标日", "days", days, "超短期净少 2 天，日前净少 4 天。"),
    ):
        slide.card(x, TOP, HALF, 4.94, title)
        slide.plot(key, draw, x+.16, 2.36, HALF-.36, 3.47, title)
        caption(slide, detail, x=x+.25, y=6.00, w=HALF-.5, size=12)
    caption(slide, "红色表示从达标变为未达标，绿色表示新增达标。两项试验均未达到替换条件，超短期保留 V7，日前保留 V6。")


def bias(slide):
    main_plot(slide, "十机平均偏差（预测功率减实测功率）", "bias", chart_bias,
              "低出力时三类模型均高估，中出力时均低估，中期低估幅度最大",
              (("中等出力", "20% 至不足 80%", "紫色条向左，表示低估。\n中期低估幅度最大。"),
               ("低出力", "低于 20%", "绿色条向右，表示高估。\n统一上调会加重这类偏差。")))
    caption(slide, "实测出力达到 80% 及以上的样本每组仅有 2 个点，暂不判断高出力时的预测表现。")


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


def closure(slide):
    conclusion_cards(slide, (
        ("超短期保留 V7", ("短时依靠最近的实测功率", "长时增加天气信息的权重")),
        ("日前保留 V6", ("采用欧洲集合预报", "重点核对低估的时段")),
        ("中期第 4 日保留 V6", ("同时采用欧美集合预报", "其余提前日需分别验证")),
    ), TOP, 1.86)
    slide.card(LEFT, 3.76, CONTENT, 2.84, "下一轮验证计划")
    roadmap(slide, ("比较新旧天气预报", "核对机组状态", "检验修正方案"),
            ("按风向比较各气象源的风速误差", "核对限电指令、停机记录和功率曲线", "同日比较准确率、达标天数和分段误差"), 4.53)
    caption(slide, "只有准确率提高，且达标天数和分段误差不恶化，才考虑替换当前模型。", size=12)


PAGES = (overview, sample, inputs, horizon, progress, daily_models, day_ahead_progress,
         day_four_progress, weather, candidates, bias, closure)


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


# 每页先讲现象，再说明统计边界，最后引出下一页。
NOTES = (
    (
        "今天汇报广西十台风机的功率预测。我们希望回答一个实际问题，如果现在就要报出未来的发电功率，提前十分钟、一天和四天，分别有哪些信息值得依靠？\n"
        "先说结果。在这半年的验证窗口里，超短期日均准确率约为 75%，日前约为 60%，中期第 4 日约为 57%。超短期最大的优势出现在提前几个小时的时候。日前和中期最明显的一次改善，来自引入欧洲集合天气预报。\n"
        "看后面的三条曲线时，请留意每个点用的对照。我们把前后两个版本放在相同的完整日上比较。一个版本有时同时改了训练方法和输入，只有单独替换其中一项，才能判断这项改动贡献了多少。\n"
        "接下来我会用验证首日的一次功率骤降说明预测难在哪里，再回到半年数据，看看哪些改善能够重复出现。最后聚焦一个仍未解决的问题，风机处于中等出力时，我们经常把功率报低。",
        (("这次的结果代表整个风电场吗？", "我们先把十台机组的功率相加，再按原生十分钟数据评分。并网点还会受场内损耗等因素影响，正式考核需要另行核对并网点数据和核定容量。"),
         ("V8 是三类任务共同上线的版本吗？", "V8 是本次实验阶段。三条线各自选型，超短期采用 V7，日前和中期采用 V6。这里汇报的是离线验证结果。")),
    ),
    (
        "先看右边。每一天要有完整的 144 个十分钟点，才进入日均准确率和达标日统计。超短期用 65% 作为每日达标线，日前和中期用 60%。因此日前平均值接近 60%，只说明整体水平，实际有 85 天达到要求。\n"
        "具体算分时，每个十分钟先把十台预测相加，与同一时刻的十机实测总和比较。每天得到一个分数，再对完整日取平均。达标天数则逐日数过线的次数，所以均分提高时，达标天数可能不变。\n"
        "左边把入选模型和最初的方案放回同一批日期。超短期与持续法比较，达标日由 66 天增至 139 天。日前与单点天气输入的树模型比较，由 52 天增至 78 天。中期第 4 日与按提前日训练的树模型比较，由 45 天增至 72 天。\n"
        "日前尤其要分清两个数字。基线只有 144 天完整，在这些天里准确率由 53.975% 提高到 60.316%。新模型还覆盖了另外 18 天，其中 7 天达标。把这些天也算进去，得到右边的 59.56%。",
        (("为什么横线有长有短？", "相邻天气过程常常持续数日，因此我们按七天为一块做 2,000 次重采样。横线表示增益的 95% 置信区间。三组区间下限都大于零，但只能说明这个验证窗口中的配对结果。"),
         ("超短期 75.22% 是怎么计算的？", "对同一目标时刻，先对 24 个提前量的功率预测求均值，再按天评分。单次起报、固定提前量的表现要分开看。")),
    ),
    (
        "这里选的是验证期第一天，10 月 20 日。绿色实线是十台机组监控与数据采集系统记录的有功功率之和，紫色虚线是前一天早上就要给出的预测。为了看清全天走势，图中每个点是从整点开始六次观测的平均值。\n"
        "沿绿色实线看，上午九点这一小时还有约 15 兆瓦，接下来两个小时降到了零附近。模型给出的两个小时均值分别是 12.85 和 12.65 兆瓦。到了晚上七点，实测和预测都在 22 兆瓦左右。一天内两条曲线有时贴得很近，有时会明显分开。\n"
        "如果要判断模型把起风时间报错了，还是把风速报高了，就要回到十分钟记录。先看各台机组是否同时下降，再对齐机舱风速和当时可用的预报。图上的小时平均会掩盖一小时内先降后升的变化。\n"
        "这张图给出了需要排查的时刻。风速骤变、调度限制和设备状态变化都可能造成类似形状。下一页先把时钟拨回起报时刻，看看模型当时能知道什么。",
        (("为什么选这一天？", "按时间顺序取验证期第一天，十台风机的实测和日前预测在 144 个时点都完整。单日用于解释误差形态，半年结果仍以全部完整日为准。"),
         ("上午高估和后面讨论的中出力低估矛盾吗？", "分组依据是实际出力。上午实际功率接近零，属于低出力。中出力低估描述的是另一组时点在整个验证窗口的平均现象。")),
    ),
    (
        "假设目标是预测 10 月 20 日上午十点的功率。超短期可以在九点五十分起报，机组记录留出一个十分钟间隔，最新能看到九点四十分。一次起报给出未来 24 个点，十分钟以后再更新一轮。\n"
        "日前的截止时间是 10 月 19 日早上八点四十五分。当天上午后续的变化还看不到，所以对十点这个目标，历史功率特征取的是 10 月 18 日十点。中期第 4 日则在 10 月 16 日就要作出预测，对应的历史功率取自 10 月 15 日十点。\n"
        "例如九点五十分起报时，即使某批天气预报的起报标签早于九点五十，只要当时还没有发布，就要沿用上一批可用预报。回测时每次起报都要重新做这一步，不能在事后用更新的预报补回去。\n"
        "天气资料也有时间限制。起报时间和真正能下载的时间有间隔，回测要按后者判断。这一点决定了我们能否在实际业务中复现当前成绩。",
        (("训练数据和验证数据怎样分开？", "训练资料覆盖 2023 年 12 月 11 日至 2025 年 10 月 18 日。10 月 19 日留作间隔，只在满足截止条件时作为可见历史。10 月 20 日开始验证，更新模型时只能使用当时已知的数据。"),
         ("集合预报的发布时间能逐批确认吗？", "美国全球预报系统按归档公开时标筛选。欧洲和美国集合预报目前统一预留九小时发布延迟，实际逐批可用时刻还需核实。")),
    ),
    (
        "横轴从提前十分钟一直到四小时，纵轴是每个提前量单独计算的日均准确率。灰色虚线是持续法，把起报前最近一次看到的功率原样报到未来。紫线是联合使用十台机组历史功率、机舱风速和气象预报的滚动模型。\n"
        "左端两条线几乎重合，提前十分钟时，持续法已有 85.31%，滚动模型是 85.37%。两小时后，两条线分开到 56.37% 和 70.49%。四小时后，持续法只有 35.96%，滚动模型仍有 64.82%。这说明改进主要体现在减缓长提前量的精度下降。\n"
        "举个例子，如果机组当前出力占容量的七成，向上最多还能增加三成，向下最多能减少七成。网络给出向上调整一半时，模型只加剩余三成的一半，预测出力就是容量的八成半。\n"
        "模型对每个提前量分别确定融合权重。短时间内更多保留最近功率，时间越长，越依靠网络根据观测和预报估计接下来的变化。右侧单独比较两次改动。第一步把每台机组的上调幅度限制在剩余容量内，下调幅度限制在当前出力内，同时让网络看到机舱风速和预报的差异。两项合计提高 0.754 个百分点，其中在已有幅度限制时加入风速信息提高 0.461 个百分点。第二步只追加欧洲集合预报，提高 1.220 个百分点。两步的 95% 置信区间分别为 0.409 至 1.104 和 0.733 至 1.669 个百分点。",
        (("为什么提前四小时的 64.82% 低于 65%？", "65% 是每日的达标线，64.82% 是固定四小时提前量的跨日平均分。判断哪几天达标，需要逐日评分，不能用平均分代替。"),
         ("不同提前量的权重是怎样得到的？", "在训练期内部按时间划分的样本上估计，验证时固定。网络权重在十分钟时约为 3.5%，两小时时约为 97.1%，从 190 分钟起为 100%。")),
    ),
    (
        "持续法把最近一次实测功率沿用到未来四小时。对同一个目标时刻，我们平均不同起报时刻给出的 24 个预测，再按天评分。以下各版都比较同样的 161 个完整日，起点为 61.564%，66 天达标。\n"
        "V1 先按提前量分工。前 30 分钟沿用实测，40 到 240 分钟把逐台树模型和神经网络的预测按约 86.5% 和 13.5% 加权。这样既保留近端的惯性，又允许远端随历史走势变化。准确率提高 6.716 个百分点，102 天达标。\n"
        "V2 分三步。先在训练期内用较早的数据训练、较晚的数据检验，重新估计远端权重，结果全部给了神经网络，得分升至 69.843%。再按每次起报时已发布的最新 GFS 预报更新百米风，升至 70.925%。最后每 30 天把新增历史并入训练集重训，升至 71.124%。三步共提高 2.844 个百分点，115 天达标。\n"
        "V3 让一个网络同时预测十台机组，把十机总功率的绝对误差也计入训练损失。每个提前量单独确定网络和持续法的权重，逐渐从沿用实测过渡到依靠网络。提高 1.390 个百分点，125 天达标。\n"
        "V4 让网络预测可调幅度的比例。上调时乘剩余容量，下调时乘当前功率。同时输入起报前 10、20、30、60 分钟的机舱风速，以及最近风速与 GFS 的差值。训练时按余弦曲线降低学习率，总功率绝对误差权重从 1 调至 1.5。整版提高 1.316 个百分点，132 天达标。\n"
        "V5 尝试让网络同时预测机舱风速，又试过用风速查功率曲线、乘机组可用比例来估算出力。两种做法都少了达标日，所以 V6 从 V4 继续。每次起报把可用的欧洲集合预报按目标时刻对齐，输入平均风速、风向和风速标准差，再算它与 GFS 的风速差，以及相对起报时的风速变化。提高 1.220 个百分点，138 天达标。\n"
        "V7 再看欧洲预报的九宫格。按中心风向找出上风侧，提取最大风速、东西和南北风矢量差以及九点风速标准差。提高 0.169 个百分点至 75.219%，139 天达标。这一步增幅的置信区间跨零。",
        (("为什么这里 V4 提高 1.316 个百分点，上一页只有 0.754？", "这里从 V3 换到完整的 V4，还调整了学习率和总功率损失权重。上一页固定这两项，只比较 V4 内的两项改动。各点标的是整版差异。"),
         ("最后一步是否有效？", "按 7 天块重采样，V7 相对 V6 的准确率增幅区间跨零。验证集上平均绝对误差从 2885.91 降至 2830.69 千瓦，达标日从 138 增至 139，准确率增益仍需复核。")),
    ),
    (
        "以明天上午十点为例。LightGBM 为每台风机单独建模，学习这台机组在相似风速、风向和历史出力下通常能发多少电。Transformer 还会看九点到十一点风况如何变化，把十点放进全天曲线里预测。两路结果按固定比例合成，再把十台机组相加。\n"
        "权重在训练期内确定。先用较早时段训练两路模型，让它们预测后面的时段，再用这些预测和实测确定比例。以日前为例，同一台机组十点的树模型预测乘约 31%，序列预测乘约 69%，两项相加。第 4 日单独估计权重，序列模型占约 89%。\n"
        "我们还比较了只看一版预报和同时看两版预报。比如同一场大风，后一次预报可能把起风时间推迟。保留前一次预报，模型就能看到这次修订。日前准确率从 54.866% 提高到 55.656%，第 4 日从 52.980% 变为 53.042%。第 4 日的差异还不足以确认有稳定收益。下一页看另一种信息，同一次起报中不同模拟对风况的判断有多大差异。",
        (("权重更大是否说明单用 Transformer 更好？", "权重反映两路预测在训练期的互补关系。双时次日前融合比单用 Transformer 高 0.038 个百分点，95% 区间为负 0.497 至正 0.609 个百分点，无法确认融合本身有稳定优势。"),
         ("双时次对照和上面的权重来自同一轮吗？", "上方是入选 V6 的固定权重，取整展示。下方是早期融合模型的配对实验，日前比较 W4 的 05 和 07，中期比较 W5 的 18Z 和双时次方案，均以 60% 为达标线。")),
    ),
    (
        "起点只用 GFS 的 18Z 预报。逐台树模型和整日序列模型分别报出功率，再逐机、逐时点加权。下面固定同一批 162 个完整日，起点是 54.866%，63 天达标。\n"
        "V1 看预报改了多少。12Z 和 18Z 指世界时的起报时间，相隔六小时。先把两版预报对准明天同一小时，再保留旧值，并用新值减旧值。比如两版都预报明天十点，后一版把百米风速调低，模型就能看到调低的幅度。提高 0.790 个百分点，68 天达标。\n"
        "V2 看大风区是否在场站附近。以离场站最近的 GFS 格点为中心，取三行三列。东列减西列、北行减南行，分别求风矢量差的平均值。再按中心风向筛选上风格点，取最大风速，并计算九点风速标准差。提高 0.328 个百分点，仍是 68 天达标。\n"
        "V5 看同一次起报的不同模拟有多大分歧。把欧洲 51 个成员的东西、南北风分量分别求均值，另算风速均值、标准差及第 10 和第 90 百分位数。即使平均风速相同，模型也能区分成员集中和分散的情况。沿用原融合权重，准确率提高 2.996 个百分点，82 天达标。\n"
        "V6 给欧洲预报也加上九宫格。对每个预报时刻重复计算方向差异、上风侧最大风速和空间离散程度，与原有的成员统计量一起输入。准确率提高 0.577 个百分点至 59.557%，85 天达标。两次邻域试验的增幅区间都跨零，证据最清楚的是加入欧洲集合预报。",
        (("为什么这里的起点与总览不同？", "W49 只有 144 个共同完整日。总览比较这 144 天，准确率从 53.975% 升至 60.316%。本页从覆盖 162 天的单时次融合模型开始，所有点都使用相同日期。"),
         ("哪两步的增幅更有把握？", "7 天块重采样下，双时次预报的 95% 区间为 0.322 至 1.272 个百分点，欧洲集合预报为 1.875 至 4.189 个百分点。两次邻域试验的区间都包含零。")),
    ),
    (
        "起点是按提前日分别训练的 LightGBM。这里单看第 4 日，即第 73 至 96 小时。用对应时段的天气预报和起报前已知的历史功率，逐台预测全天 144 个点。起点为 51.675%，45 天达标。\n"
        "V1 同时改了模型和天气输入。先把整天的风况序列送入 Transformer，让相邻时段的信息参与每个时点的预测，再将树模型和序列模型按约 11% 和 89% 融合。只用 18Z 时得分为 52.980%。再把 12Z 对齐到相同目标时刻，加入旧预报和两版差值，升至 53.042%。两步共提高 1.367 个百分点，52 天达标，其中双时次只贡献了约 0.062 个百分点。\n"
        "V2 把第 4 日每个预报时刻的 GFS 单点扩展到九点。用东西、南北两侧的风矢量差描述风场变化，用上风侧最大风速和九点标准差描述附近强风。提高 0.095 个百分点，54 天达标，增幅仍有不确定性。\n"
        "V5 对欧洲 51 个成员逐时汇总。分别平均东西和南北风分量，再取风速均值、标准差及第 10 和第 90 百分位数。把这些统计量与 GFS 一起输入，保留第 4 日的融合权重。提高 3.220 个百分点，64 天达标，是曲线上最大的一步。\n"
        "V6 第一步在欧洲风场上计算同样的九点空间特征。成员之间的分歧反映同一位置有多少种预报结果，格点之间的差异反映强风分布在哪里。增加空间信息后提高 0.147 个百分点，67 天达标。\n"
        "V6 第二步保留以上输入，把美国 GEFS 的 31 个成员单独汇总成风分量均值和风速分布特征，按同一目标时刻追加给模型。再提高 0.330 个百分点至 56.835%，72 天达标。这个结论只适用于第 4 日。",
        (("欧洲集合预报的增幅有多大把握？", "增幅按逐日准确率的未舍入均值计算，再保留三位小数。欧洲集合预报提高 3.220 个百分点，7 天块重采样的 95% 区间为 2.405 至 4.090 个百分点。"),
         ("美国集合预报的收益能推广到整周吗？", "这里只验证第 4 日。相对已有欧洲邻域信息的方案，增幅为 0.330 个百分点，95% 区间为 0.029 至 0.661 个百分点。其余提前日需要单独比较。")),
    ),
    (
        "左端两条线都使用美国全球预报系统提供的气象信息。加入欧洲的 51 成员集合预报后，模型既能看到多种可能风况的平均水平，也能看到各成员的分歧。日前达标日由 68 天增加到 82 天，中期由 54 天增至 64 天。对应的准确率分别提高 2.996 和 3.220 个百分点。\n"
        "这里有两种不同的分歧。固定一个格点，比较同一批模拟成员，能看出预报有多一致。固定同一个预报时刻，比较相邻格点，能看出场站是不是靠近强弱风区的交界。后一个问题就是下一步加九个格点要检验的。\n"
        "再加入场站周围九个格点的风场，两项任务各多达标三天。最右边是另一个值得保留的结果。加入美国的 31 成员集合预报后，日前少了三天，中期却多了五天。因此日前停在第三个点，中期选择第四个点。\n"
        "这说明新增气象信息要按提前量分别评估。未来引入更细的天气预报，也要同时检查预报风速是否更准，以及功率预测是否真正受益。",
        (("中期多五个达标日，准确率提高了多少？", "相对已经加入欧洲邻域信息的模型，第 4 日提高 0.330 个百分点，七天块重采样区间为 0.029 至 0.661 个百分点。其他提前日还需分别验证。"),
         ("为什么日前加一套天气源反而少了三天？", "平均准确率只变化了负 0.003 个百分点，但临界日期会跨过达标线。现有试验还无法区分是信息重复、噪声，还是模型没有有效利用新增信息。")),
    ),
    (
        "上一页看到集合预报有明显收益，接着我们尝试补充更细的气象信息。超短期增加了美国全球预报系统周边九个格点的风场变化，日前增加不同高度的风速变化和阵风信息。两项试验都沿用各自原模型的训练设置。\n"
        "超短期沿用 V7 的欧洲邻域特征，再给滚动 GFS 计算东西和南北风矢量差、上风侧最大风速和九点风速标准差。日前则比较 80 米与 100 米的风速和风向，用两层风向夹角的余弦描述转向，再用地面阵风减百米风速，表示阵风比背景风强多少。\n"
        "图上零线代表两种方案相同。超短期下降 0.112 个百分点，日前下降 0.277 个百分点。两个圆点都在左边，但横线都经过零，所以没有足够证据说明这些输入能稳定改善准确率。再看实际达标天数，超短期由 139 天降到 137 天，日前由 85 天降到 81 天。\n"
        "超短期还出现了一个值得注意的现象。虽然逐点的均方根误差稍有下降，按天达标的结果却更差。因此我们保留原配置，转而检查误差集中在哪些出力范围。",
        (("会不会只是个别误差特别大？", "超短期整体均方根误差下降 2.20 千瓦，日前增加 97.63 千瓦。日前的中出力误差也增加了约 0.15 兆瓦，不能仅用单一平均指标解释全部变化。"),
         ("这是否意味着高分辨率天气预报不值得尝试？", "本轮只验证了现有气象源的两组派生信息。新预报系统可能提供不同的信息，需要确认历史可用性后再做同样本比较。")),
    ),
    (
        "我们把预测值减去实测值作为偏差。右边是报高，左边是报低。分组使用实际出力相对于训练期容量代理的比例，绿色对应低于两成的时刻，紫色对应两成至不足八成的时刻。\n"
        "以日前为例，全部有效点总体平均低估 2.66 兆瓦。分开看，低出力时反而高估约 2.01 兆瓦，中等出力时低估约 8.68 兆瓦。中期的差异更大，中等出力下低估约 10.31 兆瓦。如果给所有预测统一加上几兆瓦，低出力的误差还会变大。\n"
        "例如模型和实测相差同样的功率，报高和报低在平均偏差里会互相抵消。复核时还要看绝对误差和均方根误差，前者反映通常差多少，后者对少数大误差更敏感。\n"
        "这个结果告诉我们去哪里查问题，尚不能直接变成修正公式。特别是这里按未来实测分组，起报时还不知道将来属于哪一组。下一步必须找到预测时就能获得的信号。",
        (("按实际出力分组，会不会自然出现两头向中间收缩？", "会。按实测分组可能放大这种现象。还需要按预报风速和预测功率重新分组，检查偏差是否仍有规律，再判断是否具备可修正性。"),
         ("高出力时表现怎样？", "三组各自达到八成及以上的有效点只有两个。暂时不能据此声称高出力预测有改善或退化。")),
    ),
    (
        "目前建议保留三条已经验证过的配置，下一轮优先做日前。先按风向和提前量核对预报风速与机舱观测的差异。机舱测风还受叶轮和设备工况影响，要结合运行状态解释。\n"
        "第一轮先固定日前模型和日期，逐时列出预报风速减机舱风速、预测功率减实测功率两列差值。在相似风向下，检查两列是否经常同时为负，再回看偏差最大的连续时段。这样可以选出优先核查的天气过程。\n"
        "随后把功率突然下降和连续低估的时段，与可取得的限电、检修和停机记录逐段对齐。若风速本身已经报低，优先评估新增气象源。若风速接近而功率仍偏低，再检查风速到功率的映射和可用机组数量。\n"
        "新天气源首先要能取得历史预报版本并核实发布时间。满足条件后，在同一批日期上只改变一项输入。最终要看到预测更准、达标天数不减少，而且低出力和中等出力的误差都没有恶化，才值得替换当前配置。",
        (("新天气源覆盖期更短，怎么保证公平？", "先在它与现有资料共有的日期上重算两套方案，再单列覆盖率和缺报回退表现。如果重合期太短，就先作为可行性试验。"),
         ("什么时候能给出正式场站考核成绩？", "需要取得原生十五分钟并网点实测、核定容量及当时实际报送的预测版本，逐时对齐并复核正式规则。当前十分钟结果用于研究选型。")),
    ),
)


def speaker_notes(template, script, questions, font):
    notes = deepcopy(template)
    # 模板备注母版只有占位符类型，没有坐标。显式布局可兼容备注页打印。
    for item in notes.findall(".//p:sp", NS):
        placeholder = item.find(".//p:ph", NS)
        kind = placeholder.get("type")
        if kind in ("sldImg", "body"):
            placeholder.set("idx", "2" if kind == "sldImg" else "3")
            bounds = (.75, .25, 6, 3.375) if kind == "sldImg" else (.41, 3.80, 6.68, 5.98)
            props = item.find("p:spPr", NS)
            current = props.find("a:xfrm", NS)
            if current is not None:
                props.remove(current)
            transform(props, *bounds)
    shape = next(
        item for item in notes.findall(".//p:sp", NS)
        if item.find(".//p:ph", NS).get("type") == "body"
    )
    lines = ["讲稿", script, "", "可能提问"]
    for question, answer in questions:
        lines.extend((f"问：{question}", f"答：{answer}"))
    body = shape.find("p:txBody", NS)
    # 优化曲线逐点讲解时，为打印备注页保留完整问答。
    compact = len(script) > 550
    explicit_text(body, "\n".join(lines), font, 10 if compact else 12, INK)
    for paragraph in body.findall("a:p", NS):
        value = paragraph.find("a:r/a:t", NS).text
        if value and not value.startswith("问："):
            after = ET.Element(tag("a:spcAft"))
            add(after, "a:spcPts", val=220 if compact else 420)
            paragraph.find("a:pPr", NS).insert(0, after)
        if value in {"讲稿", "可能提问"} or (value or "").startswith("问："):
            paragraph.find("a:r/a:rPr", NS).set("b", "1")
        if value in {"讲稿", "可能提问"}:
            style = paragraph.find("a:r/a:rPr", NS)
            style.set("sz", "1400")
            style.find("a:solidFill/a:srgbClr", NS).set("val", PURPLE[1:])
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
    parts = package_shell(originals, len(PAGES) + 1, f"广西十机风电功率预测{REPORT_TITLE}", "孙华海")
    first = Slide(ET.fromstring(originals["ppt/slides/slide1.xml"]), font,
                  ET.fromstring(originals["ppt/slides/_rels/slide1.xml.rels"]))
    cover(first)
    save_page(parts, originals, first, 1, *NOTES[0])
    if len(NOTES) != len(PAGES) + 1:
        raise ValueError("汇报页数与讲稿不一致")
    for page, draw in enumerate(PAGES, 2):
        slide = new_body(originals, page, font, example=False)
        section = 0 if page <= 3 else 1 if page <= 10 else 2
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

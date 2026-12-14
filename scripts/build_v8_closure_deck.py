"""生成 W50 阶段汇报，使用 V1–V8 验证集台账和同样本配对汇总。

加 --ultra-short 生成超短期主讲版，默认生成三类任务备查版。传入 --refresh-template
时同步重建模板的四种内页，原样保留 W49 封面及其备注。
"""

import argparse
from copy import deepcopy
from datetime import date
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
SECTIONS = ("预测任务与评价", "模型与优化", "验证结果与下一步")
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
        fig = draw(w, h)
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message=r"Glyph .* missing from font")
                with BytesIO() as image:
                    fig.savefig(image, format="png", dpi=300, transparent=True)
                    data = image.getvalue()
        finally:
            plt.close(fig)
        self.png(filename, data, x, y, w, h, description)

    def png(self, filename, data, x, y, w, h, description):
        image_id = f"rIdChart{len(self.media) + 1}"
        self.media[filename] = data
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
# 第 13 页为 compare_experiments(各自初始对照, 入选配置) 的同日差及 7 天块区间。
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
    2: ("风电功率预测，误差可能出在哪里？",
        "先看风有没有报准，再看机组能把多少风能转成电能。两者都影响十台风机的总出力。",
        "研究对象为广西十台风机。下图用于解释误差来源，机组运行记录用于事后核查。"),
    3: ("日前模型漏报了验证首日上午的功率骤降",
        "验证首日上午，十台风机合计实测功率一度接近零，日前模型仍预测约 13 MW。晚间两条曲线重新接近。",
        "2025 年 10 月 20 日，十机实测及 V6 日前预测共 144 对有效点。图中按小时取均值，评分仍用原生 10 分钟数据。"),
    4: ("预测同一时段，三类模型能用哪些信息？",
        "以 10 月 20 日 10 时至 12 时为例。起报越早，现场观测离目标越远，模型越依赖天气预报。",
        "示例时刻均为北京时间。气象输入按可用时刻筛选，集合预报按起报后 9 小时可用的研究假设回测。"),
    5: ("同一批日期上，模型比基线好多少？",
        "日均准确率反映整体误差，达标天数反映每天能否过线。两个指标需要一起看。",
        "验证期为 2025 年 10 月 20 日至 2026 年 4 月 19 日，共 182 天。十机求和，广西原生 10 分钟研究代理评分。"),
    6: ("超短期如何把现场观测和天气预报结合起来？",
        "十台风机共享当前风场信息，每台机组保留自己的出力状态。网络结合未来风况，预测各台机组能上调或下调多少。",
        "机组记录只取起报前已完成的时段，天气预报按起报时可用的版本选取。"),
    7: ("提前越久，沿用最近实测功率的误差越大",
        "提前十分钟，两种方法的得分接近。提前四小时，滚动模型比持续法高 28.86 个百分点。",
        "左图按提前量分别评分。10–150 分钟有 162 个共同完整日，160–240 分钟有 161 个。右侧为融合时网络预测的权重。"),
    8: ("超短期准确率从 61.56% 升至 75.22%",
        "第一步按提前量切换模型，增幅最大。后续版本再改进天气输入、十机联合训练和功率约束。",
        "验证集 161 个共同完整日，十机求和。每个目标时刻先平均 24 次预测，再按广西原生 10 分钟研究代理口径评分。"),
    9: ("日前和中期如何预测一天的功率曲线？",
        "树模型学习单台机组在相似风况下的出力，序列模型利用前后时段的风况。两路预测按提前日加权。",
        "日前预测次日全天，中期覆盖未来七天。这里重点比较第 4 日，即第 73 至 96 小时。"),
    10: ("天气预报能提供哪些额外信息？",
        "对准同一目标时刻，分别比较前后两版预报、同一批模拟成员和场站周围的格点。",
        "12Z 与 18Z 表示世界时 12 时和 18 时起报。圆点与格点仅示意计算方法，不代表实际风速。"),
    11: ("日前准确率从 54.87% 升至 59.56%，哪一步提升最大？",
        "加入欧洲集合预报后，日均准确率提高 2.996 个百分点，达标日从 68 天增至 82 天。再加入周边九个格点的风况，多达标 3 天。",
        "验证集 162 个共同完整日，十机求和，广西 10 分钟研究代理评分。起点为单时次融合模型，W49 基线仅覆盖 144 天，见第 13 页。"),
    12: ("中期第 4 日准确率从 51.67% 升至 56.84%",
        "欧洲集合预报带来最大增幅，日均准确率提高 3.220 个百分点。加入邻域风况后，再引入美国集合预报又多达标 3 天。",
        "验证集 162 个共同完整日，十机求和，广西 10 分钟研究代理评分。仅第 4 日按公开细则 40% 门槛统计，增幅按舍入前的准确率计算。"),
    13: ("三类预测各有多少天达标？",
        "在共同完整日上，相对各自初始基线，超短期多达标 73 天，日前多达标 26 天，中期第 4 日多达标 9 天。",
        "验证期为 2025 年 10 月 20 日至 2026 年 4 月 19 日，共 182 天。十机求和，采用广西原生 10 分钟研究代理评分。"),
    14: ("中等出力时三类模型都低估，V8 也未改善达标天数",
        "日前在中等出力时平均低估 8.68 MW，第 4 日低估 10.31 MW。统一上调预测会加重低出力时的高估。",
        "偏差按全部有效点计算，超短期 25,212 点，日前和中期各 25,754 点。达标日按共同完整日计算，超短期 161 天，日前 162 天。"),
    15: ("下一步先查清中等出力时为什么低估",
        "固定当前入选模型，先区分风速预报偏差和风速到功率的转换误差，再决定是否修正模型。",
        "下一轮仍在验证集上选型。正式考核还需原生 15 分钟并网点实测、核定容量和对应报送版本。"),
}


def cover(slide, *, title_text=REPORT_TITLE, subtitle_text="超短期 10–240 分钟  ·  日前 D+1  ·  中期 D+1～D+7"):
    slide.replace(4, "项目阶段汇报   ·   2026 W50", 12, WHITE, True, "ctr")
    title = slide.replace(5, f"广西十机风电功率预测\n{title_text}", 35, WHITE, True)
    set_position(title.find("p:spPr/a:xfrm", NS), .82, 1.89, 7.05, 1.42)
    subtitle = slide.replace(6, subtitle_text, 17, "#F4ECF7")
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
                                                ("139 / 161", "85 / 162", "141 / 162"), strict=True)):
        x, y = 8.78, TOP + i * 1.72
        slide.card(x, y, RIGHT - x, 1.50)
        slide.box(x+.23, y+.17, 3.44, .29, task, size=15, bold=True)
        slide.box(x+.22, y+.56, 1.98, .59, value, size=30, color=PURPLE, bold=True)
        slide.box(x+2.22, y+.57, 1.45, .27, days, size=14, bold=True, align="r")
        slide.box(x+2.12, y+.92, 1.55, .25, "达标日 / 完整日", size=11, color=AXIS, align="r")
    caption(slide, "左图的共同完整日依次为 161、144 和 162 天。右侧按各模型全部完整日计分，超短期、日前和中期第 4 日达标线分别为 65%、60%、40%。")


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
                  color=RED if key == "bias" else PURPLE)
        slide.box(9.36, y+1.13, 3.12, .63, detail, size=13, color=AXIS)
    slide.box(9.35, 4.12, 3.04, .012, fill=GRID)


def physics(slide):
    slide.card(LEFT, TOP, CONTENT, 4.94, "从天气预报到十机总功率")
    for i, (title, detail, question, evidence) in enumerate((
        ("场站风况", "预报风速与风向", "强风何时到达？", "对齐预报与机舱测风"),
        ("单机功率", "风况与机组特性", "同样的风能发多少电？", "比较相近风况下的出力"),
        ("十机总功率", "各台实际出力之和", "哪些机组能正常发电？", "核对限电和停机记录"),
    )):
        x = .94 + i * 4.00
        slide.box(x, 2.56, 3.34, .45, title, size=22, bold=True, color=PURPLE, align="ctr")
        slide.box(x, 3.15, 3.34, .35, detail, size=15, color=AXIS, align="ctr")
        if i < 2:
            slide.box(x+3.34, 2.62, .66, .58, "→", size=29, color=GRAY, align="ctr")
        slide.box(x, 4.30, 3.34, .40, question, size=16, bold=True, align="ctr")
        slide.box(x, 4.93, 3.34, .35, evidence, size=14, color=AXIS, align="ctr")
    slide.box(.96, 3.91, 11.40, .012, fill=GRID)
    slide.box(.96, 5.83, 11.40, .40, "同一次功率骤降，可能是风变小了，也可能是机组受限。", size=17, bold=True, align="ctr")
    caption(slide, "机舱风速受叶轮和运行状态影响，诊断时需要同时核对机组记录。")


def scoring(slide):
    slide.card(LEFT, TOP, HALF, 4.94, "怎样给一天的预测打分？")
    slide.card(SECOND, TOP, HALF, 4.94, "每条优化曲线从哪里起步？")
    for x, rows in (
        (LEFT, (("每 10 分钟", "先把十台机组的功率相加，再算预测误差。"),
                ("每天 144 点", "全天数据齐全才评分，误差越小，得分越高。"),
                ("逐日判断", "超短期 65%，日前 60%，中期第 4 日 40%。"))),
        (SECOND, (("超短期   ·   161 天", "持续法把最近的实测功率沿用到未来四小时。"),
                  ("日前   ·   162 天", "树模型和序列模型只用一版美国天气预报。"),
                  ("中期第 4 日   ·   162 天", "按提前日分别训练，每台风机用一组决策树。"))),
    ):
        for i, (title, detail) in enumerate(rows):
            y = 2.51 + i * 1.30
            slide.box(x+.25, y, HALF-.5, .36, title, size=17, bold=True, color=PURPLE)
            slide.box(x+.25, y+.49, HALF-.5, .39, detail, size=14, color=AXIS)
            if i < 2:
                slide.box(x+.25, y+1.06, HALF-.50, .01, fill=GRID)
    caption(slide, "日前另与 W49 单点树模型比较。该基线只有 144 个共同完整日，单独在总览中报告。")


def flow(slide, title, columns, result):
    """Two input paths feeding a shared prediction, with native editable text."""
    slide.card(LEFT, TOP, CONTENT, 4.94, title)
    for j, (heading, rows) in enumerate(columns):
        x = .91 + j * 4.03
        slide.box(x, 2.36, 3.43, .31, heading, size=14, color=GRAY, bold=True)
        for i, (label, detail) in enumerate(rows):
            y = 2.95 + i * 1.43
            slide.box(x, y, 3.44, .35, label, size=17, color=PURPLE, bold=True)
            slide.box(x, y+.43, 3.44, .70, detail, size=13.5, color=AXIS)
            if j == 0:
                slide.box(x+3.32, y+.22, .60, .44, "→", size=23, color=GRAY, align="ctr")
    slide.box(8.24, 3.72, .55, .70, "→", size=25, color=GRAY, align="ctr")
    slide.box(.92, 5.80, 11.45, .012, fill=GRID)
    slide.box(.92, 5.98, 11.45, .37, result, size=15.5, bold=True, align="ctr")


def rolling_model(slide):
    flow(slide, "超短期 V7 一次起报预测未来 10 至 240 分钟", (
        ("起报时已知的信息", (
            ("十台机组的历史观测", "逐台读取历史功率、机舱风速\n和机舱测风与预报的差值。"),
            ("未来四小时的预报", "美国全球预报系统（GFS）、\n欧洲集合预报及其九点风场。"))),
        ("十机联合网络", (
            ("保留单机差异", "分别提取各机组特征，求十机\n平均特征后再传回每台机组。"),
            ("区分预测提前量", "把每个时点的风况与提前量\n一起编码，得到 24 组特征。"))),
        ("两路特征相加后逐台预测", (
            ("先预测功率变化", "上调受剩余容量限制，\n下调受当前出力限制。"),
            ("再与最近实测融合", "每个提前量有自己的权重，\n越近通常越依赖最近实测。"))),
    ), "每台风机输出 24 个功率值，逐时点相加得到十机总功率。每隔 10 分钟重新预测。")
    caption(slide, "例如 09:50 起报，使用截至 09:40 的机组记录，预测 10:00 至 13:50 的功率。")


def horizon(slide):
    main_plot(slide, "固定提前量下的十机日均准确率（%）", "horizon", chart_horizon,
              "超短期 V7 与持续法在 24 个提前量上的日均准确率",
              (("提前 10 分钟", "网络占 3.5%", "持续法已有 85.31%，\n融合后为 85.37%。"),
               ("提前 4 小时", "网络占 100%", "持续法降至 35.96%，\n滚动模型仍有 64.82%。")))
    caption(slide, "功率约束示例：当前出力为容量的 70%，向上只能再增 30%。若网络用掉一半上调空间，融合前的预测就是容量的 85%。")


def daily_models(slide):
    flow(slide, "两路模型各自预测每台风机全天的功率", (
        ("同一天的两种看法", (
            ("看一个目标时点", "取该时点的预报风况和起报前\n已知的历史功率。"),
            ("看一整段天气过程", "保留前后时段的逐小时天气\n和历史功率序列。"))),
        ("两路模型分别训练", (
            ("LightGBM 决策树", "逐台学习相似风况下的出力，\n逐点给出预测。"),
            ("Transformer 序列模型", "结合前后风况判断起风与减弱\n时段，联合预测全天曲线。"))),
        ("按提前日选择融合权重", (
            ("日前 D+1", "树模型约占 31%，\n序列模型约占 69%。"),
            ("中期 D+4", "树模型约占 11%，\n序列模型约占 89%。"))),
    ), "每个时点把两路预测加权，再将十台机组相加，得到一天 144 个十机功率值。")
    caption(slide, "两项任务都使用两路模型。权重由训练期内的时间分折确定，验证时保持固定。")


def weather(slide):
    slide.card(LEFT, TOP, CONTENT, 4.94, "以明天 10:00 的风速预报为例")
    for i, (title, question, detail) in enumerate((
        ("两次起报", "预报改了多少？", "对齐同一目标时刻，保留旧值，\n再算新版减旧版的差值。"),
        ("同一位置的多次模拟", "各成员的判断一致吗？", "欧洲集合预报有 51 个成员。\n平均值表示风速，标准差表示分歧。"),
        ("同一时刻的九个格点", "附近哪里风更强？", "按中心风向找上风侧最大风速，\n再算两侧风矢量差和九点离散度。"),
    )):
        x = .89 + 3.94*i
        slide.box(x, 2.38, 3.66, .37, title, size=16, bold=True, align="ctr")
        slide.box(x, 4.69, 3.66, .39, question, size=16, bold=True, color=PURPLE, align="ctr")
        slide.box(x, 5.28, 3.66, .81, detail, size=13, color=AXIS, align="ctr")
        if i < 2:
            slide.box(x+3.79, 2.36, .01, 3.78, fill=GRID)
    for i, label in enumerate(("12Z   较早一版", "18Z   六小时后")):
        slide.box(1.48, 3.07+.69*i, 2.46, .45, label, size=15, color=PURPLE if i else GRAY,
                  fill="#F5EFF7" if i else CANVAS, bold=True, align="ctr")
    for i, offsets in enumerate(((-.31, -.15, 0, .15, .31), (-1.06, -.59, 0, .59, 1.06))):
        y = 3.29+.69*i
        slide.box(5.33, y, 2.66, .015, fill=GRID)
        for dx in offsets:
            slide.box(6.59+dx, y-.06, .13, .13, fill=TEAL if i == 0 else PURPLE, radius=6)
    for i in range(3):
        for j in range(3):
            color = PURPLE if i == j == 1 else TEAL if j == 0 else GRID
            slide.box(9.85+j*.50, 2.96+i*.46, .43, .39, fill=color, radius=3)
    slide.box(9.28, 3.31, .5, .55, "→", size=22, color=TEAL, align="ctr")
    caption(slide, "示意图中，圆点越分散表示风速分歧越大。右图假设风从左侧吹来，绿色为上风侧，紫色为中心格点。")


def diagnosis(slide):
    main_plot(slide, "入选模型的十机平均偏差（预测减实测）", "bias", chart_bias,
              "绿色为低出力，紫色为中等出力，三类预测均在中等出力时低估",
              (("超短期增加 GFS 九点风场", "139 → 137 天", "日均准确率下降\n0.112 个百分点，保留 V7。"),
               ("日前补充风切变和阵风", "85 → 81 天", "日均准确率下降\n0.277 个百分点，保留 V6。")))
    caption(slide, "绿色为实测出力低于容量代理的 20%，紫色为 20% 至不足 80%。右侧为 V8 候选与入选模型的达标日对比。")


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


PAGES = (physics, sample, inputs, scoring, rolling_model, horizon, progress, daily_models,
         weather, day_ahead_progress, day_four_progress, overview, diagnosis, closure)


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
    (  # 01
        "假设现在需要报出明天上午十点的发电功率。我们要先判断那个时候风有多大，还要判断十台风机在这种风况下能发多少电。如果把任务改成只提前十分钟，刚刚测到的功率就变得很有用。今天我们就从这两个场景出发。\n"
        "我会先用验证期第一天的实测曲线，说明怎样定位预测误差。接着看两套模型，一套每十分钟更新未来四小时的功率，另一套一次给出全天的功率。看清模型怎样工作以后，再看每次修改解决了什么问题，以及同一批日期上究竟改善了多少。\n"
        "先交代最主要的发现。超短期的收益主要出现在较长提前量。日前和中期第 4 日，改善最明显的一步都是补充欧洲集合预报。最后还要回到机组的实际出力，因为即使天气信息增加了，模型在中等出力时仍然经常报低。",
        (("这次的结果代表整个风电场吗？", "我们先把十台机组的功率相加，再按原生十分钟数据评分。并网点还会受场内损耗等因素影响，正式考核需要另行核对并网点数据和核定容量。"),
         ("V8 是三类任务共同上线的版本吗？", "V8 是本次实验阶段。三条线各自选型，超短期采用 V7，日前和中期采用 V6。这里汇报的是离线验证结果。")),
    ),
    (  # 02
        "从左往右看。天气预报告诉我们，未来某个时刻，场站附近预计吹什么方向的风、风速有多大。预报给出的是格点上的风况。风机分布在不同位置，机舱真正感受到的风可能与这个格点有差别。即使风速峰值预报准确，只要起风时间早报或晚报一小时，逐时点的功率就可能错开。\n"
        "接下来是从风到电。举个例子，两台机组面对相似的预报风速，实际发电功率仍可能不同。局地风况和机组自身特性都会影响出力。因此我们保留逐台预测，再把同一时刻十台机组的功率加起来。\n"
        "最后还有一个容易忽略的条件。即使风足够大，如果部分机组停机或受调度限制，实际出力也可能很低。只看总功率，很难判断是哪一环出了问题。\n"
        "所以后面每次优化，都可以问两句。它给模型补充了什么原来不知道的信息？它改变了模型把这些信息换算成功率的方式吗？先用验证第一天的例子看看两类误差为什么难分。",
        (("能直接用一条风速功率曲线预测吗？", "可以作为参照。相同预报风速下，风向、局地风况和设备状态仍有差异，一条固定曲线难以区分。"),
         ("是否已经把实际停机信息输入了模型？", "这里把停机和限电视为待核查原因。事后才取得的记录不能用于当时的预测。")),
    ),
    (  # 03
        "这里选的是验证期第一天，10 月 20 日。绿色实线是十台机组监控与数据采集系统记录的有功功率之和，紫色虚线是前一天早上就要给出的预测。为了看清全天走势，图中每个点是从整点开始六次观测的平均值。\n"
        "沿绿色实线看，上午九点这一小时还有约 15 兆瓦，接下来两个小时降到了零附近。模型给出的两个小时均值分别是 12.85 和 12.65 兆瓦。到了晚上七点，实测和预测都在 22 兆瓦左右。一天内两条曲线有时贴得很近，有时会明显分开。\n"
        "如果要判断模型把起风时间报错了，还是把风速报高了，就要回到十分钟记录。先看各台机组是否同时下降，再对齐机舱风速和当时可用的预报。图上的小时平均会掩盖一小时内先降后升的变化。\n"
        "这张图给出了需要排查的时刻。风速骤变、调度限制和设备状态变化都可能造成类似形状。下一页先把时钟拨回起报时刻，看看模型当时能知道什么。",
        (("为什么选这一天？", "按时间顺序取验证期第一天，十台风机的实测和日前预测在 144 个时点都完整。单日用于解释误差形态，半年结果仍以全部完整日为准。"),
         ("上午高估和后面讨论的中出力低估矛盾吗？", "分组依据是实际出力。上午实际功率接近零，属于低出力。中出力低估描述的是另一组时点在整个验证窗口的平均现象。")),
    ),
    (  # 04
        "假设目标是预测 10 月 20 日上午十点的功率。超短期可以在九点五十分起报，机组记录留出一个十分钟间隔，最新能看到九点四十分。一次起报给出未来 24 个点，十分钟以后再更新一轮。\n"
        "日前的截止时间是 10 月 19 日早上八点四十五分。当天上午后续的变化还看不到，所以对十点这个目标，历史功率特征取的是 10 月 18 日十点。中期第 4 日则在 10 月 16 日就要作出预测，对应的历史功率取自 10 月 15 日十点。\n"
        "例如九点五十分起报时，即使某批天气预报的起报标签早于九点五十，只要当时还没有发布，就要沿用上一批可用预报。回测时每次起报都要重新做这一步，不能在事后用更新的预报补回去。\n"
        "天气资料也有时间限制。起报时间和真正能下载的时间有间隔，回测要按后者判断。这一点决定了我们能否在实际业务中复现当前成绩。\n"
        "这也决定了比较方法。每个方案都要回到它当时真正能预测的时点。下一页先说明哪些日期可以一起比较，以及怎样计算达标天数。",
        (("训练数据和验证数据怎样分开？", "训练资料覆盖 2023 年 12 月 11 日至 2025 年 10 月 18 日。10 月 19 日留作间隔，只在满足截止条件时作为可见历史。10 月 20 日开始验证，更新模型时只能使用当时已知的数据。"),
         ("集合预报的发布时间能逐批确认吗？", "美国全球预报系统按归档公开时标筛选。欧洲和美国集合预报目前统一预留九小时发布延迟，实际逐批可用时刻还需核实。")),
    ),
    (  # 05
        "我们先约定怎么读后面的曲线。每十分钟，先把十台风机的预测相加，再减去同一时刻的实测总功率。一天应有 144 对数据，新旧模型和实测都完整，这一天才能进入配对比较。\n"
        "每天的准确率这样算。把每个时点的误差除以实测功率和容量代理两成之中的较大值，避免实测接近零时分母过小。把全天这些相对误差平方、求平均、开方，最后用一减去这个数。容量代理由训练期数据确定。我们对各天的得分取平均，另外逐日数有多少天跨过达标线。\n"
        "举例来说，一天的得分即使提高几个百分点，只要仍然低于门槛，达标天数就不会增加。相反，很多天恰好在门槛附近，均分变化很小也可能影响好几天。\n"
        "右边列出三条曲线各自的起点。日前需要特别说明，早期 W49 单点树模型只有 144 个共同完整日。为了连续比较后续版本，日前曲线从覆盖 162 天的单时次融合模型开始。最后的总览会单独回到那 144 天。\n"
        "公开细则要求超短期对同一目标的 16 次预测先取平均。例如对十点，从六点到九点四十五每十五分钟各报一次，只比较这十六次的均值与十点参考功率。十机研究每十分钟起报，因此同一目标有 24 次预测。中期第 4 日按 40% 统计，日前按 60%，超短期按 65%。",
        (("增幅的可信程度怎么判断？", "把同一天的新旧模型分数相减，再按连续七天为块重采样 2,000 次。95% 区间跨零时，不能确认有稳定增益。"),
         ("这里是正式场站考核吗？", "这里只比较十机十分钟研究代理。正式评分还需要十五分钟并网点实测、核定容量和实际报送版本。")),
    ),
    (  # 06
        "先看一次起报是怎么完成的。假设现在九点五十分，十台机组最新可用的记录到九点四十分。模型需要同时回答十点、十点十分，一直到十三点五十分，每台风机将发多少电。一次会产生十台乘二十四个预测值。\n"
        "上面这一路描述现场。每台机组先看自己的历史功率和机舱风速，结合时刻与机组编号形成一组特征。网络把十台机组的特征取平均，经过变换后加回各台机组自己的特征。这样既能利用共同的风况变化，又能保留某台机组当前出力偏低的信息。\n"
        "下面这一路描述未来。每个目标时刻都有相应的天气预报，网络还会接收它离起报时刻有多远。把这组信息与上面的机组状态相加，才能针对不同机组、不同提前量给出不同的调整幅度。\n"
        "最后看右侧。模型先以最近实测为起点，估计在可用范围内向上或向下走多少，再把得到的功率与最近实测加权。训练时既关注逐台误差，也关注十机合计后按天的误差。这样训练目标就与最后关心的总功率更接近。\n"
        "为什么最后还要保留最近实测？下一页把二十四个提前量拆开看。",
        (("联合训练是否已经学会风在机组间传播？", "当前网络共享十台机组的平均特征。这个设计能交换信息，现有对照不能单独证明它学到了风的传播方向或速度。"),
         ("每十分钟都重新训练吗？", "每十分钟更新输入并预测。模型参数每三十天用扩展后的历史数据重训，两个时间尺度不同。")),
    ),
    (  # 07
        "横轴从提前十分钟一直到四小时，纵轴是每个提前量单独计算的日均准确率。灰色虚线是持续法，把起报前最近一次看到的功率原样报到未来。紫线是联合使用十台机组历史功率、机舱风速和气象预报的滚动模型。\n"
        "左端两条线几乎重合，提前十分钟时，持续法已有 85.31%，滚动模型是 85.37%。两小时后，两条线分开到 56.37% 和 70.49%。四小时后，持续法只有 35.96%，滚动模型仍有 64.82%。这说明改进主要体现在减缓长提前量的精度下降。\n"
        "举个例子，如果机组当前出力占容量的七成，向上最多还能增加三成，向下最多能减少七成。网络给出向上调整一半时，模型只加剩余三成的一半，预测出力就是容量的八成半。\n"
        "模型对每个提前量分别确定融合权重。短时间内更多保留最近功率，时间越长，越依靠网络根据观测和预报估计接下来的变化。例如提前十分钟，网络只占 3.5%，其余沿用最近实测。因此刚才例子中的 85% 是网络给出的功率水平，融合后还会向当前的 70% 靠近。\n"
        "这里要分清两个数。64.82% 只看提前四小时的预测。下一页要看整套滚动方案，就把同一目标时刻在过去四小时收到的二十四次预测先求平均，再与实测逐点比较。两页回答的问题不同。",
        (("为什么提前四小时的 64.82% 低于 65%？", "65% 是每日的达标线，64.82% 是固定四小时提前量的跨日平均分。判断哪几天达标，需要逐日评分，不能用平均分代替。"),
         ("不同提前量的权重是怎样得到的？", "在训练期内部按时间划分的样本上估计，验证时固定。网络权重在十分钟时约为 3.5%，两小时时约为 97.1%，从 190 分钟起为 100%。")),
    ),
    (  # 08
        "持续法把最近一次实测功率沿用到未来四小时。对同一个目标时刻，我们平均不同起报时刻给出的 24 个预测，再按天评分。以下各版都比较同样的 161 个完整日，起点为 61.564%，66 天达标。\n"
        "V1 针对刚才看到的远端误差，先按提前量分工。前 30 分钟沿用实测，40 到 240 分钟把逐台树模型和神经网络的预测按约 86.5% 和 13.5% 加权。这样既保留近端的惯性，又允许远端随历史走势变化。准确率提高 6.716 个百分点，102 天达标。\n"
        "V2 要让远端预测及时跟上风况变化，分三步。先在训练期内用较早的数据训练、较晚的数据检验，重新估计远端权重，结果全部给了神经网络，得分升至 69.843%。再按每次起报时已发布的最新 GFS 预报更新百米风，升至 70.925%。最后每 30 天把新增历史并入训练集重训，升至 71.124%。三步共提高 2.844 个百分点，115 天达标。\n"
        "V3 考虑到十台机组处在同一风场，让一个网络同时预测十台机组，把十机总功率的平滑绝对误差也计入训练损失。每个提前量单独确定网络和持续法的权重，逐渐从沿用实测过渡到依靠网络。提高 1.390 个百分点，125 天达标。\n"
        "V4 让网络预测可调幅度的比例。上调时乘剩余容量，下调时乘当前功率。同时输入起报前 10、20、30、60 分钟的机舱风速，以及最近风速与 GFS 的差值。训练时按余弦曲线降低学习率，总功率平滑绝对误差权重从 1 调至 1.5。整版提高 1.316 个百分点，132 天达标。固定训练策略后，幅度约束和机舱风速两项合计提高 0.754 个百分点。\n"
        "V5 尝试让网络同时预测机舱风速，又试过用风速查功率曲线、乘机组可用比例来估算出力。两种做法都少了达标日，所以 V6 从 V4 继续。每次起报把可用的欧洲集合预报按目标时刻对齐，输入平均风速、风向和风速标准差，再算它与 GFS 的风速差，以及相对起报时的风速变化。提高 1.220 个百分点，138 天达标。\n"
        "V7 再看欧洲预报的九宫格。按中心风向找出上风侧，提取最大风速、东西和南北风矢量差以及九点风速标准差。提高 0.169 个百分点至 75.219%，139 天达标。增幅区间跨零。",
        (("机舱测风本身贡献了多少？", "在已有幅度约束时，加入机舱风速提高 0.461 个百分点。"),
         ("最后一步是否有效？", "平均绝对误差从 2885.91 降至 2830.69 千瓦，多达标一天，准确率增益仍需复核。")),
    ),
    (  # 09
        "以明天上午十点为例。LightGBM 为每台风机单独建模，学习这台机组在相似风速、风向和历史出力下通常能发多少电。Transformer 还会看九点到十一点风况如何变化，把十点放进全天曲线里预测。两路结果按固定比例合成，再把十台机组相加。\n"
        "权重在训练期内确定。先用较早时段训练两路模型，让它们预测后面的时段，再用这些预测和实测确定比例。以日前为例，同一台机组十点的树模型预测乘约 31%，序列预测乘约 69%，两项相加。第 4 日单独估计权重，序列模型占约 89%。\n"
        "这里很容易产生一个误解。图中上面一行是树模型，下面一行是序列模型。两项任务都要用到两行的结果，只是权重不同。模型在预测明天十点时可以使用明天十一点的天气预报，因为整段预报已经发布。它不能使用明天十一点才测到的功率。\n"
        "这两路模型都依赖预报。如果预报把一场大风提前了，两个模型都有可能跟着报早。所以接下来我们把注意力转向天气输入，看看除了某一个时刻的风速数值，还能从预报中得到什么。",
        (("权重更大是否说明单用 Transformer 更好？", "权重反映两路预测在训练期的互补关系。双时次日前融合比单用 Transformer 高 0.038 个百分点，95% 区间为负 0.497 至正 0.609 个百分点，无法确认融合本身有稳定优势。"),
         ("中期七天都用同样的权重吗？", "每个提前日分别确定权重。图中的 11% 和 89% 只用于第 4 日，不能推广到其他提前日。")),
    ),
    (  # 10
        "这页把三种常被混在一起的气象信息分开。请始终把目标固定在明天上午十点，每次只改变比较对象。\n"
        "左边比较预报起报时间。美国全球预报系统 GFS 每天有多个起报批次，12Z 比 18Z 早六小时。假设早一版预计明天十点风速为每秒八米，后一版调成六米，那么保留旧值八和变化量负二，可以让模型知道预报正在往下调。这里的数字只用来说明计算方法。\n"
        "中间比较同一次起报的模拟成员。欧洲集合预报 IFS ENS 用 51 个成员描述多种可能的天气过程。图里上下两排圆点中心相同，下面一排分得更开。即使平均风速接近，标准差也能告诉模型成员之间是否一致。日前和中期还给出风速的第十和第九十百分位数，描述分布的两端。\n"
        "右边比较空间位置。假如风从左向右吹，绿色三格就在上风侧。我们取其中的最大风速，再计算两侧风矢量的平均差和九点风速的标准差。这样模型能看到中心格点附近是否存在更强的风。仅凭这些特征还无法确定强风何时到达。\n"
        "下面看加入这些信息后，同样的日期上哪一步改善最明显。",
        (("集合分歧大就一定会报错吗？", "分歧反映成员之间的差异。成员也可能一起偏高或偏低，是否有用仍要看功率预测结果。"),
         ("超短期也输入相同的分位数吗？", "超短期使用集合平均风速、风向、风速标准差及与 GFS 和起报时风速的差值，和日前的输入不完全相同。")),
    ),
    (  # 11
        "起点只用 GFS 的 18Z 预报。逐台树模型和整日序列模型分别报出功率，再逐机、逐时点加权。下面固定同一批 162 个完整日，起点是 54.866%，63 天达标。\n"
        "V1 看预报改了多少。12Z 和 18Z 指世界时的起报时间，相隔六小时。先把两版预报对准明天同一小时，再保留旧值，并用新值减旧值。比如两版都预报明天十点，后一版把百米风速调低，模型就能看到调低的幅度。提高 0.790 个百分点，68 天达标。\n"
        "V2 看大风区是否在场站附近。以离场站最近的 GFS 格点为中心，取三行三列。东列减西列、北行减南行，分别求风矢量差的平均值。再按中心风向筛选上风格点，取最大风速，并计算九点风速标准差。提高 0.328 个百分点，仍是 68 天达标。\n"
        "V5 看同一次起报的不同模拟有多大分歧。把欧洲 51 个成员的东西、南北风分量分别求均值，另算风速均值、标准差及第 10 和第 90 百分位数。即使平均风速相同，模型也能区分成员集中和分散的情况。沿用原融合权重，准确率提高 2.996 个百分点，82 天达标。\n"
        "V6 给欧洲预报也加上九宫格。对每个预报时刻重复计算方向差异、上风侧最大风速和空间离散程度，与原有的成员统计量一起输入。准确率提高 0.577 个百分点至 59.557%，85 天达标。两次邻域试验的增幅区间都跨零，证据最清楚的是加入欧洲集合预报。\n"
        "我们还试过继续加入美国集合预报，日前达标日从 85 天回落到 82 天，所以日前停在这里。下一页看把同样的信息用到第 4 日，结果有什么不同。",
        (("为什么这里的起点与后面的总览不同？", "W49 只有 144 个共同完整日。总览比较这 144 天，准确率从 53.975% 升至 60.316%。本页从覆盖 162 天的单时次融合模型开始，所有点都使用相同日期。"),
         ("哪两步的增幅更有把握？", "7 天块重采样下，双时次预报的 95% 区间为 0.322 至 1.272 个百分点，欧洲集合预报为 1.875 至 4.189 个百分点。两次邻域试验的区间都包含零。")),
    ),
    (  # 12
        "起点是按提前日分别训练的 LightGBM。这里单看第 4 日，即第 73 至 96 小时。用对应时段的天气预报和起报前已知的历史功率，逐台预测全天 144 个点。按公开细则第 4 日的 40% 门槛重计，起点为 51.675%，132 天达标。\n"
        "V1 同时改了模型和天气输入。先把整天的风况序列送入 Transformer，让相邻时段的信息参与每个时点的预测，再将树模型和序列模型按约 11% 和 89% 融合。只用 18Z 时得分为 52.980%。再把 12Z 对齐到相同目标时刻，加入旧预报和两版差值，升至 53.042%。两步共提高 1.367 个百分点，131 天达标，其中双时次只贡献了约 0.062 个百分点。\n"
        "V2 把第 4 日每个预报时刻的 GFS 单点扩展到九点。用东西、南北两侧的风矢量差描述风场变化，用上风侧最大风速和九点标准差描述附近强风。提高 0.095 个百分点，126 天达标。前两步的均分都上升，但达标天数都下降。以这一步为例，新增 1 天过线，却有 6 天跌破 40%。\n"
        "V5 对欧洲 51 个成员逐时汇总。分别平均东西和南北风分量，再取风速均值、标准差及第 10 和第 90 百分位数。把这些统计量与 GFS 一起输入，保留第 4 日的融合权重。提高 3.220 个百分点，137 天达标，是曲线上最大的一步。\n"
        "V6 第一步在欧洲风场上计算同样的九点空间特征。成员之间的分歧反映同一位置有多少种预报结果，格点之间的差异反映强风分布在哪里。增加空间信息后提高 0.147 个百分点，138 天达标。\n"
        "V6 第二步保留以上输入，把美国 GEFS 的 31 个成员单独汇总成风分量均值和风速分布特征，按同一目标时刻追加给模型。再提高 0.330 个百分点至 56.835%，141 天达标。这个结论只适用于第 4 日。\n"
        "对照上一页，同样是追加美国集合预报，日前少了三天，第 4 日却多了三天。这就是两项任务虽然都叫 V6，最后使用的天气源却不同的原因。",
        (("欧洲集合预报的增幅有多大把握？", "增幅按逐日准确率的未舍入均值计算，再保留三位小数。欧洲集合预报提高 3.220 个百分点，7 天块重采样的 95% 区间为 2.405 至 4.090 个百分点。"),
         ("美国集合预报的收益能推广到整周吗？", "这里只验证第 4 日。相对已有欧洲邻域信息的方案，增幅为 0.330 个百分点，95% 区间为 0.029 至 0.661 个百分点。其余提前日需要单独比较。")),
    ),
    (  # 13
        "前面三条曲线看的是相邻版本，这里回到各自的初始基线。先看右边。每一天要有完整的 144 个十分钟点，才进入日均准确率和达标日统计。超短期用 65% 作为每日达标线，日前用 60%，中期第 4 日用 40%。因此日前平均值接近 60%，只说明整体水平，实际有 85 天达到要求。\n"
        "具体算分时，每个十分钟先把十台预测相加，与同一时刻的十机实测总和比较。每天得到一个分数，再对完整日取平均。达标天数则逐日数过线的次数，所以均分提高时，达标天数可能不变。\n"
        "左边把入选模型和最初的方案放回同一批日期。超短期与持续法比较，达标日由 66 天增至 139 天。日前与单点天气输入的树模型比较，由 52 天增至 78 天。中期第 4 日与按提前日训练的树模型比较，由 132 天增至 141 天。\n"
        "日前尤其要分清两个数字。基线只有 144 天完整，在这些天里准确率由 53.975% 提高到 60.316%。新模型还覆盖了另外 18 天，其中 7 天达标。把这些天也算进去，得到右边的 59.56%。\n"
        "最后看左边的横线。三项相对于各自起点的增幅区间都在零以上。这个结论只适用于当前验证窗口，不能说明后面每添一类特征都有帮助。下一页看两项没有通过的尝试。",
        (("为什么横线有长有短？", "相邻天气过程常常持续数日，因此我们按七天为一块做 2,000 次重采样。横线表示增益的 95% 置信区间。三组区间下限都大于零，但只能说明这个验证窗口中的配对结果。"),
         ("超短期 75.22% 是怎么计算的？", "对同一目标时刻，先对 24 个提前量的功率预测求均值，再按天评分。单次起报、固定提前量的表现要分开看。")),
    ),
    (  # 14
        "先看右边。V8 想检验，既然欧洲集合预报带来了改善，继续增加气象特征是否还会有帮助。超短期保留欧洲九点风场，再为美国 GFS 计算上风侧最大风速、两侧风矢量差和空间标准差。日前补充了八十米与百米风向夹角的余弦，以及地面阵风减百米风速的差值，用来描述风向随高度的变化和阵风强度。\n"
        "两项试验都保持原训练设置。超短期少达标两天，日前少四天。两项准确率变化的置信区间都包含零，因此先保留原方案。不能据此断言所有新增天气资料都无用。\n"
        "再看左边，这里画的是保留下来的三个模型。横轴是预测减实测，向左表示报低。以日前为例，实测低于容量代理两成时，平均报高 2.01 兆瓦。在两成到不足八成之间，却平均报低 8.68 兆瓦。两类误差互相抵消，单看总体平均值会低估问题。\n"
        "开头那次骤降，实测接近零，模型报高，恰好属于绿色这一组。不过我们仍不知道那次骤降的原因。更重要的是，分组用到了事后的实测，预测时不能先知道该落在哪组。下一步要找到起报时就能看到的信号。",
        (("按实际出力分组，会不会自然出现两头向中间收缩？", "会。按实测分组可能放大这种现象。还需要按预报风速和预测功率重新分组，检查偏差是否仍有规律，再判断是否具备可修正性。"),
         ("为什么没有分析更高出力？", "实测达到容量代理八成及以上的有效点每项只有两个，样本不足以判断。")),
    ),
    (  # 15
        "目前建议保留三条已经验证过的配置，下一轮优先做日前。先按风向和提前量核对预报风速与机舱观测的差异。机舱测风还受叶轮和设备工况影响，要结合运行状态解释。\n"
        "第一轮先固定日前模型和日期，逐时列出预报风速减机舱风速、预测功率减实测功率两列差值。在相似风向下，检查两列是否经常同时为负，再回看偏差最大的连续时段。这样可以选出优先核查的天气过程。\n"
        "随后把功率突然下降和连续低估的时段，与可取得的限电、检修和停机记录逐段对齐。若风速本身已经报低，优先评估新增气象源。若风速接近而功率仍偏低，再检查风速到功率的映射和可用机组数量。\n"
        "新天气源首先要能取得历史预报版本并核实发布时间。满足条件后，在同一批日期上只改变一项输入。最终要看到预测更准、达标天数不减少，而且低出力和中等出力的误差都没有恶化，才值得替换当前配置。\n"
        "回到开头的问题。提前十分钟，最近的实测已经很有价值。提前一天或四天，预报之间的分歧能提供额外信息。下一轮优先弄清日前中等出力低估发生在哪一环，再决定改天气输入还是改功率模型。",
        (("新天气源覆盖期更短，怎么保证公平？", "先在它与现有资料共有的日期上重算两套方案，再单列覆盖率和缺报回退表现。如果重合期太短，就先作为可行性试验。"),
         ("什么时候能给出正式场站考核成绩？", "需要取得原生十五分钟并网点实测、核定容量及当时实际报送的预测版本，逐时对齐并复核正式规则。当前十分钟结果用于研究选型。")),
    ),
)


SHORT_OUTPUT = OUTPUT.with_name("W50_孙华海_风电功率预测_超短期滚动预测与评分_详细讲稿版.pptx")
SHORT_SECTIONS = ("结果与数据", "模型结构", "验证与计划")
SHORT_TITLE = "超短期滚动预测与验证"
SHORT_FRAMES = {
    2: ("超短期预测验证结果",
        "在 161 个共同完整日中，V7 有 139 天达标，比沿用最近实测功率的持续法多 73 天。",
        "2025 年 10 月 20 日至 2026 年 4 月 19 日。十机 10 分钟研究代理，日达标线 65%。功率误差按 25,212 个共同有效时点计算。"),
    3: ("数据来源、字段与时间覆盖",
        "十机实测按机组和观测时刻读取，天气预报按起报时间、预报时效和格点对齐。",
        "按训练和验证窗口内的目标日期展示，首尾日期均计入。时间跨度不代表每天的实测和预测都完整。"),
    4: ("TimescaleDB 数据压缩与读取性能",
        "十机 SCADA 样本压缩后节省 83.3% 的存储空间。按机组计算平均功率快约 8.7 倍，读取全部明细的耗时基本不变。",
        "本机隔离实例，TimescaleDB 2.32.1。每种查询预热 2 次，交替执行 10 次取中位数。计时含服务端二进制输出，不含网络传输和模型训练。"),
    5: ("超短期滚动预测窗口",
        "以 09:50 起报为例，先读取已到达的观测和天气预报，再预测 10:00 到 13:50 每隔十分钟的十机总功率。",
        "研究采用北京时间和原生 10 分钟记录。每次起报只用已经完成的观测时段与当时可用的天气预报。"),
    6: ("功率下降过程的预测与实测对比",
        "实测功率从 9.19 MW 降至 0.63 MW。滚动模型跟上了下降趋势，但在 11:00 仍高估约 1.95 MW。",
        "验证集优选案例。在 171 个完整的 09:50 起报批次中，筛出首尾实测相差至少 4 MW 的 91 批，展示 V7 平均绝对误差最小的一批。"),
    7: ("分提前量预测准确率",
        "持续法把最近一次实测功率原样报到未来。提前十分钟，两种方法几乎一样。提前四小时，滚动模型高出 28.86 个百分点。",
        "验证集按提前量分别评分。10–150 分钟有 162 个共同完整日，160–240 分钟有 161 个。这里没有对不同提前量取平均。"),
    8: ("十机联合网络结构",
        "紫色路径保留单机状态，绿色路径汇总十机信息，蓝色路径提供未来 24 个时点的风况。",
        "V7 前向计算示意。矩阵标注为实际维度，格子与神经元数量仅作示意。预测头采用层归一化、两层全连接和双曲正切函数。"),
    9: ("功率约束与分提前量融合",
        "F01 首次训练期的最大实测功率为 5.317 MW。模型用它约束预测范围，实际可用功率还受风况、限电和停机影响。",
        "F01 首次训练期为 2023 年 12 月 11 日至 2025 年 10 月 18 日。最近功率和调整比例为示例值，融合权重取自 V7。"),
    10: ("超短期模型优化与增益",
        "第一步按提前量切换模型，日均准确率提高 6.716 个百分点。此后逐步更新天气输入、联合训练十台机组，并限制功率变化。",
        "2025 年 10 月 20 日至 2026 年 4 月 19 日，161 个共同完整日。每个目标先平均 24 次预测，再按十机求和的 10 分钟研究代理评分。"),
    11: ("树模型与联合网络验证对照",
        "V7 与 LightGBM 等权融合后，日均准确率与 V7 基本持平，平均绝对误差增加 0.141 MW。",
        "十机 10 分钟研究代理，161 / 182 个共同完整日，达标线 65%。各组共用 25,212 个有效时点。E 组两种模型各占一半，F 组三种模型各占三分之一。"),
    12: ("下周工作计划",
         "继续优化超短期、日前和中期功率预测模型，同时调研如何将天气预报细化到风场局地尺度。",
         "右图为流匹配（Flow Matching）降尺度原理示意，尚未用于本项目的功率预测验证。"),
}


def storage_performance(slide):
    # 见 W50 总览中的独立压缩对照，原始表未改动。
    slide.card(LEFT, TOP, 4.46, 4.94, "存储占用（含索引）")
    slide.box(.96, 2.50, 3.85, .69, "节省 83.3%", size=29, color=PURPLE, bold=True)
    for i, (label, value, color) in enumerate((("未压缩行存", 142.91, GRAY), ("压缩列存", 23.92, PURPLE))):
        y = 3.43 + i * 1.10
        slide.box(.96, y, 1.8, .36, label, size=14, color=AXIS)
        slide.box(2.71, y, 2.0, .36, f"{value:.2f} MiB", size=15, bold=True, color=color, align="r")
        slide.box(.96, y+.50, 3.75*value/142.91, .23, fill=color)
    slide.box(.96, 5.75, 3.89, .45, "压缩前后逐行核对，差异为 0 行。", size=13, color=AXIS)
    slide.card(5.32, TOP, 7.37, 4.94, "查询耗时（毫秒，越短越好）")
    for i, (title, before, after, result) in enumerate((
        ("按机组计算平均功率", 115.205, 13.293, "加速 8.7 倍"),
        ("读取全部五字段明细", 235.1915, 238.297, "耗时增加 1.3%"),
    )):
        y = 2.48 + i * 1.95
        slide.box(5.65, y, 4.12, .40, title, size=15, bold=True)
        slide.box(9.84, y, 2.45, .40, result, size=15, color=TEAL if not i else AXIS, bold=True, align="r")
        for j, (label, value, color) in enumerate((("行存", before, GRAY), ("列存", after, PURPLE))):
            top = y + .55 + j*.49
            slide.box(5.65, top, .82, .40, label, size=13, color=color, bold=True)
            slide.box(6.48, top+.10, 4.68*value/250, .20, fill=color)
            slide.box(11.24, top, 1.05, .40, f"{value:.1f}", size=14, color=color, bold=True, align="r")
    slide.box(5.64, 4.20, 6.68, .012, fill=GRID)
    caption(slide, "2023 年 12 月 11 日至 2026 年 4 月 19 日，十台风机共 1,214,934 条记录。项目库另有 11 张表已启用压缩，合计节省 82.4%。")


def rolling_results(slide):
    slide.card(LEFT, TOP, CONTENT, 4.94, "持续法与十机联合网络 V7 的同日对比")
    for i, (label, baseline, joint, limit, unit, gain) in enumerate((
        ("日均准确率", 61.56, 75.22, 100, "%", "提高 13.655 个百分点"),
        ("达标天数", 66, 139, 161, " 天", "净增 73 天"),
        ("平均绝对误差", 3.772, 2.831, 4, " MW", "降低 0.941 MW"),
    )):
        y = 2.45 + i * 1.32
        if i:
            slide.box(.92, y-.17, 11.48, .012, fill=GRID)
        slide.box(.94, y, 2.04, .96, label, size=17, bold=True)
        for j, (method, value, color) in enumerate((("持续法", baseline, GRAY), ("V7", joint, PURPLE))):
            top = y + .49 * j
            slide.box(2.99, top, .95, .44, method, size=13, color=color, bold=True)
            length = 4.16 * value / limit
            slide.box(3.98, top+.115, length, .21, fill=color)
            slide.box(4.10+length, top, 1.44, .44, f"{value}{unit}", size=14, color=color, bold=True)
        slide.box(9.57, y, 2.90, .96, gain, size=15, color=TEAL, bold=True, align="ctr")
    caption(slide, "75.22% 衡量整套滚动预测，按同一目标时刻的 24 次预测均值评分。只看提前 4 小时的预测，V7 准确率为 64.82%。")


def datasets(slide):
    # 按已入库的研究目标日比较，不将下载缓存或起报日期混入覆盖窗口。
    first, last = date(2023, 12, 11), date(2026, 4, 19)
    fields = ("有功\n功率", "机舱\n风速", "风矢量\nU、V", "风速\n均值", "风速\n标准差", "风速\n分位数", "九点\n风场")
    rows = (
        ("十机实测 SCADA", first, (0, 1)),
        ("美国 GFS", first, (2,)),
        ("欧洲 IFS ENS", first, (2, 3, 4, 6)),
        ("美国 GEFS", first, (2, 3, 4, 5)),
        ("欧洲 IFS 12Z", date(2025, 7, 21), (2, 6)),
        ("欧洲 AIFS Single 12Z", date(2025, 10, 20), (2, 6)),
    )
    slide.card(LEFT, TOP, CONTENT, 4.94)
    x0, x1 = 4.75, 6.98
    slide.box(.93, 1.96, 2.20, .40, "数据源", size=13, bold=True, color=GRAY)
    slide.box(3.22, 1.96, 1.48, .40, "起始日期", size=13, bold=True, color=GRAY)
    slide.box(x0, 1.96, x1-x0, .40, f"截至 {last}", size=13, color=GRAY, bold=True, align="r")
    for j, field in enumerate(fields):
        slide.box(7.29+j*.73, 1.81, .72, .69, field, size=11.6, bold=True, color=GRAY, align="ctr")
    slide.box(.91, 2.56, 11.49, .014, fill=GRID)
    slide.box(7.14, 1.91, .014, 4.40, fill=GRID)
    for i, (label, start, selected) in enumerate(rows):
        color = PURPLE if i < 3 else GRAY
        y = 2.90 + i * .596 + (.10 if i >= 3 else 0)
        slide.box(.93, y-.18, 2.28, .36, label, size=13.8, color=color, bold=True)
        slide.box(3.22, y-.18, 1.49, .36, str(start), size=13.3, color=AXIS)
        left = x0 + (x1-x0) * (start-first).days / ((last-first).days+1)
        slide.box(x0, y-.015, x1-x0, .03, fill=GRID)
        slide.box(left, y-.076, x1-left, .152, fill=color, radius=3, name=f"{label} 覆盖时段")
        for j, field in enumerate(fields):
            r = .103 if j in selected else .034
            slide.box(7.65+j*.73-r, y-r, 2*r, 2*r, radius=9, fill=color if j in selected else GRID,
                      name=f"{label} {field.replace(chr(10), '')} {'读取' if j in selected else '未取'}")
    slide.box(.91, 4.44, 11.49, .012, fill=GRID)
    caption(slide, "大圆点表示读取该字段。紫色为 V7 输入，灰色为对照资料。U、V 分别表示东西向和南北向风速分量。")


def rolling_flow(slide):
    """V7 forward pass, omitting the batch dimension. All components are editable."""
    slide.card(LEFT, TOP, CONTENT, 4.94)
    blue, lilac, mint = "#2563A5", "#F5EAF7", "#E4F5F1"

    def label(x, y, value, size=12, color=INK, bold=False, width=2.3):
        slide.box(x-width/2, y-.16, width, .32, value, size=size, color=color, bold=bold, align="ctr")

    def link(x, y, u, v, color=AXIS, *, arrow=True, weight=1.25):
        connector = add(slide.tree, "p:cxnSp")
        nv = add(connector, "p:nvCxnSpPr")
        slide._name(nv, "特征传递" if arrow else "连接线")
        add(nv, "p:cNvCxnSpPr")
        add(nv, "p:nvPr")
        props = add(connector, "p:spPr")
        transform(props, min(x, u), min(y, v), abs(u-x), abs(v-y))
        xf = props.find("a:xfrm", NS)
        if v < y:
            xf.set("flipV", "1")
        add(add(props, "a:prstGeom", prst="line"), "a:avLst")
        line = add(props, "a:ln", w=round(weight * 12700))
        solid(line, color)
        if arrow:
            add(line, "a:tailEnd", type="triangle", w="med", len="med")

    def plus(x, y):
        slide.box(x-.16, y-.16, .32, .32, "+", size=15, bold=True, align="ctr",
                  fill=WHITE, stroke=AXIS, radius=12, name="逐维相加")

    def matrix(x, y, color, rows, columns, dx=.098, dy=.084):
        # Schematic cells indicate shape only, never activation magnitudes.
        for i in range(rows):
            for j in range(columns):
                slide.box(x+(j-columns/2)*dx, y+(i-rows/2)*dy, dx-.012, dy-.012,
                          fill=color, name="特征矩阵")

    def dense(x, y, counts, color):
        layers = [[(x+(k-1)*.42, y+(i-(n-1)/2)*.22) for i in range(n)]
                  for k, n in enumerate(counts)]
        for left, right in zip(layers, layers[1:]):
            for a in left:
                for b in right:
                    link(*a, *b, "#B3A8BE", arrow=False, weight=.52)
        for layer in layers:
            for u, v in layer:
                slide.box(u-.056, v-.056, .112, .112, fill=color, radius=5, name="神经元示意")

    # The individual features bypass fleet pooling through the horizontal residual path.
    y = 3.66
    label(1.52, 2.93, "十机历史", 14, PURPLE, True)
    matrix(1.52, y, PURPLE, 10, 7)
    label(1.52, 4.31, "功率与测风", 11.5, AXIS)
    link(1.98, y, 2.41, y, PURPLE)
    dense(2.99, y, (4, 5, 3), PURPLE)
    label(2.99, 2.93, "共享编码器", 14, PURPLE, True)
    label(2.99, 4.31, "两层全连接", 11.5, AXIS)
    link(3.55, y, 3.94, y, PURPLE)
    plus(4.11, y)
    label(4.11, 2.19, "机组嵌入", 12.5, PURPLE, True)
    link(4.11, 2.43, 4.11, y-.17, PURPLE)
    link(4.28, y, 4.67, y, PURPLE)
    matrix(5.13, y, PURPLE, 10, 8)
    label(5.13, 4.31, "10 × 64", 12, PURPLE, True)
    link(5.61, y, 7.48, y, PURPLE)
    label(6.53, 3.40, "单机特征直连", 12, PURPLE, True)
    link(5.77, y, 5.77, 2.36, TEAL, arrow=False)
    slide.box(5.72, y-.05, .1, .1, fill=TEAL, radius=4)
    link(5.77, 2.36, 6.10, 2.36, TEAL)
    slide.box(6.13, 2.02, 1.22, .68, "十机均值\n线性变换", size=12, color=TEAL, bold=True,
              fill=mint, stroke="#A3D8CD", radius=4, align="ctr")
    link(7.35, 2.36, 7.65, 2.36, TEAL, arrow=False)
    link(7.65, 2.36, 7.65, y-.17, TEAL)
    label(8.53, 2.31, "共享特征", 12, TEAL, True, 1.44)
    label(8.53, 2.64, "1 × 64", 11.5, TEAL, width=1.44)
    plus(7.65, y)
    link(7.82, y, 8.46, y)
    plus(8.63, y)

    # Weather and lead embeddings supply a distinct vector for each forecast horizon.
    t = 5.44
    label(1.52, 5.02, "天气预报", 14, blue, True)
    matrix(1.52, t+.10, blue, 5, 8, .104, .087)
    label(1.52, 6.05, "GFS 与 IFS", 11, AXIS)
    link(2.02, t+.1, 2.40, t+.1, blue)
    slide.box(2.43, t-.17, 1.13, .54, "线性映射", size=12, color=blue, fill="#EAF2FC",
              stroke="#AAC8E6", align="ctr", radius=4, bold=True)
    link(3.56, t+.1, 3.94, t+.1, blue)
    plus(4.11, t+.1)
    label(4.11, 4.81, "提前量嵌入", 12, blue, True)
    link(4.11, 5.01, 4.11, t-.07, blue)
    link(4.28, t+.1, 4.67, t+.1, blue)
    matrix(5.13, t+.1, blue, 8, 8, .098, .077)
    label(5.13, 6.10, "24 × 64", 12, blue, True)
    link(5.61, t+.1, 8.63, t+.1, blue, arrow=False)
    link(8.63, t+.1, 8.63, y+.17, blue)
    label(7.03, 5.23, "每个提前量一组天气特征", 12, blue, True, 2.9)

    link(8.80, y, 9.10, y)
    for k in (2, 1, 0):
        slide.box(9.14+k*.07, 3.29-k*.07, .65, .86, fill=lilac, stroke=PURPLE, radius=2)
    label(9.54, 2.87, "融合特征", 12.5, PURPLE, True)
    label(9.54, 4.41, "10 × 24 × 64", 11.5, PURPLE, True)
    link(9.97, y, 10.28, y)
    dense(10.85, y, (4, 5, 1), PURPLE)
    label(10.85, 2.87, "预测头", 12.5, PURPLE, True)
    label(10.85, 4.41, "MLP + tanh", 11, AXIS)
    link(11.40, y, 11.67, y)
    matrix(12.02, y, TEAL, 10, 7, .085, .085)
    label(11.99, 2.87, "调整比例", 12.5, TEAL, True, 1.32)
    label(11.99, 4.41, "10 × 24", 11.5, TEAL, True, 1.32)
    slide.box(9.13, 5.03, 3.24, 1.05, fill=CANVAS, radius=5)
    label(10.75, 5.33, "10 台机组 × 24 个时点", 13, INK, True, 3.12)
    label(10.75, 5.77, "每个组合输出一个调整比例", 11.6, AXIS, width=3.20)
    caption(slide, "圆圈中的加号表示逐维相加。单机特征在 24 个时点复用，天气特征由 10 台机组共享。")


def issuance(slide):
    slide.card(LEFT, TOP, CONTENT, 4.94, "一次起报的输入与输出")
    for i, (clock, action, detail) in enumerate((
        ("09:40", "最新可用的实测", "各机组功率和机舱风速"),
        ("09:50", "起报", "读入当时可用的天气预报"),
        ("10:00", "第 1 个预测值", "提前 10 分钟"),
        ("13:50", "第 24 个预测值", "提前 4 小时"),
    )):
        x = .87 + i * 2.97
        color = GRAY if i == 0 else PURPLE if i == 1 else TEAL
        slide.box(x, 2.66, 2.68, .6, clock, size=27, bold=True, color=color, align="ctr")
        if i < 3:
            slide.box(x+1.34, 3.63, 2.97, .024, fill=GRID)
        slide.box(x+1.25, 3.55, .18, .18, fill=color, radius=8)
        slide.box(x, 4.02, 2.68, .4, action, size=16, bold=True, align="ctr")
        slide.box(x, 4.57, 2.68, .33, detail, size=12.6, color=AXIS, align="ctr")
    slide.box(.92, 5.41, 11.45, .012, fill=GRID)
    slide.box(.92, 5.73, 11.45, .41, "到 10:00 再起报一次，预测窗口向后移动十分钟，覆盖 10:10 至 14:00。", size=16, bold=True, align="ctr")
    caption(slide, "各时刻按事件顺序排列，间距不代表时长。每轮输出十台机组各 24 个值，再按目标时刻逐台求和。")


# 2026-03-10 09:50 北京时间，validation 的 24 个目标，十机求和后换算为 MW。
# w5_02_ultra_short_baseline 与 v7_us_01_ifs_spatial_3x3_rolling 的 predictions.parquet。
CASE_ACTUAL = (9.18917, 9.88895, 9.10384, 8.19420, 8.60396, 3.91266, 2.99691, 3.97868,
               3.55679, 3.81994, 3.26047, 2.46980, 2.40620, 1.87683, 1.63755, .58907,
               .70582, .60317, .48854, .31680, .60421, .68959, .70545, .63140)
CASE_V7 = (9.02260, 8.81094, 8.37691, 7.62769, 6.70815, 5.73748, 4.94495, 4.12084,
           3.50982, 2.86320, 2.36285, 1.84288, 1.67526, 1.56993, 1.32517, 1.19455,
           1.19078, .97888, .82216, .77259, .70069, .68631, .69175, .69970)
CASE_BASELINE = 9.10842


def rolling_case(slide):
    def draw(w, h):
        fig, ax = axes(w, h, (.092, .16, .875, .82))
        x = np.arange(24)
        ticks = (0, 3, 6, 9, 12, 15, 18, 21, 23)
        ax.set(xlim=(-.35, 23.5), ylim=(-.35, 12), yticks=range(0, 11, 2), xticks=ticks,
               xticklabels=[f"{10+i//6:02d}:{i%6*10:02d}" for i in ticks])
        ax.set_ylabel("十机功率（MW）", fontsize=12)
        ax.axhline(CASE_BASELINE, ls="--", color=GRAY, lw=1.8, label="持续法")
        ax.fill_between(x, CASE_V7, CASE_ACTUAL, color=PURPLE, alpha=.08)
        for vals, label, color in ((CASE_V7, "滚动模型 V7", PURPLE), (CASE_ACTUAL, "实测", TEAL)):
            ax.plot(x, vals, color=color, lw=2.3, marker="o", ms=4, label=label)
            point_label(ax, 6, vals[6], f"{vals[6]:.2f}", color, (7, 6 if color == PURPLE else -9),
                        size=12, align="left", background=WHITE)
        ax.legend(loc="upper right", ncol=3, frameon=False, fontsize=11.5)
        return fig

    slide.card(LEFT, TOP, 8.55, 4.94, "2026 年 3 月 10 日 09:50 起报的十机功率曲线")
    slide.plot("ultra-case", draw, .78, 2.28, 8.26, 4.08, "同一批次的持续法、V7 与实测，保留 24 个目标时刻")
    slide.card(9.40, TOP, 3.29, 4.94, "四小时平均绝对误差")
    for i, (name, values, color) in enumerate((("持续法", CASE_BASELINE, GRAY), ("滚动模型 V7", CASE_V7, PURPLE))):
        y = 2.72 + i*1.90
        mae = np.mean(np.abs(np.asarray(CASE_ACTUAL) - values))
        slide.box(9.69, y, 2.70, .36, name, size=15, color=AXIS, bold=True)
        slide.box(9.66, y+.47, 2.78, .64, f"{mae:.2f} MW", size=28, color=color, bold=True)
    slide.box(9.68, 4.22, 2.72, .012, fill=GRID)
    caption(slide, "本例展示模型跟随功率下降的能力。验证期内 171 次完整的同一时刻起报中，V7 四小时平均绝对误差的中位数为 1.75 MW。")


def lead_effect(slide):
    main_plot(slide, "固定提前量的十机日均准确率（%）", "horizon", chart_horizon,
              "按提前量比较持续法和滚动模型 V7，差距在长提前量上扩大",
              (("提前 10 分钟", "85.31% → 85.37%", "短时间内，最近的实测功率\n已经是很好的参照。"),
               ("提前 4 小时", "35.96% → 64.82%", "风况变化后，模型能根据\n天气预报调整功率。")))
    caption(slide, "横轴每个位置只看一个提前量。最右端的 64.82% 是提前四小时的平均得分，不能用它判断整套滚动预测有几天达标。")


def worked_example(slide):
    slide.card(LEFT, TOP, CONTENT, 1.39)
    slide.box(.94, 1.95, 4.70, .34, "假设最近实测为 3 MW", size=16, color=GRAY, bold=True)
    slide.box(.94, 2.39, 4.72, .31, "参考上调空间为 5.317 − 3 = 2.317 MW", size=14, color=AXIS)
    slide.box(5.25, 1.98, 7.05, .65, "3 + 2.317 × 50% ≈ 4.16 MW", size=22, color=PURPLE, bold=True, align="ctr")
    for x, title, formula, value, why in (
        (LEFT, "提前 10 分钟，网络占约 3.5%", "3 + (4.16 − 3) × 3.5%", "约 3.04 MW", "只采用网络建议变化量的一小部分。"),
        (SECOND, "提前 4 小时，网络占 100%", "3 + (4.16 − 3) × 100%", "约 4.16 MW", "采用网络建议的全部变化量。"),
    ):
        slide.card(x, 3.28, HALF, 3.32, title)
        slide.box(x+.25, 4.12, HALF-.50, .43, formula, size=17, color=AXIS)
        slide.box(x+.25, 4.78, HALF-.50, .68, value, size=29, bold=True, color=PURPLE)
        slide.box(x+.25, 5.78, HALF-.50, .35, why, size=14, color=AXIS)
    caption(slide, "假设两个时点都采用一半上调空间。参考上限每 30 天随重训更新，无法直接反映某一时刻的限电指令。")


# W50《超短期树模型与联合网络对照》六组验证快照。D 为 V7 原配置复跑。
TREE_RESULTS = (
    ("A", "LightGBM", 74.608, 136, 3.176),
    ("B", "CatBoost", 74.293, 137, 3.280),
    ("C", "LightGBM + 十机统计", 74.815, 139, 3.178),
    ("D", "V7 十机联合网络", 75.219, 139, 2.831),
    ("E", "V7 + LightGBM", 75.218, 139, 2.972),
    ("F", "V7 + LightGBM + CatBoost", 75.033, 137, 3.062),
)


def tree_comparison(slide):
    slide.card(LEFT, TOP, CONTENT, 4.94)
    for x, w, title in ((.90, 4.05, "预测方案"), (5.06, 1.74, "日均准确率"),
                        (6.95, 1.58, "达标天数"), (8.80, 3.50, "平均绝对误差（MW）")):
        slide.box(x, 1.81, w, .42, title, size=14, color=AXIS, bold=True,
                  align="ctr" if 5 < x < 8 else "l")
    for i, (group, name, accuracy, days, mae) in enumerate(TREE_RESULTS):
        y = 2.32 + i * .68
        color = {"D": PURPLE, "E": TEAL}.get(group, INK)
        if group in ("D", "E"):
            slide.box(.78, y, 11.76, .66, fill="#F6EFF8" if group == "D" else "#F0FDFA")
        slide.box(.80, y, 11.72, .01, fill=GRID)
        slide.box(.94, y, .37, .66, group, color=color, bold=True)
        slide.box(1.42, y, 3.64, .66, name, size=14, bold=group in ("D", "E"), color=color)
        for x, w, value in ((5.06, 1.74, f"{accuracy:.3f}%"), (6.95, 1.58, str(days))):
            slide.box(x, y, w, .66, value, size=15, bold=group in ("D", "E"), color=color, align="ctr")
        slide.box(8.82, y+.25, mae * .77, .16, fill=color if group in ("D", "E") else MUTED)
        slide.box(11.42, y, .92, .66, f"{mae:.3f}", size=14, color=color, bold=True, align="r")
    caption(slide, "对比 A 和 C，加入十机历史特征的均值与标准差后，LightGBM 的日均准确率提高 0.208 个百分点，多达标 3 天。")


DOWNSCALING_IMAGE = SHORT_OUTPUT.with_name("风场局地降尺度示意图.png")


def rolling_plan(slide):
    slide.card(LEFT, TOP, 4.47, 4.94, "三类功率预测模型优化")
    for i, (task, horizon, action) in enumerate((
        ("超短期", "10–240 分钟", "按提前量调整树模型与网络的权重"),
        ("日前", "次日 24 小时", "分析风速预报偏差，改进逐时功率预测"),
        ("中期", "未来 7 天", "重点检查第 4 日误差，优化多日预测"),
    )):
        y = 2.52 + i * 1.33
        if i:
            slide.box(.92, y-.20, 3.90, .012, fill=GRID)
        slide.box(.94, y, 1.35, .42, task, size=17, color=PURPLE, bold=True)
        slide.box(2.28, y, 2.52, .42, horizon, size=13, color=GRAY, align="r")
        slide.box(.94, y+.50, 3.99, .45, action, size=13, color=AXIS)
    slide.card(5.33, TOP, 7.36, 4.94, "天气预报的生成式局地降尺度调研")
    slide.png("ppt/media/flow-matching.png", DOWNSCALING_IMAGE.read_bytes(),
              5.60, 2.38, 6.82, 6.82 * 638 / 1412, "通过流匹配从粗分辨率风场生成精细分辨率风场的示意图")
    slide.box(5.67, 5.66, 6.73, .65, "调研流匹配方法，梳理所需的风场数据和验证方法。", size=14, color=AXIS, align="ctr")
    caption(slide, "验证重点是局地风速、风向与现场观测的吻合程度，以及更精细的天气输入能否降低功率预测误差。")


SHORT_PAGES = (rolling_results, datasets, storage_performance, issuance, rolling_case, lead_effect, rolling_flow, worked_example, progress, tree_comparison, rolling_plan)
SHORT_NOTES = (
    (
        "先汇报结果。广西十台风机未来四小时的滚动预测，在验证集上的日均准确率达到 75.22%。一百六十一个完整日里，有一百三十九天达标，比一直沿用最近实测功率多了七十三天。\n"
        "先看这项提升对应的功率误差，再用九点五十起报的例子讲清楚，十台风机怎样共享现场观测、结合天气预报。最后比较六组方案，说明为什么本周保留 V7。",
        (("这次预测的对象是什么？", "先算每台风机在目标时刻的有功功率，再把十台相加，单位是兆瓦。"),
         ("四小时是预测的时间长度吗？", "是。每轮都给出接下来四小时内多个时点的功率，最后一个值对应四小时后。"),
         ("十机实测 SCADA 记录什么？", "风机监控与数据采集系统每十分钟记录机组有功功率和机舱风速。历史观测描述当前状态，目标时刻的实测功率用于核对预测。"),
         ("美国 GFS 提供什么？", "美国全球数值天气预报系统提供百米高度的风速和风向。V7 取起报时已发布的预报，判断未来四小时风况。"),
         ("欧洲 IFS ENS 有什么特点？", "欧洲中期天气预报中心的集合预报给出多种可能的天气变化。V7 用集合均值看风速水平，用标准差看成员分歧，还参考周边九个格点的风场。"),
         ("美国 GEFS 与 GFS 有什么区别？", "GEFS 是美国全球集合预报系统，提供多个预报成员。库中保留风速均值、标准差和分位数，便于比较可能的风速范围。"),
         ("欧洲 IFS 12Z 是什么？", "欧洲综合预报系统的确定性数值预报，给出一套风场演变结果。12Z 指世界时十二点起报，对应北京时间二十点。"),
         ("欧洲 AIFS Single 12Z 是什么？", "欧洲中期天气预报中心的人工智能天气模型在同一时次给出一套预报，可与 IFS 的风场对比。GEFS、IFS 12Z 和 AIFS Single 12Z 已入库，当前 V7 使用 SCADA、GFS 和 IFS ENS。")),
    ),
    (
        "图上灰色是持续法，紫色是十机联合网络 V7。持续法的做法很简单，假如起报前最后一次看到的十机总功率是九兆瓦，它就把未来四小时的每个点都报成九兆瓦。两种方法使用同一批日期比较。\n"
        "先看第一行。持续法的日均准确率是 61.56%，V7 是 75.22%。按未取整的分数计算，提升了 13.655 个百分点。这里的滚动预测会对同一目标时刻反复更新。例如上午十点的功率，从六点到九点五十每十分钟预测一次，一共有二十四个值。我们先取这二十四个预测的平均值，再与十点的实测对照，按天计算准确率。\n"
        "第二行看有多少天达到百分之六十五。两种方法分别有六十六天和一百三十九天达标。具体到日期，七十五天由未达标变成达标，两天反过来，净增七十三天。\n"
        "第三行看实际差了多少兆瓦。把每个有效时点的预测和实测相减，取绝对值再求平均，误差从 3.772 兆瓦降到 2.831 兆瓦。下面看这些预测用到了哪些现场观测和天气预报。",
        (("75.22% 是提前四小时的准确率吗？", "只看提前四小时这一轮，准确率是 64.82%。75.22% 衡量同一目标经过多轮更新后的整体表现。"),
         ("为什么验证期有 182 天，只比较 161 天？", "按天评分要求双方预测与实测完整，满足条件的有 161 天。平均绝对误差则使用全部 25,212 个共同有效时点。这些均为十机研究代理结果。")),
    ),
    (
        "先看紫色的前三行。三类输入的研究窗口从 2023 年 12 月 11 日到 2026 年 4 月 19 日。要回答十点能发多少电，我们需要知道两件事，风机现在发多少电，以及接下来风会怎么变。第一件事由风机监控系统记录，第二件事要看美国和欧洲的天气预报。\n"
        "第一行是十台风机每十分钟的记录。我们保留每台机组自己的有功功率和机舱风速。功率告诉我们机组当前发了多少电，机舱风速可以和同期预报对照，看看现场的风比预报更强还是更弱。目标时刻的实测功率要等预测结束后才能用于评分。\n"
        "数据库里有功功率字段是 grid_active_power_kw，机舱风速是 nacelle_wind_speed_ms。第二行是美国全球预报系统 GFS。读取百米风的 U、V 分量，换算风速和风向，用 public_at 核实当时是否已经发布。第三行是欧洲集合预报 IFS ENS。读取 u_mean、v_mean、speed_mean、speed_std，分别对应平均风矢量的两个分量、成员风速均值和标准差。再看周围九个格点，就可以判断强风是否出现在场站附近。\n"
        "灰色三行是对照资料。美国集合预报有三十一个成员，另取风速的第十和第九十百分位数。欧洲两套世界时十二点起报的预报读取九格风矢量，可用历史更短，IFS 从 2025 年 7 月 21 日开始，AIFS Single 从 10 月 20 日开始。有些更早的文件已经下载，但还没完整入库，所以图上只标已入库的研究时段。这些都没有进入本次 V7 的预测。下面以第一行的十机实测为例，看看这些数据如何存储和读取。",
        (("为什么天气预报是逐小时的，模型却能每十分钟更新？", "风机每十分钟提供新观测。GFS 按目标所在小时取值，欧洲集合预报在同一批次内按时效插值。更新预测不要求每十分钟都有新天气预报。"),
         ("数据是否已经齐全？", "验证窗口有 182 天，两种超短期方案共同完整的有 161 天。正式评分还需要完整的十五分钟场站参考功率、当月装机容量和实际报送记录。")),
    ),
    (
        "上一页第一行是十机实测，这一页用它来比较压缩前后的存储占用和读取耗时。我们从项目库只读提取了十台机组八百六十一天的十分钟数据，保留网侧有功功率、机舱风速和故障、维护、发电三项时长。去掉五个字段都为空的时点后，共有一百二十一万多条记录。\n"
        "在独立的 TimescaleDB 实例里，我们把相同数据装入两张表。两张表都按三十天分块，一张保持行存，另一张按机组分组、按时间排序后压缩为列存。左边是包含索引的表占用，从 142.91 MiB 降到 23.92 MiB，节省 83.3%。逐行按机组和时间对齐，五个字段没有差异。\n"
        "右边把读数据分成两种任务。第一种只关心每台风机的平均功率，数据库只需处理机组编号和功率，最后返回十个结果。中位耗时由 115.2 毫秒降到 13.3 毫秒。第二种要把所有记录的五个字段逐行读出，耗时从 235.2 毫秒变成 238.3 毫秒，略有增加。不能把第一种查询的提速直接套到训练数据加载上。\n"
        "图里是隔离样本。项目库也已启用压缩，十一张表合计节省 82.4%。实际读取八百六十一天的五字段数据，含建连和矩阵装配的中位耗时从 1.821 秒变为 1.925 秒，慢约 5.7%。所以这次主要收益是节省空间。接下来把时间定在九点五十，看模型当时能读到什么。",
        (("实测包含把数据送到模型的时间吗？", "只计数据库查询和服务端二进制输出，不含网络传输、客户端构造数组和训练。每种查询先预热两次，再交替执行十次，报告中位数。"),
         ("这个压缩比例适用于整个数据库吗？", "这里只测了十机 SCADA 五字段样本，分块、索引和数据分布都会影响结果。项目库的 82.4% 只覆盖本次迁移的十一张表，不能外推到整个数据库。")),
    ),
    (
        "先固定起报时刻，也就是我们交出这轮预测的时间。九点五十起报时，为了保证数据已经采完，我们只能看到九点四十及更早的机组记录。天气也有同样的限制，标着更早时间却还没有发布的那批预报不能用。\n"
        "从九点五十往后，第一格是十点，第二格是十点十分，依次排到十三点五十。一共四小时，每小时六格，所以一台风机要给出二十四个数。十台机组分别算完，再把同一时刻的十个数相加，就得到一条有二十四个点的总功率曲线。\n"
        "十分钟后，新观测到了，我们再报一条从十点十分开始的曲线。两条曲线大部分时间重叠。比如十点十分这个目标，九点五十已经报过一次，十点又报了一次。两次看到的信息不同，给出的数也可以不同。\n"
        "下面看一次九点五十分起报的实例。请留意在功率持续下降时，沿用原值和更新预测的差距有多大。",
        (("为什么起报时刻和最新实测差十分钟？", "本项目保留一个完整采样间隔，避免把还没有采完的数据当作已知观测。"),
         ("每十分钟都训练一次吗？", "每十分钟用新输入重新预测，模型参数每三十天用扩展后的历史数据重训。")),
    ),
    (
        "这次选的是三月十日九点五十起报的一个表现较好的例子。每条曲线都对应同一轮预测的二十四个时点。灰色虚线把九点四十实测的九点一一兆瓦沿用四小时，紫色是滚动模型，绿色是事后取得的十机实测。\n"
        "从十点到十点四十，实测仍在八到十兆瓦附近。模型已经开始下调，下降报得偏早。接着十分钟内实测从八点六零降到三点九一兆瓦，模型又没能跟上这一下降速度。到十一点，模型报四点九四兆瓦，实测三点零零兆瓦。最后一个时点，预测是零点七零兆瓦，实测是零点六三兆瓦。\n"
        "把二十四个点的误差逐个取绝对值再平均，持续法是五点八四兆瓦，V7 是零点六一兆瓦。这轮展示的是模型能跟上下降趋势时的表现。同一时间起报的完整样本中，V7 的误差中位数为一点七五兆瓦。下一页回到全部验证日期。",
        (("这个例子是怎么选的？", "固定九点五十起报，两种方法和十台实测均完整的有 171 批。首尾功率相差至少 4 MW 的有 91 批，其中 79 批 V7 优于持续法。图中选取这 91 批里 V7 误差最小的一批。"),
         ("有没有严重漏报？", "有。2025 年 10 月 20 日同一时刻起报，10:00 实测 0.17 MW，V7 报 16.81 MW，整轮平均绝对误差 13.13 MW，在 171 批中排第 3 高。起报时只看到 09:40 的 16.83 MW，骤降原因还要核查现场记录。")),
    ),
    (
        "刚才只看了一次起报。现在用整个验证窗口，把不同提前量分开比较。读这张图时，先把手指放到最左端。这里对每个目标只取提前十分钟的那一次预测，按天评分后再跨日平均。往右移动到两小时，就只看提前两小时的预测。\n"
        "灰线是持续法。每次起报时把最近一次实测一直沿用到未来。紫线是最后选用的滚动模型。提前十分钟时，灰线已有 85.31%，紫线是 85.37%，两条线几乎重合。两小时后，灰线降到 56.37%，紫线仍有 70.49%。四小时后，差距扩大到 28.86 个百分点。\n"
        "这个结果提示我们，最近的实测是很有用的起点，但不能让它主导四小时后的预测。越往后，越需要知道风会怎么变。下一页就看模型怎样把眼前的状态和未来的风况放在一起。",
        (NOTES[6][1][0], ("两个端点是不是同一批日期？", "十分钟有 162 个共同完整日，四小时有 161 个。每个提前量内两种方法严格配对，端点之间的比较用于描述趋势。")),
    ),
    (
        "先看上排，十台风机都经过同一套编码器。以 F01 为例，输入包括八个历史时刻的功率和有效标记、四个历史时刻的机舱风速、最近测风与两套预报的差值，以及表示起报时刻的正弦和余弦。两层全连接网络提取六十四维特征，再加上代表机组编号的可学习向量。十台风机各有一个向量。\n"
        "看上方的绿色支路。对十个向量的第一维求平均，接着对第二维求平均，一直算到第六十四维。把得到的平均向量做一次线性变换，生成一份共享特征，送回每台机组。大家收到的共享信息相同，各自的原始向量仍然保留。\n"
        "回到紫色直连路径。第一个加号把机组编号嵌入加到单机编码上，第二个加号把共享特征加回来。再沿蓝色路径看最后一个加号。九点五十起报，F01 要预测十点。把十点对应的预报通过线性层映射到六十四维，再加上提前十分钟的编码。现在把紫色的 F01 特征、绿色的共享特征和这份天气特征逐维相加，得到 F01 在十点的状态。换成 F02，只需换掉单机特征。换成十一点，天气和提前量编码随之改变。\n"
        "最后，预测层经过归一化、两层全连接和双曲正切函数，给出负一到正一之间的调整比例。十台机组和二十四个时点可以一次并行算完。下一页把这个比例换算成实际功率。",
        (("十机平均会抹掉单台风机的差异吗？", "紫色直连保留了单机特征。即使十台机组共享同一份风场信息，机组自己的历史、编号和最近出力也会影响输出。"),
         ("这是图神经网络吗？", "V7 按机组维度做均值汇总，没有按距离或风向为邻机分配权重。训练时同时考虑单机误差和总功率误差。")),
    ),
    (
        "先说明五点三一七兆瓦从哪里来。每次训练前，我们把每台风机在本次训练窗口内的有效实测功率单独拿出来，取其中的最大值。F01 首次训练时的最大值是 5316.73 千瓦，换算后约为 5.317 兆瓦。其他九台各算各的。每隔三十天重训一次，历史窗口向前扩展，上限也重新计算。起报时不读取未来实测。\n"
        "这个数只告诉我们 F01 在过去发到过多大功率。它既不是铭牌上的额定功率，也不代表未来那个时刻一定能发这么多电。比如临时限电到两兆瓦，历史最大值不会跟着变。当前模型没有用实时调度指令直接计算动态上限。\n"
        "接着看算例。假设最近实测是三兆瓦，网络建议使用一半上调空间。先从参考上限减去三，得到约 2.317 兆瓦。取其中一半加回三，网络建议值约为 4.16 兆瓦。这里的百分之五十作用在剩余空间上。若建议下调一半，下调空间是当前的三兆瓦，建议值就变成一点五兆瓦。\n"
        "为了单独看融合权重，假设两个时点收到相同的上调建议。提前十分钟只采纳建议增量的约百分之三点五，得到约 3.04 兆瓦。提前四小时采纳全部增量，得到约 4.16 兆瓦。实际预测时，每个提前量都有自己的调整比例。",
        (("起报时已经知道未来的可用功率吗？", "不知道。训练期最大值只提供历史参照。风况、限电和停机会改变实际可用功率，不能把历史最大值当成实时可用上限。"),
         ("哪些数字来自真实数据？", "F01 的历史最大功率和两个提前量的融合权重来自 V7。三兆瓦和上调一半是教学假设，两个计算结果也不是某轮真实预测。")),
    ),
    (
        NOTES[7][0] + "与持续法相比，V7 净增 73 个达标日。V8 加入美国预报九点风场反而少达标两天。下面固定天气输入，单独比较树模型和联合网络。",
        NOTES[7][1],
    ),
    (
        "前面从持续法走到 V7，模型、天气输入和训练方式都变过，直接比较早期和现在的分数，很难分清树模型的作用。这次我们把十台风机的历史观测、天气信息、每三十天重训一次的安排和分提前量的持续法权重都固定下来。表中六组只比较同一批一百六十一天。\n"
        "先看前三行。A 和 B 分别用两种树模型。每行训练样本对应一台机组和一个提前量，输入包括这台机组的历史状态、编号、起报时间和目标时刻的天气。C 在 A 的基础上增加了十台机组历史特征的均值和标准差，让模型知道全场的整体水平，以及机组之间差异有多大。只增加这两类统计量，准确率提高 0.208 个百分点，新增三天达标，没有一天从达标变成未达标。\n"
        "紫色的 D 是重新训练的 V7，逐点预测与原版一致。E 对同一台机组、同一轮起报、同一目标时刻的 A 和 D 预测各取一半，F 再加入 B，三者各占三分之一。权重在看验证结果前已经固定。\n"
        "重点看 D 和 E。按每个目标的二十四次预测均值评分，二者的准确率只差约 0.002 个百分点，达标天数相同。再看右侧的误差条，越短越好。V7 平均偏离实测 2.831 兆瓦，融合后多了 0.141 兆瓦。不过，把同一批日期按提前量分别评分，融合方案在二十四个提前量上都高于 V7。因此本周先保留 V7，下周再按提前量研究两套模型怎样配合。",
        (("如何判断十机统计特征是否有效？", "C 与 A 按同日配对，七天为一块重采样两千次，准确率增幅的 95% 区间为 0.047 至 0.371 个百分点。两者的平均绝对误差很接近。"),
         ("可以据此断定神经网络普遍更好吗？", "只能比较这六套方案。树模型按场站评分分母加权拟合单机功率，V7 还联合优化十机总功率，训练目标和缺测处理都有区别。")),
    ),
    (
        "本周超短期预测保留 V7。下周一方面继续优化三个预测任务，另一方面调研生成式局地降尺度，看看天气预报能否更好地描述风场附近的风况。\n"
        "先看左边。超短期继续比较 V7 与 LightGBM，按提前量分别估计两种模型的权重，检验平均功率误差能否降低。日前关注次日二十四小时，把风速预报和现场观测按小时对齐，找出风速偏差对功率影响最大的时段。中期覆盖未来七天，重点看第四日，从第七十三到第九十六小时，检查低估集中在哪些风况。三类任务分别用自己的基线和验证窗口比较。\n"
        "再看右图。左边一个大格点覆盖的区域内，局地风况可能并不均匀。我们想调研能否用粗网格预报作条件，通过流匹配生成多种可能的精细风场。图中右边的颜色只表示空间变化的示意，不能当作现场实测或已有实验结果。\n"
        "调研先明确训练需要哪些配对数据，现场测风能验证哪些位置，再设计与普通插值的对照。最终要分别检查局地风速、风向误差，以及把这些天气信息送入功率模型之后，预测误差是否真的降低。",
        (("流匹配和普通插值有什么区别？", "插值按邻近格点估算数值。拟调研的生成式方案希望从样本中学习粗网格条件下可能出现的细尺度结构，同一份粗网格预报可以对应多种候选风场。"),
         ("十台风机的机舱测风能验证整张图吗？", "机舱测风可以用来比较机组位置附近的风况，无法覆盖所有格点。需要继续核查高分辨率参考数据的覆盖范围、观测高度与时间对齐情况。")),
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
    compact = sum(map(len, lines)) > 690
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


def build_report(originals, font, *, ultra_short=False):
    if ultra_short:
        pages, frames, notes = SHORT_PAGES, SHORT_FRAMES, SHORT_NOTES
        sections, boundaries, title = SHORT_SECTIONS, (7, 9), SHORT_TITLE
    else:
        pages, frames, notes = PAGES, FRAMES, NOTES
        sections, boundaries, title = SECTIONS, (5, 12), REPORT_TITLE
    parts = package_shell(originals, len(pages) + 1, f"广西十机风电功率预测{title}", "孙华海")
    first = Slide(ET.fromstring(originals["ppt/slides/slide1.xml"]), font,
                  ET.fromstring(originals["ppt/slides/_rels/slide1.xml.rels"]))
    if ultra_short:
        cover(first, title_text=title, subtitle_text="验证集日均准确率 75.22%   ·   139 / 161 天达标")
    else:
        cover(first)
    save_page(parts, originals, first, 1, *notes[0])
    if len(notes) != len(pages) + 1:
        raise ValueError("汇报页数与讲稿不一致")
    for page, draw in enumerate(pages, 2):
        slide = new_body(originals, page, font, example=False)
        section = sum(page > end for end in boundaries)
        body_frame(slide, page, section, *frames[page], sections=sections)
        draw(slide)
        save_page(parts, originals, slide, page, *notes[page - 1])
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
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ultra-short", action="store_true", help="生成超短期专题主讲版")
    parser.add_argument("--refresh-template", action="store_true", help="同步重建项目模板内页")
    args = parser.parse_args()
    args.output = args.output or (SHORT_OUTPUT if args.ultra_short else OUTPUT)
    if args.output.resolve() == TEMPLATE.resolve():
        parser.error("--output 必须与项目模板路径不同")
    with ZipFile(TEMPLATE) as template:
        originals = {name: template.read(name) for name in template.namelist()}
    font = configure_fonts()
    if args.refresh_template:
        originals = build_template(originals, font)
    report = build_report(originals, font, ultra_short=args.ultra_short)
    if args.refresh_template:
        write_package(TEMPLATE, originals)
        print(TEMPLATE)
    write_package(args.output, report)
    print(args.output)


if __name__ == "__main__":
    main()

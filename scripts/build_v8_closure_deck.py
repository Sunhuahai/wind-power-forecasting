"""Build the W50 progress report with: uv run python scripts/build_v8_closure_deck.py.

Evidence is frozen to the ca7230b research record, §§1–13. Figures use only the
published aggregates and the versioned alpha configuration. No database or run
directory is needed. The W49 cover and body chrome come from the skill template.
"""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import argparse
import json
import warnings

import matplotlib as mpl

mpl.use("Agg")

from matplotlib import font_manager as fm
from matplotlib import pyplot as plt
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

PURPLE = "#660874"
DEEP = "#431259"
LAVENDER = "#F4ECF7"
TEAL = "#0E7C7B"
GRAY = "#64748B"
AMBER = "#D97706"
RED = "#C0392B"
GRID = "#CBD5E1"
AXIS = "#475569"
INK = "#2E1935"
WHITE = "#FFFFFF"
PALE_TEAL = "#E9F5F2"
PALE_RED = "#FBEFEC"

SECTIONS = (
    "一、问题建模与理论框架",
    "二、三类预测算法与演进",
    "三、反证消融与工程收官",
)

# §13.3 gives each generation's own score. Use the separately reported matched
# comparison for cumulative gains, especially when the D+1 coverage changes.
US = [61.564, 68.280, 71.124, 72.514, 73.830, 73.830, 75.050, 75.219, 75.219]
D1 = [53.975, 55.656, 55.984, 55.984, 55.984, 58.980, 59.557, 59.557, 59.557]
D4 = [51.675, 53.042, 53.137, 53.137, 53.137, 56.358, 56.835, 56.835, 56.835]

FONT_PREFERENCES = (
    "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC",
    "Microsoft YaHei", "WenQuanYi Micro Hei", "SimHei",
    "Noto Sans SC", "Heiti SC", "Hiragino Sans GB", "Arial Unicode MS",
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
for prefix in ("p", "a", "r", "cp", "dc"):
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
    for name, xy, values in (
        ("a:off", ("x", "y"), (x, y)),
        ("a:ext", ("cx", "cy"), (width, height)),
    ):
        for key, value in zip(xy, values, strict=True):
            transform.find(name, NS).set(key, str(round(value * EMU)))


def transform(parent, x, y, width, height, name="a:xfrm"):
    t = add(parent, name)
    add(t, "a:off")
    add(t, "a:ext")
    set_position(t, x, y, width, height)
    return t


def explicit_text(body, lines, font, size, color, bold=False, align="l"):
    for child in list(body):
        if child.tag == tag("a:p"):
            body.remove(child)
    for line in lines.split("\n"):
        paragraph = add(body, "a:p")
        props = add(paragraph, "a:pPr", algn=align)
        add(props, "a:buNone")
        run = add(paragraph, "a:r")
        style = add(run, "a:rPr", lang="zh-CN", sz=round(size * 100), b=int(bold))
        solid(style, color)
        for script in ("a:latin", "a:ea", "a:cs"):
            add(style, script, typeface=font)
        add(run, "a:t").text = line


def picture_path(fig, directory, name):
    path = directory / f"{name}.png"
    # Axes are placed in figure fractions and the exact inch size is retained.
    # Cropping to a tight bounding box would change the 1:1 placement scale.
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r"Glyph .* missing from font")
        fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def configure_fonts():
    installed = {face.name for face in fm.fontManager.ttflist}
    for family in FONT_PREFERENCES:
        if family in installed:
            mpl.rcParams.update({
                "font.family": [family, "DejaVu Sans"],
                "axes.unicode_minus": False,
                "font.size": 11,
                "text.color": INK,
                "axes.labelcolor": AXIS,
                "xtick.color": AXIS,
                "ytick.color": AXIS,
                "axes.titleweight": "bold",
                "axes.titlesize": 15,
                "axes.titlepad": 10,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.edgecolor": AXIS,
                "axes.linewidth": 0.85,
                "axes.axisbelow": True,
                "grid.color": GRID,
                "grid.linestyle": "--",
                "grid.alpha": 0.35,
                "grid.linewidth": 0.85,
            })
            return family
    raise RuntimeError("缺少可用中文字体。请安装 Noto Sans CJK SC 后重试。")


def panel(ax, title, grid="y"):
    ax.set_title(title, loc="left", color=DEEP)
    ax.tick_params(length=3, pad=4)
    ax.grid(axis=grid)


def point_label(ax, x, y, value, color=INK, offset=(0, 7), size=10, align="center"):
    ax.annotate(
        value, (x, y), xytext=offset, textcoords="offset points", ha=align,
        va="bottom" if offset[1] >= 0 else "top", color=color, fontsize=size,
        fontweight="bold",
    )


def chart_geometry(width, height):
    fig = plt.figure(figsize=(width, height))
    periods = fig.add_axes((.065, .15, .385, .68))
    panel(periods, "A   三个时间窗（日历天）", "x")
    days = [678, 182, 183]
    labels = ["训练", "验证选型", "封存测试"]
    dates = ["2023-12-11 – 2025-10-18", "2025-10-20 – 2026-04-19", "2026-04-20 – 2026-10-19"]
    for y, day, label, date, color in zip(
        (2, 1, 0), days, labels, dates, (GRAY, PURPLE, AMBER), strict=True,
    ):
        periods.barh(y + .16, day, height=.27, color=color)
        periods.text(day + 14, y + .16, str(day), va="center", color=color, weight="bold")
        periods.text(5, y - .15, date, va="top", fontsize=10, color=AXIS)
    periods.set(yticks=[2, 1, 0], yticklabels=labels, xlim=(0, 770), ylim=(-.45, 2.55))
    periods.set_xticks([0, 200, 400, 600])
    periods.text(0, -.177, "10 台   8 × 5.27 MW + 2 × 5.0 MW = 52.16 MW",
                 transform=periods.transAxes, fontsize=11, weight="bold", color=DEEP)

    weight = fig.add_axes((.56, .15, .405, .68))
    panel(weight, "B   低出力误差的相对权重")
    x = np.linspace(0, 1, 501)
    weight.axvspan(0, 20, color=LAVENDER, zorder=0)
    weight.plot(100 * x, 1 / np.maximum(x, .2) ** 2, color=PURPLE, lw=2.5)
    weight.scatter([20, 100], [25, 1], color=[PURPLE, GRAY], zorder=3)
    point_label(weight, 20, 25, "25 倍", PURPLE, (6, 5), 13, "left")
    point_label(weight, 100, 1, "1 倍", GRAY, (-4, 8), 11, "right")
    weight.text(10, 13, "低出力段\n<20%", color=DEEP, fontsize=11, ha="center")
    weight.set(xlim=(0, 104), ylim=(0, 29), xticks=range(0, 101, 20),
               yticks=[0, 5, 10, 15, 20, 25], xlabel="实测功率 / 容量（%）",
               ylabel="满发权重 = 1")
    return fig


def chart_evolution(width, height):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((.08, .14, .885, .74))
    panel(ax, "十机求和日均准确率（%）")
    for limit, color in ((65, GRAY), (60, AMBER)):
        ax.axhline(limit, color=color, lw=1, ls=(0, (5, 3)), alpha=.78)
        ax.text(8.58, limit + .35, f"{limit}% 日线", ha="right", color=color, fontsize=9)
    x = np.arange(9)
    for series, color, markers, label, offsets in (
        (US, PURPLE, [0, 1, 2, 3, 4, 6, 7], "超短期", [8, 8, 8, 8, 8, -16, 8]),
        (D1, TEAL, [0, 1, 2, 5, 6], "日前 D+1", [6, 7, 8, 9, 10]),
        (D4, GRAY, [0, 1, 2, 5, 6], "中期 D+4", [-7, -6, -6, -7, -8]),
    ):
        ax.plot(x, series, color=color, lw=2.35, marker="o", ms=4.5, label=label)
        for i, offset in zip(markers, offsets, strict=True):
            position = (-2, 13) if i == 0 and color == PURPLE else (0, offset)
            point_label(ax, i, series[i], f"{series[i]:.3f}", color, position, 9.5)
    ax.set(xlim=(-.34, 8.72), ylim=(48.4, 79.2), xticks=x,
           xticklabels=["基线", *(f"V{i}" for i in x[1:])], yticks=[50, 55, 60, 65, 70, 75])
    ax.legend(loc="upper left", frameon=False, ncols=3, fontsize=9.5,
              bbox_to_anchor=(.005, 1.008), columnspacing=1.3)
    return fig


def chart_ultra_short(width, height):
    fig = plt.figure(figsize=(width, height))
    steps = fig.add_axes((.057, .15, .4, .69))
    panel(steps, "A   V0 至 V7 的累计验证增益")
    for i, accuracy in enumerate(US[:8]):
        if i == 0:
            steps.scatter(i, accuracy, s=52, color=GRAY, zorder=4)
            point_label(steps, i, accuracy, "61.564%", GRAY, (1, -8), 10)
            continue
        previous = US[i - 1]
        steps.plot([i - .68, i - .32], [previous, previous], color=GRID, ls="--", lw=1.1)
        steps.bar(i, accuracy - previous, bottom=previous, width=.63,
                  color=PURPLE if i in (1, 4, 7) else TEAL, zorder=3)
        steps.hlines(accuracy, i - .315, i + .315, color=DEEP, linewidth=1.15, zorder=4)
        point_label(steps, i, accuracy, f"{accuracy - previous:+.3f}", DEEP,
                    (0, 8 if i != 6 else -26), 9)
    steps.text(7.38, 78.5, "75.219%  /  +13.655 pp", ha="right", color=PURPLE, fontsize=13, weight="bold")
    steps.set(xlim=(-.55, 7.55), ylim=(58.5, 81),
              xticks=range(8), xticklabels=[f"V{i}" for i in range(8)],
              ylabel="日均准确率（%）", yticks=[60, 65, 70, 75, 80])

    weights = fig.add_axes((.56, .49, .405, .35))
    panel(weights, "B   24 档冻结网络权重")
    alpha = json.loads(ALPHA_CONFIG.read_text())["product"]["lead_blend"]["frozen_alpha"]
    if len(alpha) != 24 or alpha[18:] != [1.0] * 6:
        raise ValueError("V7 冻结逐提前量融合权重与归档不一致")
    leads = np.arange(10, 241, 10)
    weights.axvspan(190, 240, color=LAVENDER, zorder=0)
    weights.plot(leads, alpha, color=PURPLE, marker="o", ms=3.3, lw=2)
    point_label(weights, 10, alpha[0], "0.035", PURPLE, (3, 20), 10, "left")
    point_label(weights, 217, 1, "190–240m = 1.0", PURPLE, (0, -15), 10)
    weights.set(xlim=(0, 245), ylim=(0, 1.13), yticks=[0, .5, 1],
                xticks=[10, 60, 120, 180, 240], xlabel="提前量（分钟）", ylabel="网络权重 α")
    weights.xaxis.set_label_coords(.54, -.26)

    inset = fig.add_axes((.56, .10, .405, .17))
    panel(inset, "中出力 Bias（MW）", "y")
    inset.title.set_fontsize(11.5)
    vals = [-4.495, -3.791, -3.017]
    inset.plot(range(3), vals, marker="o", color=TEAL, lw=1.65, ms=5)
    for i, val in enumerate(vals):
        point_label(inset, i, val, f"{val:.3f}", TEAL, (0, 4), 9)
    inset.set(xlim=(-.24, 2.35), ylim=(-4.85, -2.52), yticks=[-4.5, -3],
              xticks=range(3), xticklabels=["无锚定", "1.0 锚定", "1.5 锚定 + IFS 3×3 等"])
    inset.tick_params(axis="both", labelsize=9)
    return fig


def chart_day_ahead(width, height):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((.061, .16, .379, .66))
    panel(ax, "A   准确率与达标日")
    x = np.arange(5)
    values = [D1[i] for i in [0, 1, 2, 5, 6]]
    days = [52, 68, 68, 82, 85]
    ax.bar(x, np.array(values) - 50, bottom=50, width=.53,
           color=[GRAY, "#B396BE", "#AF82B9", "#895298", PURPLE], zorder=2)
    ax.set(xlim=(-.56, 4.55), ylim=(50, 66), xticks=x,
           xticklabels=["W49", "V1", "V2", "V5", "V6"],
           yticks=[50, 55, 60, 65], ylabel="准确率（%）")
    ax.axhline(60, ls="--", color=AMBER, lw=1)
    for i, value in enumerate(values):
        point_label(ax, i, value, f"{value:.3f}", WHITE if i >= 3 else DEEP,
                    (0, -8 if i >= 3 else 5), 9)
    secondary = ax.twinx()
    secondary.plot(x, days, color=TEAL, marker="o", lw=2, ms=5)
    secondary.spines["left"].set_visible(False)
    secondary.spines["bottom"].set_visible(False)
    secondary.set(ylim=(8, 99), yticks=[20, 40, 60, 80], ylabel="达标日（天）")
    secondary.tick_params(axis="y", colors=TEAL)
    secondary.yaxis.label.set_color(TEAL)
    for i, day in enumerate(days):
        point_label(secondary, i, day, f"{day}/{144 if i == 0 else 162}",
                    TEAL, (0, 7), 9)

    bands = fig.add_axes((.614, .16, .35, .66))
    panel(bands, "B   各版本分段误差（MW）", "x")
    bands.axvline(0, color=GRID, lw=1)
    # §§1–13 report the mid-band endpoints. The low-band endpoints are
    # transcribed from the two versioned runs' validation/fleet_sum metrics.
    errors = [(3.934, 3.989), (2.296, 2.008), (13.653, 11.236), (-11.411, -8.683)]
    for y, (old, new) in zip((3, 2, 1, 0), errors, strict=True):
        offset = .075 if y >= 2 else 0
        old_y, new_y = y + offset, y - offset
        bands.plot([old, new], [old_y, new_y], color=GRID, lw=3, zorder=2)
        bands.scatter(old, old_y, color=GRAY, marker="s", s=40, zorder=3)
        bands.scatter(new, new_y, color=AMBER if y == 3 else TEAL, s=40, zorder=4)
        point_label(bands, old, old_y, f"{old:.3f}", GRAY, (0, 8), 9)
        point_label(bands, new, new_y, f"{new:.3f}", AMBER if y == 3 else TEAL, (0, -8), 9)
    bands.set(xlim=(-14.6, 16.4), ylim=(-.5, 3.62), xticks=[-10, 0, 10],
              yticks=[3, 2, 1, 0], yticklabels=["低段 RMSE", "低段 Bias", "中段 RMSE", "中段 Bias"],
              xlabel="方形：W49   圆点：V6")
    return fig


def chart_midterm(width, height):
    fig = plt.figure(figsize=(width, height))
    labels = ["GFS 3×3", "IFS ENS 点统计", "IFS ENS 3×3", "GEFS 31 成员"]
    accuracy = ([.328, 2.996, .577, -.003], [.095, 3.220, .147, .330])
    pass_days = ([0, 14, 3, -3], [2, 10, 3, 5])
    for j, (data, title, xlim, xticks) in enumerate((
        (accuracy, "A   配对准确率增量（pp）", (-.32, 3.75), [0, 1, 2, 3]),
        (pass_days, "B   配对达标日变化（天）", (-5.4, 16.8), [-5, 0, 5, 10, 15]),
    )):
        ax = fig.add_axes((.13 if j == 0 else .60, .145, .345 if j == 0 else .36, .64))
        panel(ax, title, "x")
        ax.axvline(0, color=AXIS, lw=.85)
        ax.axhspan(-.43, .43, color=LAVENDER, zorder=0)
        for i, (series, default) in enumerate(zip(data, (PURPLE, TEAL), strict=True)):
            yy = np.arange(3, -1, -1) + (.15 if i == 0 else -.15)
            for k, (y, value) in enumerate(zip(yy, series, strict=True)):
                color = RED if value < 0 else default
                ax.barh(y, value, height=.25, color=color, alpha=1 if k == 3 else .86)
                if abs(value) < .01:
                    ax.scatter(value, y, color=color, s=14, zorder=4)
                amount = f"{value:+.3f}" if j == 0 else f"{value:+d}"
                left = value < -.01
                ax.annotate(amount, (value, y), xytext=(-6 if left else 6, 0),
                            textcoords="offset points", ha="right" if left else "left", va="center",
                            color=color, fontsize=10, weight="bold")
        ax.set(xlim=xlim, ylim=(-.55, 3.57), xticks=xticks, yticks=[3, 2, 1, 0],
               yticklabels=labels)
    fig.legend(handles=[
        mpl.patches.Patch(color=PURPLE, label="日前 D+1"),
        mpl.patches.Patch(color=TEAL, label="中期 D+4"),
        mpl.patches.Patch(color=RED, label="下降（本图为日前）"),
    ], loc="upper right", bbox_to_anchor=(.968, .995), frameon=False, ncols=3)
    return fig


def chart_independent(width, height):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((.13, .18, .55, .67))
    panel(ax, "V1 相对初始基线的准确率增量（pp）", "x")
    ax.axvline(0, color=AXIS, lw=1.15, ls=(0, (4, 3)))
    pairs = [
        ("日前 D+1", 3.337, 2.400, 4.294, "58.481% → 61.818%", "95/183"),
        ("超短期", 4.263, 2.366, 6.375, "66.268% → 70.531%", "117/183"),
        ("中期 D+4", 2.601, .996, 4.212, "54.192% → 56.793%", "119/183"),
    ]
    for y, (_, delta, low, high, move, days) in zip((2, 1, 0), pairs, strict=True):
        ax.errorbar(delta, y, xerr=[[delta - low], [high - delta]], fmt="o",
                    markersize=7, color=TEAL, elinewidth=2.1, capsize=5, zorder=3)
        ax.text(7.06, y + .11, f"+{delta:.3f}  [{low:+.3f}, {high:+.3f}]",
                color=DEEP, weight="bold", fontsize=13, va="center")
        ax.text(7.06, y - .18, f"{move}     共同完整日 {days}",
                color=AXIS, fontsize=10, va="center")
    ax.set(xlim=(-.33, 6.7), ylim=(-.49, 2.49), yticks=[2, 1, 0],
           yticklabels=[p[0] for p in pairs], xticks=range(7),
           xlabel="7 天日历块 Bootstrap 95% 置信区间")
    return fig


def chart_ablations(width, height):
    fig = plt.figure(figsize=(width, height))
    panels = (
        ("超短期", PURPLE, (-.105, .105), [
            (-.019, -.016, "v4_us_01a", (-.088, .15)),
            (-.012, -.287, "v7_us_02", (-.088, -.41)),
            (.028, -.089, "v5_us_01b", (.102, -.30)),
            (-.003, -.112, "v8_us_01", (.102, -.48)),
        ]),
        ("日前 D+1", TEAL, (-.13, .38), [
            (.264, -.255, "v7_d1_02", (.37, -.14)),
            (.148, -.879, "v7_d1_03", (.35, -.78)),
            (.152, -.277, "v8_d1_01", (.10, -.49)),
        ]),
    )
    for i, (title, color, xlim, cases) in enumerate(panels):
        ax = fig.add_axes((.12 + .45 * i, .23, .397, .61))
        panel(ax, title, "both")
        ax.fill_between([xlim[0], 0], 0, .38, color=PALE_TEAL, zorder=0)
        ax.axhline(0, color=AXIS, lw=.85, ls="--")
        ax.axvline(0, color=AXIS, lw=.85, ls="--")
        ax.text(xlim[0] + (xlim[1] - xlim[0]) * .04, .28, "双指标晋级区",
                fontsize=8.7, color=TEAL, weight="bold")
        for x, y, name, label_at in cases:
            ax.scatter(x, y, color=color, marker="o" if i == 0 else "D",
                       s=45, edgecolor=WHITE, lw=.6, zorder=3)
            ax.annotate(f"{name}\n{y:+.3f} pp", xy=(x, y), xytext=label_at,
                        fontsize=8.8, color=color, weight="bold",
                        ha="left" if label_at[0] < x else "right", va="center",
                        arrowprops={"arrowstyle": "-", "color": GRAY, "lw": .7},
                        linespacing=1.2)
        ax.set(xlim=xlim, ylim=(-1.02, .38), yticks=[-1, -.75, -.5, -.25, 0, .25])
        ax.xaxis.set_major_locator(MultipleLocator(.05 if i == 0 else .1))
        if i == 0:
            ax.set_ylabel("Δ 准确率（pp）")
        else:
            ax.tick_params(axis="y", labelleft=False)
    fig.text(.53, .065, "Δ 中出力 RMSE（MW）", ha="center", color=AXIS, fontsize=11)
    return fig


def chart_v8(width, height):
    fig = plt.figure(figsize=(width, height))
    data = [
        ("超短期 10–240m", (75.219, 75.107), "−0.112", (74.98, 75.32),
         [75.0, 75.1, 75.2, 75.3], "v8_us_01_gfs_spatial_3x3_rolling"),
        ("日前 D+1", (59.557, 59.279), "−0.277", (59.12, 59.75),
         [59.2, 59.4, 59.6], "v8_d1_01_pbl_shear_gust"),
    ]
    for i, (title, values, delta, limits, ticks, exp_id) in enumerate(data):
        ax = fig.add_axes((.19, .625 - .48 * i, .724, .225))
        panel(ax, title, "x")
        for y, value, color in zip((1, 0), values, (GRAY, RED), strict=True):
            ax.barh(y, value - limits[0], left=limits[0], color=color, height=.48)
            ax.annotate(f"{value:.3f}%", (value, y), xytext=(5, 0), textcoords="offset points",
                        ha="left", va="center", color=color, fontsize=10, weight="bold")
        ax.text(1, 1.19, f"{delta} pp", transform=ax.transAxes,
                ha="right", color=RED, fontsize=13, weight="bold")
        ax.set(xlim=limits, ylim=(-.52, 1.54), yticks=[1, 0], yticklabels=["对照", "V8"],
               xticks=ticks)
        ax.text(0, -.46, exp_id, transform=ax.transAxes, color=AXIS, fontsize=9)
    return fig


class Slide:
    """Edit a template slide tree and add native PowerPoint shapes and tables."""

    def __init__(self, root, font, relationships):
        self.root = root
        self.font = font
        self.tree = root.find("p:cSld/p:spTree", NS)
        self.relationships = relationships
        self.media = {}
        self.next_id = 3000

    def shape(self, shape_id):
        return next(s for s in self.tree.findall("p:sp", NS)
                    if s.find("p:nvSpPr/p:cNvPr", NS).get("id") == str(shape_id))

    def replace(self, shape_id, value, size, color, bold=False, align="l"):
        shape = self.shape(shape_id)
        props = shape.find("p:nvSpPr/p:cNvPr", NS)
        props.set("name", value.split("\n")[0])
        explicit_text(shape.find("p:txBody", NS), value, self.font, size, color, bold, align)
        return shape

    def _name(self, parent, label):
        add(parent, "p:cNvPr", id=self.next_id, name=label)
        self.next_id += 1

    def box(self, x, y, w, h, value="", *, size=15, color=INK, fill=None,
            bold=False, align="l", pad=0, geometry="rect"):
        shape = add(self.tree, "p:sp")
        nv = add(shape, "p:nvSpPr")
        self._name(nv, value.split("\n")[0] or "色块")
        add(nv, "p:cNvSpPr", txBox=int(fill is None))
        add(nv, "p:nvPr")
        props = add(shape, "p:spPr")
        transform(props, x, y, w, h)
        add(add(props, "a:prstGeom", prst=geometry), "a:avLst")
        if fill is None:
            add(props, "a:noFill")
        else:
            solid(props, fill)
        add(add(props, "a:ln"), "a:noFill")
        if value:
            body = add(shape, "p:txBody")
            add(body, "a:bodyPr", wrap="none", anchor="ctr",
                lIns=round(pad * EMU), rIns=0, tIns=0, bIns=0)
            add(body, "a:lstStyle")
            explicit_text(body, value, self.font, size, color, bold, align)
        return shape

    def chart(self, path, x, y, w, h, description):
        image_id = f"rIdChart{len(self.media) + 1}"
        filename = f"ppt/media/closure-{path.name}"
        self.media[filename] = path
        add(self.relationships, "rel:Relationship", Id=image_id,
            Type=f"{NS['r']}/image", Target=f"/{filename}")
        picture = add(self.tree, "p:pic")
        nv = add(picture, "p:nvPicPr")
        self._name(nv, description)
        nv.find("p:cNvPr", NS).set("descr", description)
        add(add(nv, "p:cNvPicPr"), "a:picLocks", noChangeAspect=1)
        add(nv, "p:nvPr")
        contents = add(picture, "p:blipFill")
        blip = add(contents, "a:blip")
        blip.set(tag("r:embed"), image_id)
        add(add(contents, "a:stretch"), "a:fillRect")
        props = add(picture, "p:spPr")
        transform(props, x, y, w, h)
        add(add(props, "a:prstGeom", prst="rect"), "a:avLst")

    def table(self, x, y, widths, row_heights, rows):
        graphic = add(self.tree, "p:graphicFrame")
        nv = add(graphic, "p:nvGraphicFramePr")
        self._name(nv, "V8 配对门禁状态")
        add(nv, "p:cNvGraphicFramePr")
        add(nv, "p:nvPr")
        transform(graphic, x, y, sum(widths), sum(row_heights), "p:xfrm")
        data = add(add(graphic, "a:graphic"), "a:graphicData",
                   uri="http://schemas.openxmlformats.org/drawingml/2006/table")
        table = add(data, "a:tbl")
        add(table, "a:tblPr")
        grid = add(table, "a:tblGrid")
        for width in widths:
            add(grid, "a:gridCol", w=round(width * EMU))
        for row_index, (row, height) in enumerate(zip(rows, row_heights, strict=True)):
            tr = add(table, "a:tr", h=round(height * EMU))
            for value in row:
                cell = add(tr, "a:tc")
                body = add(cell, "a:txBody")
                add(body, "a:bodyPr", wrap="none")
                add(body, "a:lstStyle")
                color = WHITE if row_index == 0 else RED if value == "未通过" else TEAL if value == "通过" else INK
                explicit_text(body, value, self.font, 11.8, color, row_index == 0 or value in ("通过", "未通过"))
                props = add(cell, "a:tcPr", marL=100000, marR=0, marT=0, marB=0, anchor="ctr")
                for edge in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
                    solid(add(props, edge, w=8500), WHITE)
                solid(props, PURPLE if row_index == 0 else LAVENDER if row_index % 2 else "FAF7FB")


def set_fill(shape, color):
    shape.find("p:spPr/a:solidFill/a:srgbClr", NS).set("val", color.lstrip("#"))


def cover(slide):
    slide.replace(4, "项目阶段汇报   ·   2026 W50", 12, WHITE, True, "ctr")
    title = slide.replace(5, f"广西十机风电功率预测：\n{REPORT_TITLE}", 35, WHITE, True)
    set_position(title.find("p:spPr/a:xfrm", NS), .82, 1.89, 7.05, 1.42)
    subtitle = slide.replace(6, "超短期、日前与中期三类预测的实证结果与方法总结", 17, "#F4ECF7")
    set_position(subtitle.find("p:spPr/a:xfrm", NS), .86, 3.35, 7.05, .40)
    slide.replace(8, "汇报人  孙华海", 15, "#F4ECF7")
    slide.replace(9, "2026 年 12 月", 12, "#F4ECF7")


def body_frame(slide, page, title, subtitle, takeaway_label, takeaway, source):
    preserved = {2, 3, 4, 13, *range(2002, 2009)}
    for shape in list(slide.tree)[2:]:
        props = next(shape.iter(tag("p:cNvPr")))
        if int(props.get("id")) not in preserved:
            slide.tree.remove(shape)

    nav = 0 if page <= 4 else 1 if page <= 9 else 2
    for index, name in enumerate(SECTIONS):
        active = index == nav
        tab = slide.replace(2004 + index, name, 15, WHITE if active else GRAY, True, "ctr")
        set_fill(tab, PURPLE if active else WHITE)
    rule, pointer = slide.shape(2007), slide.shape(2008)
    set_fill(rule, PURPLE)
    set_fill(pointer, PURPLE)
    off = pointer.find("p:spPr/a:xfrm/a:off", NS)
    off.set("x", str(2127250 + nav * 3892550))

    slide.replace(13, title, 30 if len(title) <= 26 else 27, INK, True)
    slide.replace(2, subtitle, 13.8, "#66536F")
    slide.replace(3, source, 9, GRAY)
    slide.replace(4, f"{page:02d}", 9.5, "#66536F", align="r")
    slide.replace(2002, takeaway_label, 13, PURPLE, True)
    slide.replace(2003, takeaway, 12.5, "#412F47")


def full_chart(slide, directory, name, draw, description):
    w, h = 11.98, 4.42
    file = picture_path(draw(w, h), directory, name)
    slide.chart(file, .68, 1.63, w, h, description)


def page_framework(slide):
    slide.box(.72, 1.64, 11.88, .56, fill=WHITE)
    slide.box(.91, 1.66, 11.43, .49,
              "GFS（美国国家海洋和大气管理局全球预报系统）    IFS ENS（欧洲中期天气预报中心集合预报）\n"
              "GEFS（美国全球集合预报系统）", size=11.2, color=AXIS)
    rows = (
        ("信息增量", "IFS ENS 51 成员、GEFS 31 成员\n3×3 空间梯度与机舱实时同化",
         "IFS ENS 点统计\n日前 +2.996 pp  /  D+4 +3.220 pp"),
        ("考核几何对齐", "广西反比主损失、场站 Smooth L1 锚定\n日前高风低发训练样本权重 ×0.25",
         "V3 加入 1.0 锚定\n超短期中段 Bias  −4.495 至 −3.791 MW"),
        ("小样本容量正则", "约 11 万参数 DayTransformer\n冻结 OOF / 逐提前量软融合，30 天扩展重训",
         "超短期 30 天扩展重训\nV2 单步 +0.199 pp［+0.051, +0.341］"),
    )
    for i, (name, detail, result) in enumerate(rows):
        y = 2.39 + i * 1.09
        fill = (PURPLE, DEEP, "#754184")[i]
        slide.box(.72, y, 2.12, .89, name, size=14.5, color=WHITE, fill=fill, bold=True, align="ctr")
        slide.box(2.94, y, 4.71, .89, detail, size=12.6, fill=LAVENDER, pad=.17)
        slide.box(7.76, y + .34, .24, .21, fill="#A975B4", geometry="rightArrow")
        slide.box(8.10, y, 4.47, .89, result, size=12, color=TEAL, fill=PALE_TEAL, pad=.18, bold=True)
    slide.box(.85, 5.70, 11.6, .22, "OOF 为训练内前向折的折外预测。右侧为各自验证配对，增益不可直接相加。",
              size=10.75, color=AXIS)


def page_causality(slide):
    columns = (
        (.71, 1.37, "任务"),
        (2.12, 4.58, "截止前已可用的输入"),
        (6.82, 2.18, "发布／起报"),
        (9.27, 3.29, "目标窗口与原生输出"),
    )
    for x, width, label in columns:
        slide.box(x, 1.71, width, .34, label, color=DEEP, size=12.7, bold=True, pad=.10)
    rows = (
        ("超短期", "10:20 SCADA（t−10m）\n四循环 GFS，public_at ≤ issue\nIFS ENS 起报后 9h 才可用",
         "04-15 10:30\n逐 10 分钟滚动", "04-15 10:40–14:30\n未来 10–240m，24 档"),
        ("日前 D+1", "GFS 18Z 主通道 / 12Z 前缀，36h 上下文\n04-13 00Z IFS ENS（D−2）\n目标时刻 48h 前 SCADA",
         "04-14 08:45\nD−1 截止", "04-15 00:00–23:50\n次日 144 点"),
        ("中期 D+4", "同批次 GFS 18Z / 12Z 上下文\n04-10 00Z IFS ENS 与 GEFS（D−5）\n目标时刻 120h 前 SCADA",
         "04-11 08:45\nD−4 截止", "04-15 00:00–23:50\n第 4 日，产品时效 73–96h"),
    )
    for i, (task, inputs, issue, target) in enumerate(rows):
        y = 2.18 + i * 1.11
        slide.box(.71, y, 1.37, .93, task, size=12.1, color=WHITE, fill=PURPLE, bold=True, align="ctr")
        slide.box(2.12, y, 4.58, .93, inputs, size=11.7, fill=LAVENDER, pad=.16)
        slide.box(6.82, y, 2.18, .93, issue, size=12.1, color=DEEP, fill="#E9D9EE",
                  bold=True, align="ctr")
        slide.box(9.04, y + .36, .19, .19, fill="#A975B4", geometry="rightArrow")
        slide.box(9.27, y, 3.29, .93, target, size=12.2, color=TEAL, fill=PALE_TEAL, pad=.14)
    slide.box(.82, 5.65, 11.72, .27,
              "图中日期为 2026 年。Z 为 UTC，业务时刻为北京时间。中期 73–96h 按产品提前日编号。",
              size=10.7, color=AXIS)


def page_evolution(slide, directory):
    width, height = 8.52, 4.38
    path = picture_path(chart_evolution(width, height), directory, "evolution")
    slide.chart(path, .68, 1.65, width, height, "超短期、日前、中期 D+4 的基线至 V8 验证轨迹")
    cards = (
        ("超短期 10–240m  ·  V7", "75.219%", "+13.655 pp   /   139/161 达标"),
        ("日前 D+1  ·  V6", "59.557%", "+6.341 pp   /   85/162 达标"),
        ("中期 D+4  ·  V6", "56.835%", "+5.160 pp   /   72/162 达标"),
    )
    for i, (label, value, detail) in enumerate(cards):
        y = 1.65 + i * 1.46
        slide.box(9.42, y, 3.19, 1.34, fill=LAVENDER)
        slide.box(9.42, y, .06, 1.34, fill=PURPLE)
        slide.box(9.60, y + .13, 2.85, .26, label, size=12, color=DEEP, bold=True)
        slide.box(9.60, y + .42, 2.86, .49, value, size=27, color=PURPLE, bold=True)
        slide.box(9.60, y + .99, 2.85, .23, detail, size=11.2, color=TEAL)


def page_ablations(slide, directory):
    width, height = 8.49, 4.37
    path = picture_path(chart_ablations(width, height), directory, "ablations")
    slide.chart(path, .68, 1.65, width, height, "分面象限散点图，横轴为中出力 RMSE 变化，纵轴为准确率变化")
    reasons = (
        ("冗余输入", "同源梯度、跨源交互与\n近层切变的净信息有限"),
        ("表达容量", "日前 d=96 扩容与图注意力\n未改善验证得分"),
        ("工况代理", "可用度硬解耦与高风低发\n代理误判可能抵消收益"),
        ("日线阈值", "局部点误差下降时，\n日均准确率仍可能下降"),
    )
    for i, (label, detail) in enumerate(reasons):
        y = 1.68 + i * 1.075
        slide.box(9.40, y, 3.20, .94, fill=LAVENDER if i % 2 == 0 else WHITE)
        slide.box(9.55, y + .09, 2.95, .24, label, size=12.6, bold=True, color=DEEP)
        slide.box(9.55, y + .38, 2.95, .46, detail, size=11.7, color=AXIS)


def page_v8(slide, directory):
    width, height = 6.32, 4.40
    path = picture_path(chart_v8(width, height), directory, "v8")
    slide.chart(path, .68, 1.64, width, height, "V8 两项零调参验证的配对准确率，分面局部刻度")
    slide.box(7.22, 1.72, 5.32, .29, "门禁状态与有效覆盖", size=15, color=DEEP, bold=True)
    slide.table(7.22, 2.13, [1.79, 1.68, 1.86], [.40] * 7, (
        ("验证项", "超短期 GFS 3×3", "日前切变与阵风"),
        ("共同完整日", "161/182", "162/182"),
        ("新增字段覆盖", "99.990%", "99.884%"),
        ("达标日", "139 → 137", "85 → 81"),
        ("整体 ΔRMSE", "−2.20 kW", "+97.63 kW"),
        ("精度门禁", "未通过", "未通过"),
        ("结构门禁", "通过", "未通过"),
    ))
    slide.box(7.31, 5.11, 5.19, .73,
              "覆盖分母分别为滚动目标位置、截止前 18Z 小时槽。\n差值采用未舍入值，横向条形为各任务局部刻度。",
              size=10.5, color=AXIS)


def page_closure(slide):
    cards = (
        ("方法论资产", "按发布边界增加信息\n按广西误差权重对齐目标\n用精度与偏置双门禁复核"),
        ("当前验证成绩", "超短期  75.219%\n日前 D+1  59.557%\n中期 D+4  56.835%"),
        ("工程可复现底座", "冻结配置与数据快照\n同样本报告与门禁收据\n关闭开关可逐字节复核"),
    )
    for i, (label, detail) in enumerate(cards):
        x = .71 + i * 4.02
        slide.box(x, 1.72, 3.81, 1.66, fill=LAVENDER)
        slide.box(x, 1.72, 3.81, .42, label, size=13.4, color=WHITE,
                  fill=PURPLE, bold=True, pad=.17)
        slide.box(x + .17, 2.25, 3.46, .95, detail, size=14, color=DEEP, bold=i == 1)
    slide.box(.72, 3.73, 11.8, .34, "下一阶段的物理突破", size=17, color=DEEP, bold=True)
    steps = (
        ("①  3–9 km 中尺度 NWP", "对照 0.25° 网格，验证局部风场"),
        ("②  真实限电／检修标记", "用调度记录校验可用度与误判"),
        ("③  新的未见时间窗", "预注册在线独立检验与评分"),
    )
    for i, (headline, detail) in enumerate(steps):
        x = .71 + i * 4.02
        slide.box(x, 4.23, 3.63, 1.36, fill=WHITE)
        slide.box(x + .15, 4.40, 3.32, .32, headline, size=13.8, color=PURPLE, bold=True)
        slide.box(x + .15, 4.90, 3.32, .31, detail, size=11.9, color=AXIS)
        if i < 2:
            slide.box(x + 3.70, 4.81, .24, .19, fill="#A975B4", geometry="rightArrow")


FRAMES = {
    2: (
        "数据底座与广西考核的误差几何",
        "实测功率是 SCADA（监控与数据采集系统）记录的实际有功功率。横轴按出力占容量比例表示。",
        "双重门禁",
        "按 max(P_true, 0.2C) 归一化，同时检查准确率、达标日、整体／中段均方根误差（RMSE）和负 Bias。",
        "研究台账 §1、§8、§13  /  原生 10 分钟广西研究代理  /  official_site_accuracy = null",
    ),
    3: (
        "V1–V8 统一框架：信息边界与目标对齐",
        "先增加截止前可用的信息，再约束场站偏置，最后用训练内证据控制模型与融合自由度。",
        "范围界定",
        "0.25 是日前训练工况的降权系数。三条主线由各自通过验证的配置和消融支持。",
        "研究台账 §3、§4、§6、§7、§10  /  验证选型期 2025-10-20 至 2026-04-19",
    ),
    4: (
        "三类预测任务的输入、输出与发布因果",
        "以 2026-04-15 为例。每次起报只读取在各自业务截止前可用的天气和历史观测。",
        "时标核验",
        "GFS 核对公开时标。IFS ENS 和 GEFS 用起报后 9 小时的保守可用规则，逐批历史公开时标不可核验。",
        "研究台账 §3、§4、§10–12  /  缺口保留掩码  /  容量、标准化、早停及融合校准在训练侧拟合",
    ),
    5: (
        "V1–V8 验证演进与最终 Champion",
        "2025-10-20 至 2026-04-19（182 天）  /  三类任务均采用原生 10 分钟广西研究代理准确率。",
        "比较口径",
        "折线为各版自身得分。右侧增量按初始基线同日配对，依次使用 161、144、162 个共同完整日。",
        "研究台账 §13.3  /  虚线为每日达标阈值  /  pp = 百分点",
    ),
    6: (
        "超短期：联合残差、实时同化与空间梯度",
        "24 个提前量对齐到同一目标后取均值。共同 161/182 个完整日，达标阈值 65%。",
        "验证终态",
        "达标 66 → 139/161。短档以上一时刻功率为主，长档逐步交给联合残差网络。",
        "研究台账 §7、§9、§11–13  /  权重来自 v7_us_01 的 frozen_alpha  /  Bias = 预测 − 实测",
    ),
    7: (
        "日前 D+1：轻量异构融合与双源空间上下文",
        "DayTransformer（0.6888）学习整日风场演变，LightGBM（0.3112）补充逐点映射。",
        "同样本复核",
        "共同 144 日增益 +6.341 pp。共同点低段 RMSE −0.023 MW，中段 RMSE −2.396 MW。",
        "研究台账 §4、§10、§11、§13.3  /  图中为各版本自身样本  /  低段端点来自两次验证 metrics.json",
    ),
    8: (
        "中期 D+4：多中心集合的边际价值",
        "每项增量相对于该阶段的上一配置。日前与 D+4 的各项局部对照均有 162/182 个共同完整日。",
        "GEFS 对照",
        "日前 −0.003 pp、少 3 天，D+4 +0.330 pp、多 5 天。D+4 增益的 95% CI 为 [+0.029, +0.661] pp。",
        "研究台账 §6、§10、§11  /  7 天日历块 Bootstrap  /  D+4 考核窗口为 73–96h",
    ),
    9: (
        "V1 独立测试集一次验收与防泄漏审计",
        "独立检验是先冻结方案，再用未参与选型的留出期一次评分。窗口 2026-04-20 至 2026-10-19（183 天）。",
        "验收结论",
        "三条配对区间的下限均高于零。测试集已永久封存，V2–V8 仅在验证集选型。",
        "研究台账 §4–5、§13  /  相同实测哈希、日期、风机与起报键  /  原生 10 分钟广西研究代理",
    ),
    10: (
        "反证图谱：四类未通过门禁的路线",
        "每点与当轮对照同样本配对。超短期 161/182 日，日前 162/182 日。左上角为双指标晋级区。",
        "双门禁判读",
        "左上角仍须核对过线日、整体误差、负 Bias、覆盖和耗时。图右解释为本场站的机制假设。",
        "研究台账 §8、§10、§12、§13.4  /  横轴刻度按任务分别设置  /  Δ = 候选减该轮对照",
    ),
    11: (
        "V8 收官：两项零调参验证与工程复核",
        "超短期补四循环 GFS 3×3，日前补边界层切变和阵风。训练超参数与融合权重沿用冻结值。",
        "工程收口",
        "268 passed, 7 skipped。关闭开关的回归产物逐字节一致。三类最终方案单轮约 102–109 s。",
        "研究台账 §11–13  /  验证期 182 天  /  耗时为 RTX 4060 上的历史整轮记录",
    ),
    12: (
        "阶段总结与后续物理突破方向",
        "当前交付冻结三类验证选型，后续从气象分辨率、调度标记与新时间窗补齐证据。",
        "后续验证",
        "先量化局地风场与可用度信息是否改善共同样本，再以新未见窗口做前瞻检验。",
        "研究台账 §10–13  /  采用原生 10 分钟研究代理  /  正式场站准确率字段保持 null",
    ),
}

# One substantial narration and one or two audience questions per slide.
NOTES = (
    (
        "今天汇报广西十台风机 V1–V8 的阶段验证结果。三类产品分别解决未来十分钟至四小时、次日整日和第 4 日的功率预测问题。"
        "我会先讲业务起报边界和考核公式，再从验证曲线讲清每一代的有效改动，最后用反证和 V8 零调参复核说明交付取舍。"
        "指标统一按场站十机求和的原生 10 分钟研究代理口径展示。V1 的一次验收与后续各代验证选型在汇报中分开展示。",
        (
            ("三类产品是否共用一个预测模型？",
             "三类任务有各自的输入截止、提前量和选型配置。它们共用数据因果、配对评估和发布审计协议。"),
        ),
    ),
    (
        "左图按时间顺序给出 678 天训练、182 天验证和 183 天封存测试。实测功率是风机监控与数据采集系统记录的实际有功功率，"
        "十台机组型号标称容量合计 52.16 MW。独立检验指先冻结方案，再对未参与选型的时间窗做一次评分。"
        "右图把考核分母 max(P_true, 0.2C) 的反比平方乘以 C 的平方，令满发权重为 1。对相同大小的绝对功率误差，"
        "容量 20% 及以下的平方项权重为满发的 25 倍。平均绝对误差（MAE）是误差绝对值的均值，均方根误差（RMSE）"
        "是误差平方均值的平方根，Bias 为预测减实测的平均值。我们同时看日均准确率和达标天数，以及整体和中段的 RMSE、"
        "中段负 Bias，避免低出力的得分改善掩盖中出力欠预测。",
        (
            ("为什么 20% 以下的曲线是平台？", "分母有 0.2 倍容量的下限。出力继续降低时，平方权重维持 25 倍。"),
            ("为什么容量齐了仍不能报正式场站准确率？",
             "52.16 MW 是机组型号的标称合计。正式口径要求并网点 15 分钟实测和核定容量，当前字段保持 null。"),
        ),
    ),
    (
        "上面先列出数值天气预报的三个来源。第一条主线增加截止前可获得的风场信息。集合的均值和离散度描述大尺度不确定性，"
        "3×3 梯度提供上游变化，机舱风速给超短期提供本地初值。第二条主线在广西反比损失外，用场站 Smooth L1 把"
        "中段偏差拉回实际功率水平。日前早期另对高风低发训练样本使用 0.25 倍软权重。第三条主线用约 11 万参数的"
        "DayTransformer、训练内折外预测确定的冻结权重，以及按 30 天扩展的可见训练窗控制选型自由度。"
        "右侧数字各有自己的配对实验，分别量化整组天气输入、单独锚定和扩展重训的效果。",
        (
            ("0.25 降权为什么和后面的软降权淘汰能同时成立？",
             "0.25 属于早期日前训练中 GFS 风速至少 8 m/s 且功率不超过容量 2% 的记录。"
             "V4 超短期用机舱风速包络估计健康度，降权对象和损失位置不同，两版在超短期都未提高准确率。"),
            ("为什么冻结 OOF 权重？",
             "OOF 是训练内前向折的折外预测。可用完整日约 25–26 个，反复重标定会增加不稳定性，"
             "V4 与 V7 的配对结果已显示达标日或误差退化。"),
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


def speaker_notes(template, page, font):
    notes = deepcopy(template)
    shape = next(
        item for item in notes.findall(".//p:sp", NS)
        if item.find(".//p:ph", NS).get("type") == "body"
    )
    script, questions = NOTES[page - 1]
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


def presentation_parts(parts):
    presentation = ET.fromstring(parts["ppt/presentation.xml"])
    size = presentation.find("p:sldSz", NS)
    if (size.get("cx"), size.get("cy")) != ("12192000", "6858000"):
        raise ValueError("模板画布尺寸已改变，需要复核布局")
    slide_list = presentation.find("p:sldIdLst", NS)
    slide_list.clear()
    relationships = ET.fromstring(parts["ppt/_rels/presentation.xml.rels"])
    for relationship in list(relationships):
        if relationship.get("Type") == f"{NS['r']}/slide":
            relationships.remove(relationship)
    content_types = ET.fromstring(parts["[Content_Types].xml"])
    for item in list(content_types):
        if item.get("PartName", "").startswith(("/ppt/slides/", "/ppt/notesSlides/")):
            content_types.remove(item)
        elif item.get("Extension") == "xlsx":
            content_types.remove(item)
    if not any(item.get("Extension") == "png" for item in content_types):
        add(content_types, "ct:Default", Extension="png", ContentType="image/png")
    for page in range(1, 13):
        rel_id = f"rIdClosureSlide{page}"
        add(slide_list, "p:sldId", id=255 + page).set(tag("r:id"), rel_id)
        add(relationships, "rel:Relationship", Id=rel_id, Type=f"{NS['r']}/slide",
            Target=f"/ppt/slides/slide{page}.xml")
        for directory, stem in (("slides", "slide"), ("notesSlides", "notesSlide")):
            add(content_types, "ct:Override", PartName=f"/ppt/{directory}/{stem}{page}.xml",
                ContentType=f"application/vnd.openxmlformats-officedocument.presentationml.{stem}+xml")
    parts["ppt/presentation.xml"] = xml(presentation)
    parts["ppt/_rels/presentation.xml.rels"] = xml(relationships)
    parts["[Content_Types].xml"] = xml(content_types)
    app = ET.fromstring(parts["docProps/app.xml"])
    for field in ("Slides", "Notes"):
        prop = app.find(f"ep:{field}", NS)
        if prop is None:
            prop = add(app, f"ep:{field}")
        prop.text = "12"
    parts["docProps/app.xml"] = xml(app)
    core = ET.Element(tag("cp:coreProperties"))
    add(core, "dc:title").text = f"广西十机风电功率预测：{REPORT_TITLE}"
    add(core, "dc:creator").text = "孙华海"
    parts["docProps/core.xml"] = xml(core)


def build(output, directory):
    font = configure_fonts()
    with ZipFile(TEMPLATE) as template:
        originals = {name: template.read(name) for name in template.namelist()}
    # The example charts and slides are replaced. Masters, layouts, themes,
    # cover artwork and the note master remain in the copied package.
    parts = {name: data for name, data in originals.items()
             if not name.startswith(("ppt/slides/", "ppt/notesSlides/", "ppt/embeddings/"))}
    presentation_parts(parts)
    notes_template = ET.fromstring(originals["ppt/notesSlides/notesSlide2.xml"])
    diagrams = {3: page_framework, 4: page_causality, 12: page_closure}
    composite = {5: page_evolution, 10: page_ablations, 11: page_v8}
    charts = {
        2: ("geometry", chart_geometry, "训练、验证、封存测试分布与广西误差权重曲线"),
        6: ("ultra-short", chart_ultra_short, "超短期逐代瀑布、24 档融合权重与中出力偏置"),
        7: ("day-ahead", chart_day_ahead, "日前准确率与达标日双轴图、低中出力误差哑铃图"),
        8: ("midterm", chart_midterm, "D+1 和 D+4 四次配对的准确率与达标日变化"),
        9: ("independent", chart_independent, "V1 封存测试的准确率配对增益与置信区间"),
    }
    for page in range(1, 13):
        base = 1 if page == 1 else 2
        slide_part = f"ppt/slides/slide{page}.xml"
        slide_rel = f"ppt/slides/_rels/slide{page}.xml.rels"
        note_part = f"ppt/notesSlides/notesSlide{page}.xml"
        note_rel = f"ppt/notesSlides/_rels/notesSlide{page}.xml.rels"
        rels = ET.fromstring(originals[f"ppt/slides/_rels/slide{base}.xml.rels"])
        for rel in rels:
            if rel.get("Type") == f"{NS['r']}/notesSlide":
                rel.set("Target", f"/{note_part}")
        slide = Slide(ET.fromstring(originals[f"ppt/slides/slide{base}.xml"]), font, rels)
        if page == 1:
            cover(slide)
        else:
            body_frame(slide, page, *FRAMES[page])
            if page in diagrams:
                diagrams[page](slide)
            elif page in composite:
                composite[page](slide, directory)
            else:
                full_chart(slide, directory, *charts[page])
        note_rels = ET.fromstring(originals["ppt/notesSlides/_rels/notesSlide2.xml.rels"])
        for rel in note_rels:
            if rel.get("Type") == f"{NS['r']}/slide":
                rel.set("Target", f"/{slide_part}")
        parts[slide_part] = xml(slide.root)
        parts[slide_rel] = xml(rels)
        parts[note_part] = xml(speaker_notes(notes_template, page, font))
        parts[note_rel] = xml(note_rels)
        parts.update({name: path.read_bytes() for name, path in slide.media.items()})

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".w50-deck-", dir=output.parent) as staging:
        candidate = Path(staging) / output.name
        with ZipFile(candidate, "w") as archive:
            for name, data in parts.items():
                archive.writestr(ZipInfo(name), data, ZIP_DEFLATED, compresslevel=6)
        candidate.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="w50-v8-deck-") as work:
        build(args.output, Path(work))
    print(args.output)


if __name__ == "__main__":
    main()

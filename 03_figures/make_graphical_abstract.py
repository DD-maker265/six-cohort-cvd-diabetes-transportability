# -*- coding: utf-8 -*-
"""Render the graphical abstract as 600-dpi TIFF."""
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

sys.stdout.reconfigure(encoding="utf-8")
OUT = r"D:\课题资料\论文\cardio_diabetol\manuscript\2026.11.20 graphical_abstract"
PREV = r"D:\课题资料\论文\cardio_diabetol\results\figures\ga"
os.makedirs(OUT, exist_ok=True)
os.makedirs(PREV, exist_ok=True)

NAVY = "#173F60"; DEV = "#356A91"; EXT = "#328C8C"
ORANGE = "#D97732"; GRAYBG = "#F2F4F6"; INK = "#1A1A1A"; MUTE = "#555555"
plt.rcParams.update({
    "font.family": "Arial",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

fig = plt.figure(figsize=(11.811, 4.724))       # 300 x 120 mm, 5:2
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
ax.set_xlim(0, 100); ax.set_ylim(0, 40)

MIN_PT = 12


def T(x, y, s, size=12, bold=False, color=INK, ha="center", va="center", style="normal"):
    return ax.text(x, y, s, fontsize=size, fontweight="bold" if bold else "normal",
                   color=color, ha=ha, va=va, style=style)


def box(x, y, w, h, fc, ec=NAVY, lw=0.9, pad=0.25):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={pad}",
                                fc=fc, ec=ec, lw=lw))


def arrow(x0, y0, x1, y1, c=MUTE, lw=1.0, ms=9):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=ms, color=c, lw=lw, shrinkA=1, shrinkB=1))


# ---------------- 标题带 ----------------
ax.add_patch(Rectangle((0, 36.9), 100, 3.1, fc=NAVY, ec=NAVY))
T(50, 38.45, "Transportability of Prediction Models Across Six Ageing Cohorts",
  size=16, bold=True, color="white")

# ---------------- 底部结论条 + 脚注 ----------------
ax.add_patch(Rectangle((0, 0.9), 100, 2.8, fc=NAVY, ec=NAVY))
T(50, 2.3, "Assess discrimination, calibration, and risk ranking separately when "
  "transporting prediction models across populations.", size=12.5, bold=True, color="white")
T(50, 5.0, "CVD: cardiovascular disease.  AUC: area under the receiver operating "
  "characteristic curve.  CI: confidence interval.", size=12, color=MUTE)

# ---------------- 左栏 01 Study population (x 1-23.5) ----------------
XL, WL = 1.0, 22.5
T(XL, 34.8, "01  Study population", size=14.5, bold=True, color=NAVY, ha="left")
T(XL + WL / 2, 32.2, "186,437", size=16, bold=True, color=NAVY)
T(XL + WL / 2, 30.1, "adults aged \u226560 years", size=12, color=INK)

box(XL, 21.6, WL, 6.6, DEV, ec=DEV)
T(XL + WL / 2, 26.5, "Development", size=13, bold=True, color="white")
T(XL + WL / 2, 24.4, "HRS  ·  SHARE  ·  ELSA", size=12, bold=True, color="white")
T(XL + WL / 2, 22.4, "United States  ·  Europe", size=12, color="white")

box(XL, 13.3, WL, 6.6, EXT, ec=EXT)
T(XL + WL / 2, 18.2, "External validation", size=13, bold=True, color="white")
T(XL + WL / 2, 16.1, "CHARLS  ·  MHAS  ·  KLoSA", size=12, bold=True, color="white")
T(XL + WL / 2, 14.1, "China  ·  Mexico  ·  Korea", size=12, color="white")

arrow(XL + WL / 2, 21.3, XL + WL / 2, 20.2)
T(XL + WL / 2, 10.4, "Harmonised cohorts", size=12, color=MUTE, style="italic")
T(XL + WL / 2, 9.0, "(Gateway to Global Aging)", size=12, color=MUTE, style="italic")

# ---------------- 中栏 02 Prediction framework (x 27-53.5) ----------------
XM, WM = 27.0, 26.5
T(XM, 34.8, "02  Prediction framework", size=14.5, bold=True, color=NAVY, ha="left")

box(XM, 30.4, WM, 3.0, GRAYBG, ec="#C8CFD6")
T(XM + WM / 2, 31.9, "16 baseline predictors", size=12.5, bold=True, color=INK)
arrow(XM + WM / 2, 30.2, XM + WM / 2, 29.1)

box(XM, 25.6, WM, 3.4, NAVY, ec=NAVY)
T(XM + WM / 2, 27.3, "XGBoost competing-risk models", size=12.5, bold=True, color="white")
arrow(XM + WM / 2, 25.4, XM + WM / 2, 24.3)

box(XM, 16.8, WM, 7.4, "white", ec=NAVY)
T(XM + WM / 2, 23.1, "Three 5-year outcomes", size=12.5, bold=True, color=NAVY)
for i, (letter, lab, c) in enumerate([
        ("A", "Incident CVD", NAVY),
        ("B", "Incident diabetes", NAVY),
        ("C", "CVD in diabetes", NAVY)]):
    yy = 21.2 - i * 1.75
    ax.add_patch(Rectangle((XM + 1.6, yy - 0.62), 2.2, 1.55, fc=c, ec=c))
    T(XM + 2.7, yy + 0.15, letter, size=12, bold=True, color="white")
    T(XM + 5.0, yy + 0.15, lab, size=12, color=INK, ha="left")
arrow(XM + WM / 2, 16.6, XM + WM / 2, 15.5)

box(XM, 12.1, WM, 3.2, GRAYBG, ec="#C8CFD6")
T(XM + WM / 2, 13.7, "Death as a competing event", size=12.5, bold=True, color=INK)
T(XM + WM / 2, 10.1, "Questionnaire predictors only", size=12,
  color=MUTE, style="italic")

# ---------------- 右栏 03 Key findings (x 57-99) ----------------
XR = 57.0
T(XR, 34.8, "03  Key findings", size=14.5, bold=True, color=NAVY, ha="left")

# --- Finding 1: 外验 AUC 区间 (三队列, 非池化) ---
T(XR, 32.5, "1  Outcome-specific transportability", size=13, bold=True, color=NAVY,
  ha="left")
X0, X1 = XR + 13.5, XR + 30.0          # AUC 轴 0.45-0.70
def xpos(v):
    return X0 + (v - 0.45) / 0.25 * (X1 - X0)
rows = [("CVD", 0.504, 0.604, DEV),
        ("Diabetes", 0.535, 0.655, DEV),
        ("CVD in diabetes", 0.492, 0.587, DEV)]
for i, (lab, lo, hi, c) in enumerate(rows):
    yy = 30.8 - i * 1.8
    T(XR, yy, lab, size=12, color=INK, ha="left")
    ax.plot([xpos(0.45), xpos(0.70)], [yy, yy], color="#D5DBE0", lw=2.2,
            solid_capstyle="butt")
    ax.plot([xpos(lo), xpos(hi)], [yy, yy], color=c, lw=5.5, solid_capstyle="butt")
    ax.plot([xpos(lo)] * 2, [yy - 0.55, yy + 0.55], color=c, lw=1.4)
    ax.plot([xpos(hi)] * 2, [yy - 0.55, yy + 0.55], color=c, lw=1.4)
    T(X1 + 1.3, yy, f"{lo:.3f}\u2013{hi:.3f}", size=12, bold=True, color=INK, ha="left")
ax.plot([xpos(0.50)] * 2, [26.6, 31.35], color=MUTE, lw=1.0, ls=(0, (2, 2)))
T(XR, 25.1, "Range across 3 external cohorts; dashed = 0.50", size=12, color=MUTE, ha="left")

# --- Finding 2: HRS 25% vs 0% 方向相反 ---
T(XR, 23.3, "2  Outcome-specific negative transfer", size=13, bold=True, color=NAVY,
  ha="left")
T(XR, 21.6, "HRS training contribution: 25% vs 0%", size=12, color=INK, ha="left")
T(XR, 19.8, "\u2193  CVD   \u22120.0475  (95% CI \u22120.0548 to \u22120.0402)",
  size=12, bold=True, color=ORANGE, ha="left")
T(XR, 18.0, "\u2191  Diabetes   +0.0078  (95% CI +0.0048 to +0.0112)",
  size=12, bold=True, color=EXT, ha="left")
T(XR, 16.2, "The HRS effect differed by outcome.", size=12, color=MUTE, ha="left")

# --- Finding 3: 再校准与排序 ---
T(XR, 14.4, "3  Recalibration and risk ranking", size=13, bold=True, color=NAVY, ha="left")
T(XR, 12.6, "Brier score improved (all outcomes)", size=12, bold=True, color=EXT,
  ha="left")
T(XR, 10.8, "Outcome C ranking reversed (negative slope)", size=12, bold=True,
  color=ORANGE, ha="left")
T(XR, 9.0, "Pooled AUC 0.459 \u2192 0.541 = reversal artefact", size=12, color=INK,
  ha="left")

# ---------------- 栏间箭头 ----------------
arrow(24.3, 20.0, 26.6, 20.0, lw=1.3, ms=11)
arrow(54.1, 20.0, 56.4, 20.0, lw=1.3, ms=11)

# ---------------- 溢出/遮挡审计 (字号下限12, 不自动缩) ----------------
REGIONS = [("title", (0, 36.9, 100, 40)), ("banner", (0, 0.9, 100, 3.7)),
           ("foot", (0, 4.2, 100, 5.9)),
           ("L", (1.0, 6.3, 23.5, 35.8)), ("M", (27.0, 6.3, 53.5, 35.8)),
           ("R", (57.0, 6.3, 99.4, 35.8))]


def region_of(cx, cy):
    for name, (x0, y0, x1, y1) in REGIONS:
        if x0 - 0.4 <= cx <= x1 + 0.4 and y0 - 0.4 <= cy <= y1 + 0.4:
            return name, (x0, y0, x1, y1)
    return None, None


fig.canvas.draw()
ren = fig.canvas.get_renderer()
W, H = fig.canvas.get_width_height()
viol = []
items = []
for t in ax.texts:
    bb = t.get_window_extent(renderer=ren)
    items.append((bb, t))
    cx_, cy_ = t.get_transform().inverted().transform(((bb.x0 + bb.x1) / 2,
                                                       (bb.y0 + bb.y1) / 2))
    reg, (rx0, ry0, rx1, ry1) = region_of(cx_, cy_)
    if t.get_fontsize() < MIN_PT - 0.01:
        viol.append(f"字号<12: {t.get_text()[:30]!r} {t.get_fontsize()}")
    if bb.x0 < 1 or bb.y0 < 1 or bb.x1 > W - 1 or bb.y1 > H - 1:
        viol.append(f"出画布: {t.get_text()[:30]!r} x[{bb.x0:.0f},{bb.x1:.0f}] "
                    f"y[{bb.y0:.0f},{bb.y1:.0f}]")
    elif reg:
        dx0, dy0 = ax.transData.transform((rx0, ry0))
        dx1, dy1 = ax.transData.transform((rx1, ry1))
        if bb.x0 < dx0 - 2 or bb.x1 > dx1 + 2 or bb.y0 < dy0 - 2 or bb.y1 > dy1 + 2:
            viol.append(f"出区域({reg}): {t.get_text()[:30]!r}")
for i in range(len(items)):
    for j in range(i + 1, len(items)):
        if items[i][0].overlaps(items[j][0]):
            viol.append(f"文字重叠: {items[i][1].get_text()[:26]!r} x "
                        f"{items[j][1].get_text()[:26]!r}")
if viol:
    print("!! 审计违例", len(viol), "处:")
    for v in viol:
        print("  -", v)
    sys.exit(2)
print("审计: 0 违例 (字号>=12, 无溢出/遮挡)")

fig.savefig(os.path.join(OUT, "Graphical abstract.tif"), dpi=600,
            pil_kwargs={"compression": "tiff_lzw"})
fig.savefig(os.path.join(OUT, "Graphical abstract.pdf"))
fig.savefig(os.path.join(PREV, "ga_preview.png"), dpi=300)
plt.close(fig)
print("Graphical abstract DONE ->", OUT)

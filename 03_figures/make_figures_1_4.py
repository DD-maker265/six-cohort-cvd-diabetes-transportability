# -*- coding: utf-8 -*-
"""Render Figures 1-4 of the study as 600-dpi TIFF files."""
import os
import sys
import json
import importlib.util
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = r"D:\课题资料\论文\cardio_diabetol\results"
FIG = os.path.join(RES, "figures", "main")
os.makedirs(FIG, exist_ok=True)

C_CVD, C_DM, C_C = "#0072B2", "#E69F00", "#009E73"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
})

spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE, "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)
bl = m8.load()
H, EPS = 5.0, 1e-4


def letter_out(ax, s, x=-0.07):
    """面板字母: 子图外侧左上"""
    ax.text(x, 1.04, s, transform=ax.transAxes, fontsize=13,
            fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".tif"), dpi=600, bbox_inches="tight",
                pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("saved", name, flush=True)


# ================= Fig 1 =================
fig = plt.figure(figsize=(7.2, 6.0))
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
ax.set_xlim(0, 100); ax.set_ylim(-2.5, 79)

def box(x, y, w, h, text, fc, fs=7.6, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5",
                                fc=fc, ec="#26324d", lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#101820", linespacing=1.5)

def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=11, color="#26324d", lw=1.1,
                                 shrinkA=2, shrinkB=2))

ax.text(1, 76.2, "A", fontsize=13, fontweight="bold", va="bottom")
box(1, 66, 30, 8, "HRS (United States)\n31,841 participants", "#dbe7f7")
box(35, 66, 30, 8, "SHARE (Europe)\n110,381 participants", "#dbe7f7")
box(69, 66, 30, 8, "ELSA (England)\n14,709 participants", "#dbe7f7")
arrow(16, 65.2, 16, 60.4)
arrow(50, 65.2, 50, 60.4)
arrow(84, 65.2, 84, 60.4)
box(1, 53, 98, 7, "Development pool\n125,290 CVD-free · 134,548 diabetes-free participants",
    "#b8d0f0", fs=8, bold=True)
ax.text(50, 50.6, "frozen competing-risk model, 16 baseline predictors",
        ha="center", fontsize=7.4, style="italic", fontweight="bold")
arrow(50, 46.0, 50, 41.2)
box(1, 34, 98, 7, "External validation, model unchanged\nCHARLS (China) · MHAS (Mexico) · KLoSA (Korea)",
    "#ffe9c9", fs=8, bold=True)
ax.text(50, 31.6, "five-year cumulative incidence, death as competing event",
        ha="center", fontsize=7.4, style="italic", fontweight="bold")
arrow(50, 27.2, 50, 22.4)
box(1, 15.5, 98, 6.5, "Transportability and negative transfer analyses\nRecalibration analyses (out-of-fold)",
    "#e2f2e4", fs=8)

ax.text(1, 11.2, "B", fontsize=13, fontweight="bold", va="bottom")
rows = [
    ("Outcome A: CVD", "138,273", "11,713", "7,518 / 981", "9,270 / 330", "4,899 / 301"),
    ("Outcome B: diabetes", "146,453", "7,158", "8,499 / 505", "7,481 / 370", "4,704 / 295"),
    ("Outcome C: CVD in diabetes", "17,712", "2,025", "480 / 104", "2,578 / 121", "570 / 63"),
]
cols = [1, 26, 40, 56, 72, 87]
colw = [24, 12, 12, 14, 13, 12]
hdr_y = 9.6
for x, w, h in zip(cols, colw, ["Outcome", "Pooled N", "Events", "CHARLS N/ev",
                                "MHAS N/ev", "KLoSA N/ev"]):
    ax.text(x + w / 2, hdr_y, h, fontsize=7.6, color="#26324d",
            fontweight="bold", ha="center")
ax.plot([1, 99], [8.9, 8.9], color="#26324d", lw=0.9)
for i, r in enumerate(rows):
    yy = 7.0 - i * 2.9
    for x, w, v in zip(cols, colw, r):
        ax.text(x + w / 2, yy, v, fontsize=7.8, ha="center")
    ax.plot([1, 99], [yy - 1.35, yy - 1.35], color="#c9d2e0", lw=0.6)
ax.text(1, -1.6, "N = participants with informative five-year status; ev = five-year events.",
        fontsize=6.8, color="#4d4d4d", va="bottom")
save(fig, "main_fig1_design_flow")

# ================= Fig 2 =================
cv = {oc: dict(cv_auc=json.load(open(os.path.join(RES, f"cv_metrics_{oc}.json")))["cv_pooled_oof_auc"]) for oc in ["A", "B", "C"]}  # 权威源=修复后 participant-level CV
boot = pd.read_csv(os.path.join(RES, "tables", "auc_boot.csv"))
pooled_pre = {"A": 0.549, "B": 0.613, "C": 0.459}
colors = {"A": C_CVD, "B": C_DM, "C": C_C}
fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.9), sharey=True)
for ax, oc, s in zip(axes, ["A", "B", "C"], ["A", "B", "C"]):
    items = [dict(lab="Dev CV", v=cv[oc]["cv_auc"], lo=np.nan, hi=np.nan, pooled=False)]
    for coh in ["CHARLS", "MHAS", "KLoSA"]:
        r = boot[(boot.outcome == oc) & (boot.cohort == coh)].iloc[0]
        items.append(dict(lab=coh, v=r.auc_point, lo=r.auc_lo, hi=r.auc_hi, pooled=False))
    items.append(dict(lab="Pooled ext", v=pooled_pre[oc], lo=np.nan, hi=np.nan, pooled=True))
    n = len(items)
    ys = np.arange(n)[::-1]
    for it, y_ in zip(items, ys):
        c = "#8a8a8a" if it["pooled"] else colors[oc]
        if np.isfinite(it["lo"]) and np.isfinite(it["hi"]):
            ax.errorbar(it["v"], y_, xerr=[[it["v"] - it["lo"]], [it["hi"] - it["v"]]],
                        fmt="o", color=c, ms=6, capsize=3, lw=1.2)
        else:
            mk = "s" if it["pooled"] else "D"   # 池化外验=方块, 开发CV=菱形
            ax.plot(it["v"], y_, mk, color=c, ms=7)
    ax.axvline(0.5, ls=":", color="#999999", lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([it["lab"] for it in items] if oc == "A" else [""] * n)
    ax.set_xlim(0.40, 0.80); ax.set_ylim(-0.6, n - 0.4)
    letter_out(ax, s, x=-0.12 if oc != "A" else -0.14)
    if oc == "A":
        ax.set_ylabel("Evaluation set")
    ax.set_xlabel("Five-year AUC")
handles = [
    Line2D([], [], marker="D", ls="none", color="#4d4d4d", ms=7,
           label="Development pool, 10-fold CV (point estimate)"),
    Line2D([], [], marker="o", ls="none", color="#4d4d4d", ms=6,
           label="External cohort (bootstrap 95% CI)"),
    Line2D([], [], marker="s", ls="none", color="#8a8a8a", ms=7,
           label="Pooled external validation (point estimate)"),
    Line2D([], [], ls=":", color="#999999", lw=1, label="AUC = 0.50 (chance)"),
]
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
           fontsize=8, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=[0, 0.09, 1, 1])
save(fig, "main_fig2_discrimination")

# ================= Fig 3 =================
def deciles(pv, y):
    q = pd.qcut(pd.Series(pv).rank(method="first"), 10, labels=False)
    return (np.array([pv[(q == b).values].mean() for b in range(10)]),
            np.array([y[(q == b).values].mean() for b in range(10)]))

def ext_set(oc):
    pred = pd.read_pickle(os.path.join(RES, f"pred_{oc}.pkl"))
    pop = m8.model_pop(bl, oc).dropna(subset=["t_cens"])
    pop = pop.loc[:, ~pop.columns.duplicated()]
    pop = pop.merge(pred[["id", "cohort", "risk_ml"]], on=["id", "cohort"], how="inner")
    pop = pop.dropna(subset=["risk_ml"])
    ev_c, tv_c = ("eA", "t_A") if oc in ("A", "C") else ("eB", "t_B")
    pop["event"] = pop[ev_c]; pop["t_ev"] = pop[tv_c]
    mk = ((pop["t_ev"].notna() & (pop["t_ev"] <= H)) |
          (pop["t_D"].notna() & (pop["t_D"] <= H)) |
          (pop["t_cens"] >= H))
    d = pop[mk].reset_index(drop=True)
    y = ((d["t_ev"] <= H) & (d["event"] == 1)).astype(float).values
    p = d.risk_ml.values.astype(float)
    m = json.load(open(os.path.join(RES, f"metrics_{oc}.json")))
    b0, b1 = m["recal_beta"]
    lg = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
    p_rec = 1 / (1 + np.exp(-(b0 + b1 * lg)))
    return p, p_rec, y

fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.0))
for ax, oc, s in zip(axes, ["A", "B", "C"], ["A", "B", "C"]):
    p, p_rec, y = ext_set(oc)
    xp, op = deciles(p, y)
    xr, orr = deciles(p_rec, y)
    hi = max(xp.max(), xr.max(), op.max(), orr.max()) * 1.12
    ax.plot([0, hi], [0, hi], ls=":", color="#999999", lw=1)
    ax.plot(xp, op, "o", color="#8a8a8a", ms=6)
    ax.plot(xr, orr, "s", color=colors[oc], ms=6)
    ax.set_xlim(0, hi); ax.set_ylim(0, hi)
    ax.set_aspect("equal")
    letter_out(ax, s)
    ax.set_xlabel("Mean predicted five-year risk")
    if oc == "A":
        ax.set_ylabel("Observed event proportion")
fig.legend([Line2D([], [], marker="o", ls="none", color="#8a8a8a", ms=6),
            Line2D([], [], marker="s", ls="none", color=C_CVD, ms=6)],
           ["Before recalibration", "After recalibration"],
           loc="lower center", ncol=2, frameon=False, fontsize=8.5,
           bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=[0, 0.07, 1, 1])
save(fig, "main_fig3_calibration")

# ================= Fig 4 =================
g = pd.read_csv(os.path.join(RES, "tables", "hrs_seeds_gradient_summary.csv"))
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), sharex=True)
weights = [0, 25, 50, 75, 100]
for ax, oc, c, s in [(axes[0], "A", C_CVD, "A"), (axes[1], "B", C_DM, "B")]:
    sub = g[g.outcome == oc].sort_values("hrs_weight")
    x = sub["hrs_weight"] * 100
    ax.errorbar(x, sub.pooled_mean, yerr=sub.pooled_sd, fmt="o-", color=c,
                ms=6, capsize=3, lw=1.4)
    ax.set_xticks(weights); ax.set_xlim(-8, 108)
    letter_out(ax, s)
    ax.set_xlabel("HRS sample weight (%)")
axes[0].set_ylabel("Pooled external five-year AUC\n(mean ± SD, 20 seeds)")
fig.tight_layout()
save(fig, "main_fig4_hrs_gradient")

# ================= Fig 5 =================
smd = pd.read_csv(os.path.join(RES, "tables", "hrs_smd.csv"))
smd = smd[smd.comparison == "vs_pooled_ext"].sort_values("smd")
dom = pd.read_csv(os.path.join(RES, "tables", "hrs_domain.csv"))
labmap = {"age": "Age", "sex": "Sex (men)", "edu": "Education", "married": "Married",
          "bmi": "BMI", "bmi_change": "BMI change", "chrn": "Chronic conditions",
          "smoke3": "Smoking status", "drink": "Alcohol use", "active_b": "Physical activity",
          "depress_b": "Depressive symptoms", "srh_poor": "Fair/poor self-rated health",
          "adl_any": "Any ADL difficulty", "hibp": "Hypertension", "cancre": "Cancer",
          "lung": "Chronic lung disease"}
fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.4), gridspec_kw={"width_ratios": [2.1, 1]})
ax = axes[0]
y = np.arange(len(smd))
ax.barh(y, smd.smd.values, color="#4d4d4d", height=0.62)
ax.set_yticks(y)
ax.set_yticklabels([labmap.get(v, v) for v in smd.feature], fontsize=8)
ax.set_xlabel("Standardized mean difference (HRS vs pooled external)")
ax.set_xlim(0, max(smd.smd) * 1.15)
ax.axvline(0.1, ls=":", color="#999999", lw=1)
letter_out(ax, "A")
ax = axes[1]
ax.bar(np.arange(1, 6), dom.auc.values, color="#0072B2", width=0.6)
ax.set_ylim(0.9, 1.005)
ax.set_xticks(np.arange(1, 6))
ax.set_xlabel("Cross-validation fold")
ax.set_ylabel("AUC")
letter_out(ax, "B")
fig.tight_layout()
save(fig, "main_fig5_source_heterogeneity")

print("ALL FIGURES DONE")

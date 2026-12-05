# -*- coding: utf-8 -*-
"""Render the Figure 4 panel layout as 600-dpi TIFF."""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
RES = r"D:\课题资料\论文\cardio_diabetol\results"
FIG = os.path.join(RES, "figures", "fig4out")
os.makedirs(FIG, exist_ok=True)

C_CVD, C_DM = "#0072B2", "#E69F00"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
})


def letter_out(ax, s, x=-0.14):
    ax.text(x, 1.04, s, transform=ax.transAxes, fontsize=13,
            fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".tif"), dpi=600, bbox_inches="tight",
                pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("saved", name, flush=True)


g = pd.read_csv(os.path.join(RES, "tables", "hrs_seeds_gradient_summary.csv"))
smd = pd.read_csv(os.path.join(RES, "tables", "hrs_smd.csv"))
smd = smd[smd.comparison == "vs_pooled_ext"].sort_values("smd")
dom = pd.read_csv(os.path.join(RES, "tables", "hrs_domain.csv"))

fig = plt.figure(figsize=(10.2, 7.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.12], hspace=0.42, wspace=0.28,
                      top=0.94, bottom=0.07, left=0.13, right=0.97)
axA = fig.add_subplot(gs[0, 0])
axB = fig.add_subplot(gs[0, 1])
axC = fig.add_subplot(gs[1, 0])
axD = fig.add_subplot(gs[1, 1])

weights = [0, 25, 50, 75, 100]
for ax, oc, c, s in [(axA, "A", C_CVD, "A"), (axB, "B", C_DM, "B")]:
    sub = g[g.outcome == oc].sort_values("hrs_weight")
    x = sub["hrs_weight"] * 100
    ax.errorbar(x, sub.pooled_mean, yerr=sub.pooled_sd, fmt="o-", color=c,
                ms=6, capsize=3, lw=1.4)
    ax.set_xticks(weights); ax.set_xlim(-8, 108)
    letter_out(ax, s, x=-0.13)
    ax.set_xlabel("HRS sample weight (%)")
axA.set_ylabel("Pooled external five-year AUC\n(mean ± SD, 20 seeds)")

labmap = {"age": "Age", "sex": "Sex (men)", "edu": "Education", "married": "Married",
          "bmi": "BMI", "bmi_change": "BMI change", "chrn": "Chronic conditions",
          "smoke3": "Smoking status", "drink": "Alcohol use", "active_b": "Physical activity",
          "depress_b": "Depressive symptoms", "srh_poor": "Fair/poor self-rated health",
          "adl_any": "Any ADL difficulty", "hibp": "Hypertension", "cancre": "Cancer",
          "lung": "Chronic lung disease"}
y = np.arange(len(smd))
axC.barh(y, smd.smd.values, color="#4d4d4d", height=0.62)
axC.set_yticks(y)
axC.set_yticklabels([labmap.get(v, v) for v in smd.feature], fontsize=8)
axC.set_xlabel("Standardized mean difference (HRS vs pooled external)")
axC.set_xlim(0, max(smd.smd) * 1.15)
axC.axvline(0.1, ls=":", color="#999999", lw=1)
letter_out(axC, "C", x=-0.30)

axD.bar(np.arange(1, 6), dom.auc.values, color="#0072B2", width=0.6)
axD.set_ylim(0.9, 1.005)
axD.set_xticks(np.arange(1, 6))
axD.set_xlabel("Cross-validation fold")
axD.set_ylabel("AUC")
letter_out(axD, "D", x=-0.22)

save(fig, "fig4out_fig4_negative_transfer")
print("Figure 4 DONE")

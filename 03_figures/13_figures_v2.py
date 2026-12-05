# -*- coding: utf-8 -*-
"""Render manuscript figures as 600-dpi TIFF files."""
import os, sys, json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.stdout.reconfigure(encoding="utf-8")
RES = r"D:\课题资料\论文\cardio_diabetol\results"
TAB = os.path.join(RES, "tables")
FIG = os.path.join(RES, "figures")
DATA = r"D:\课题资料\论文\cardio_diabetol\data"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8.5, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
})
BLUE, RED, TEAL, ORANGE, GREY, GREEN = "#2166ac", "#b2182b", "#4393c3", "#e08214", "#8c8c8c", "#1a9850"
TRAIN = ["HRS", "SHARE", "ELSA"]
EXT = ["CHARLS", "MHAS", "KLoSA"]
REN = ["age", "sex", "edu", "married", "bmi", "bmi_change", "chrn", "smoke3", "drink",
       "active_b", "depress_b", "srh_poor", "adl_any", "hibp", "cancre", "lung"]

def panel(ax, letter):
    ax.text(-0.09, 1.04, letter.upper(), transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", va="bottom", ha="right")

def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".tif"), dpi=500, bbox_inches="tight",
                pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("saved", name, flush=True)

def load_bl(c):
    b = pd.read_pickle(os.path.join(DATA, f"bl_{c}.pkl"))
    b = b.rename(columns={x + "_f": x for x in REN if x + "_f" in b.columns})
    for x in REN:
        if x in b.columns:
            b[x] = pd.to_numeric(b[x], errors="coerce")
    return b

def d5y(pop, outcome):
    """5年评估集: y, risk(合并 pred), cohort"""
    p = pd.read_pickle(os.path.join(RES, f"pred_{outcome}.pkl"))
    d = pop.merge(p, on=["id", "cohort"], how="left")
    m = (d["t_ev"].notna() & (d["t_ev"] <= 5)) | (d["t_D"].notna() & (d["t_D"] <= 5)) | (d["t_cens"] >= 5)
    d = d[m]
    y = ((d["t_ev"] <= 5) & (d["event"] == 1)).astype(int)
    return d, y

# ---------- fig1 流程图 ----------
def fig1():
    bls = {c: load_bl(c) for c in TRAIN + EXT}
    fig, ax = plt.subplots(figsize=(6.9, 3.6))
    ax.axis("off")
    xs = np.linspace(0.04, 0.96, 7)
    ax.add_patch(FancyBboxPatch((0.03, 0.70), 0.94, 0.20, boxstyle="round,pad=0.012",
                                fc="#d6e4f0", ec=BLUE, lw=0.9))
    ax.text(0.5, 0.845, "Six harmonised ageing cohorts, 182,603 participants aged 60+ at personal baseline",
            ha="center", va="center", fontsize=8.5, color="#123a5f")
    ax.text(0.5, 0.775, "HRS 31,841   SHARE 110,381   ELSA 14,709   CHARLS 10,680   MHAS 12,107   KLoSA 2,885",
            ha="center", va="center", fontsize=7.8, color="#333333")
    ax.add_patch(FancyArrowPatch((0.5, 0.70), (0.5, 0.58), arrowstyle="-|>", mutation_scale=11, color=GREY, lw=1.0))
    ax.add_patch(FancyBboxPatch((0.03, 0.40), 0.94, 0.18, boxstyle="round,pad=0.012",
                                fc="#f5f5f5", ec=GREY, lw=0.8))
    ax.text(0.5, 0.535, "Training pool (HRS + SHARE + ELSA)          External validation (CHARLS, MHAS, KLoSA)",
            ha="center", va="center", fontsize=8.3, color="#222222")
    ax.text(0.5, 0.462, "cause-specific XGBoost on 2-year bands, CIF at 5 years, frozen hyperparameters for validation",
            ha="center", va="center", fontsize=7.6, color="#555555")
    ax.add_patch(FancyArrowPatch((0.5, 0.40), (0.5, 0.28), arrowstyle="-|>", mutation_scale=11, color=GREY, lw=1.0))
    labels = [("A", "CVD-free", "incident CVD"), ("B", "diabetes-free", "incident diabetes"),
              ("C", "diabetes, CVD-free", "CVD in diabetes")]
    for i, (oc, sub, ev) in enumerate(labels):
        x = 0.08 + i * 0.31
        tot = sum(len(b[(b["heart"] == 0) & (b["stroke"] == 0)]) if oc == "A" else
                  len(b[b["diab"] == 0]) if oc == "B" else
                  len(b[(b["diab"] == 1) & (b["heart"] == 0) & (b["stroke"] == 0)]) for b in bls.values())
        ax.add_patch(FancyBboxPatch((x, 0.06), 0.26, 0.20, boxstyle="round,pad=0.012",
                                    fc="#fbe4e4" if oc != "B" else "#e2f0e2", ec=RED if oc != "B" else GREEN, lw=0.9))
        ax.text(x + 0.13, 0.20, f"Outcome {oc}", ha="center", fontsize=8.6, weight="bold",
                color=RED if oc != "B" else "#14661f")
        ax.text(x + 0.13, 0.145, f"{sub}\n{tot:,} participants", ha="center", va="center", fontsize=7.6, color="#333333")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    save(fig, "fig1_flow")

# ---------- fig2 校准 ----------
def fig2():
    m = {oc: json.load(open(os.path.join(RES, f"metrics_{oc}.json"))) for oc in ["A", "B"]}
    keys = [("ML_ext_pooled_pre", "Pooled, before"), ("ML_ext_pooled_recal", "Pooled, after"),
            ("ML_ext_CHARLS", "CHARLS"), ("ML_ext_MHAS", "MHAS"), ("ML_ext_KLoSA", "KLoSA")]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6))
    letters = iter("ABCDEF")
    for r, oc in enumerate(["A", "B"]):
        ttl = "Incident CVD" if oc == "A" else "Incident diabetes"
        panels = [("ML_ext_pooled_pre", "Pooled, before"), ("ML_ext_pooled_recal", "Pooled, after"),
                  ("ML_ext_CHARLS", "CHARLS")] if r == 0 else \
                 [("ML_ext_pooled_pre", "Pooled, before"), ("ML_ext_pooled_recal", "Pooled, after"),
                  ("ML_ext_KLoSA", "KLoSA")]
        for c, (key, lab) in enumerate(panels):
            ax = axes[r, c]
            cal = m[oc][key].get("cal", {})
            if cal:
                xs = [v["p"] for v in cal.values()]; ys = [v["y"] for v in cal.values()]
                lim = max(max(xs), max(ys)) * 1.12
                ax.plot([0, lim], [0, lim], ":", color=GREY, lw=0.8, zorder=1)
                ax.plot(xs, ys, "o-", color=BLUE, ms=3.5, lw=1.1, zorder=3)
                ax.set_xlim(0, lim); ax.set_ylim(0, lim)
            sl = m[oc][key].get("calib_slope", np.nan)
            ax.text(0.97, 0.04, f"slope {sl:.2f}", transform=ax.transAxes, ha="right", fontsize=7.5, color="#333333")
            panel(ax, next(letters))
            ax.text(0.03, 0.96, lab, transform=ax.transAxes, ha="left", va="top", fontsize=7.8, color="#333333")
            if r == 1: ax.set_xlabel("Predicted 5-year risk")
            if c == 0: ax.set_ylabel("Observed 5-year risk")
    fig.tight_layout()
    save(fig, "fig5_calibration")

# ---------- fig3 SHAP 蜂群 ----------
def fig3():
    nice = dict(age="Age", sex="Sex (men)", edu="Education", married="Married", bmi="BMI",
                bmi_change="BMI change", chrn="Chronic disease count", smoke3="Smoking",
                drink="Alcohol use", active_b="Physical activity", depress_b="Depressive symptoms",
                srh_poor="Poor self-rated health", adl_any="ADL difficulty", hibp="Hypertension",
                cancre="Cancer", lung="Lung disease", t0="Band start", t1="Band end")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6))
    letters = iter("AB")
    for ax, oc, ttl in zip(axes, ["A", "B"], ["Incident CVD", "Incident diabetes"]):
        z = np.load(os.path.join(RES, f"shapvals_{oc}.npz"), allow_pickle=True)
        sv, X, cols = z["sv"], z["X"], list(z["cols"])
        use = [c for c in cols if c not in ("t0", "t1")]
        idx = [cols.index(c) for c in use]
        imp = np.abs(sv[:, idx]).mean(0)
        order = np.argsort(imp)[::-1][:10]
        rng = np.random.default_rng(7)
        for rank, fi in enumerate(order):
            vals = sv[:, idx[fi]]
            xv = X[:, idx[fi]]
            # 颜色: 特征值高=红 低=蓝 (标准化)
            xr = (xv - np.nanmin(xv)) / (np.nanmax(xv) - np.nanmin(xv) + 1e-9)
            jit = rank + rng.uniform(-0.28, 0.28, len(vals))
            sc = ax.scatter(vals, jit, c=xr, cmap="coolwarm", vmin=0, vmax=1, s=2.2, alpha=0.35, lw=0)
        ax.set_yticks(range(10))
        ax.set_yticklabels([nice.get(use[i], use[i]) for i in order[::-1]], fontsize=7.8)
        ax.axvline(0, color=GREY, lw=0.7)
        panel(ax, next(letters))
        ax.set_xlabel("SHAP value (hazard model)")
    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=axes, fraction=0.018, pad=0.012)
    cb.set_label("Feature value (low to high)", fontsize=7.5)
    cb.outline.set_visible(False)
    save(fig, "fig6_shap")

# ---------- fig4 AUC 森林 (bootstrap CI) ----------
def fig4():
    from sklearn.metrics import roc_auc_score
    bls = {c: load_bl(c) for c in TRAIN + EXT}
    import importlib.util
    spec = importlib.util.spec_from_file_location("m8", os.path.join(os.path.dirname(__file__), "08_main.py"))
    m8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m8)
    bl = m8.load()
    rng = np.random.default_rng(2026)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
    letters = iter(["a", "b"])
    order = [("Training pool", TRAIN), ("CHARLS", ["CHARLS"]), ("MHAS", ["MHAS"]), ("KLoSA", ["KLoSA"])]
    for ax, oc in zip(axes, ["A", "B"]):
        pop = m8.model_pop(bl, oc).dropna(subset=["t_cens"])
        d, y = d5y(pop, oc)
        ylabels = []
        for gi, (glab, cohs) in enumerate(order):
            dd = d[d.cohort.isin(cohs)]; yy = y[d.cohort.isin(cohs)]
            aucs = []
            for b in range(1000):
                ii = rng.integers(0, len(dd), len(dd))
                if yy.iloc[ii].sum() in (0, len(ii)):
                    continue
                aucs.append(roc_auc_score(yy.iloc[ii], dd["risk_ml"].iloc[ii]))
            lo, hi = np.percentile(aucs, [2.5, 97.5])
            pt = roc_auc_score(yy, dd["risk_ml"])
            yi = len(order) - 1 - gi
            col = BLUE if gi == 0 else RED
            ax.errorbar(pt, yi, xerr=[[pt - lo], [hi - pt]], fmt="o", ms=4.5,
                        color=col, ecolor=col, elinewidth=1.1, capsize=2)
            ylabels.append((yi, glab, pt))
        ax.set_yticks([yi for yi, _, _ in ylabels])
        ax.set_yticklabels([gl for _, gl, _ in ylabels], fontsize=8)
        for yi, _, pt in ylabels:
            ax.text(1.005, yi, f"{pt:.3f}", transform=ax.get_yaxis_transform(), fontsize=7.3, va="center")
        ax.set_xlim(0.4, 0.85); ax.axvline(0.5, color=GREY, ls=":", lw=0.7)
        panel(ax, next(letters))
        ax.set_xlabel("AUC at 5 years; line shows bootstrap 95% CI")
    fig.tight_layout()
    save(fig, "fig2_forest")

# ---------- fig5 可移植性衰减 ----------
def fig5():
    m = {oc: json.load(open(os.path.join(RES, f"metrics_{oc}.json"))) for oc in ["A", "B", "C"]}
    fig, ax = plt.subplots(figsize=(5.4, 3.15))
    stages = ["Mean within\ntraining cohort", "Pooled\ntraining", "Within external\ncohorts (mean)",
              "Pooled external\n(before recalibration)", "Pooled external\n(after recalibration)"]
    xs = np.arange(len(stages))
    for oc, col, mk in [("A", BLUE, "o"), ("B", RED, "s"), ("C", TEAL, "^")]:
        mm = m[oc]
        tr = [mm[f"ML_train_{c}"]["auc"] for c in TRAIN]
        ex = [mm[f"ML_ext_{c}"]["auc"] for c in EXT]
        vals = [np.mean(tr), mm["ML_pooled_all"]["auc"], np.mean(ex),
                mm["ML_ext_pooled_pre"]["auc"], mm["ML_ext_pooled_recal"]["auc"]]
        ax.plot(xs, vals, marker=mk, ms=5, lw=1.2, color=col, label={"A": "CVD", "B": "Diabetes", "C": "CVD in diabetes"}[oc])
        for xi, v in zip(xs, vals):
            # Diabetes 在线上方, CVD 与 CVD-in-diabetes 统一放线下方, 避免互相遮挡
            dy = {"A": -13, "B": 7, "C": -13}[oc]
            dx, ha = 0, "center"
            if oc == "C" and xi == 2:      # Within external 处 CID 与 CVD 数字错位
                dx, dy, ha = 9, -4, "left"
            ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(dx, dy),
                        ha=ha, fontsize=6.8, color=col,
                        va="bottom" if dy > 0 else "top")
    ax.set_xticks(xs); ax.set_xticklabels(stages, fontsize=7.3)
    ax.set_ylabel("AUC at 5 years")
    ax.set_xlim(-0.25, 4.25)
    ax.set_ylim(0.42, 0.805)
    ax.legend(frameon=False, ncol=3, loc="lower left")
    fig.tight_layout()
    save(fig, "fig4_transport")

# ---------- fig6 g-comp ----------
def fig6():
    labs = {"train_pooled": "Training pool", "ext_pooled": "Pooled validation",
            "CHARLS": "CHARLS", "MHAS": "MHAS", "KLoSA": "KLoSA"}
    mv = {"bmi_18.5-23.9": "BMI to 18.5-23.9", "no_current_smoke": "Stop current smoking",
          "active": "Physical activity", "no_elev_depress": "Lower depressive symptoms",
          "combined": "All combined"}
    cols = [GREY, TEAL, ORANGE, BLUE, RED]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4))
    letters = iter(["a", "b"])
    for ax, oc in zip(axes, ["A", "B"]):
        g = pd.read_csv(os.path.join(TAB, f"gcomp_{oc}.csv"))
        ci = json.load(open(os.path.join(RES, f"gcomp_ci_{oc}.json")))
        pops = list(g["pop"])
        for k, (col, lab) in enumerate(zip(cols, mv.values())):
            key = list(mv.keys())[k]
            x = g[key].values * 100
            yi = np.arange(len(g))[::-1] + (2 - k) * 0.13
            ax.scatter(x, yi, s=13, color=col, label=lab, zorder=3, lw=0)
            if key in ci and "ext_pooled" in pops:   # 外验池化 CI 画在 pooled validation 行
                ext_y = (len(g) - 1 - pops.index("ext_pooled")) + (2 - k) * 0.13
                ax.plot([ci[key][0] * 100, ci[key][1] * 100], [ext_y, ext_y],
                        color=col, lw=2.2, zorder=2, solid_capstyle="butt")
                for xe in (ci[key][0] * 100, ci[key][1] * 100):
                    ax.plot([xe, xe], [ext_y - 0.06, ext_y + 0.06], color=col, lw=1.2, zorder=2)
        ax.set_yticks(np.arange(len(g))[::-1])
        ax.set_yticklabels([labs.get(v, v) for v in g["pop"]], fontsize=8)
        ax.axvline(0, color=GREY, ls=":", lw=0.7)
        panel(ax, next(letters))
        ax.set_xlabel("Preventable fraction of 5-year events (%)")
    from matplotlib.lines import Line2D
    handles, labels_ = axes[0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="#555555", lw=2))
    labels_.append("Bootstrap 95% CI, pooled validation (BMI and combined)")
    fig.legend(handles, labels_, frameon=False, fontsize=7.2, ncol=3,
               loc="lower center", bbox_to_anchor=(0.5, -0.045))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig7_gcomp")

# ---------- fig7 CV 稳定性 ----------
def fig7():
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    names = {"A": "CVD", "B": "Diabetes", "C": "CVD in diabetes"}
    cols = {"A": BLUE, "B": RED, "C": TEAL}
    for i, oc in enumerate(["A", "B", "C"]):
        fp = os.path.join(TAB, f"cv_{oc}.csv")
        if not os.path.exists(fp):
            continue
        f = pd.read_csv(fp)
        cm = json.load(open(os.path.join(RES, f"cv_metrics_{oc}.json")))
        ax.scatter(np.full(len(f), i) + rng_jitter(len(f)), f["auc"], s=16, color=cols[oc], alpha=0.65, lw=0)
        ax.errorbar(i, cm["cv_mean_auc"], yerr=cm["cv_sd_auc"], fmt="_", ms=18, color="black",
                    elinewidth=1.4, capsize=4, zorder=5)
        ax.text(i + 0.13, cm["cv_mean_auc"], f"{cm['cv_mean_auc']:.3f}", fontsize=7.5, va="center")
    ax.set_xticks(range(3)); ax.set_xticklabels([names[o] for o in ["A", "B", "C"]], fontsize=8.3)
    ax.set_ylabel("AUC at 5 years, held-out folds")
    ax.axhline(0.5, color=GREY, ls=":", lw=0.7)
    fig.tight_layout()
    save(fig, "fig3_cv")

def rng_jitter(n, seed=3):
    return np.random.default_rng(seed).uniform(-0.09, 0.09, n)

if __name__ == "__main__":
    fig1()
    fig2()
    try: fig3()
    except Exception as e: print("fig3 skipped:", e)
    try: fig4()
    except Exception as e: print("fig4 skipped:", e)
    fig5()
    try: fig6()
    except Exception as e: print("fig6 skipped:", e)
    try: fig7()
    except Exception as e: print("fig7 skipped:", e)
    print("ALL DONE")

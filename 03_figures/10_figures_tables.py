# -*- coding: utf-8 -*-
"""Render analysis figures (pipeline version)."""
import os, sys, json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
RES = r"D:\课题资料\论文\cardio_diabetol\results"
TAB = os.path.join(RES, "tables")
FIG = os.path.join(RES, "figures")
DATA = r"D:\课题资料\论文\cardio_diabetol\data"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False})

def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".tif"), dpi=500, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), dpi=500, bbox_inches="tight")
    plt.close(fig)
    print("saved", name, flush=True)

REN = ["age", "sex", "edu", "married", "bmi", "smoke3", "drink", "active_b",
       "depress_b", "srh_poor", "adl_any", "hibp", "cancre", "lung"]

def load_bl(c):
    b = pd.read_pickle(os.path.join(DATA, f"bl_{c}.pkl"))
    b = b.rename(columns={x + "_f": x for x in REN if x + "_f" in b.columns})
    for x in REN:
        if x in b.columns:
            b[x] = pd.to_numeric(b[x], errors="coerce")
    return b

# ---------- Fig 1 流程图 ----------
def fig1():
    bl = {c: load_bl(c) for c in ["HRS", "SHARE", "ELSA", "CHARLS", "MHAS", "KLoSA"]}
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    rows = []
    for c, b in bl.items():
        n0 = len(b)
        A = len(b[(b["heart"] == 0) & (b["stroke"] == 0)])
        B = len(b[b["diab"] == 0])
        C = len(b[(b["diab"] == 1) & (b["heart"] == 0) & (b["stroke"] == 0)])
        rows.append((c, n0, A, B, C))
    df = pd.DataFrame(rows, columns=["cohort", "N", "A", "B", "C"])
    df2 = df.copy()
    for c in ["N", "A", "B", "C"]:
        df2[c] = df2[c].map(lambda v: f"{v:,}")
    ax.axis("off")
    cols = ["Cohort", "Baseline\n60+", "A\nCVD-free", "B\ndiabetes-free", "C\ndiabetes, CVD-free"]
    tab = ax.table(cellText=df2.values, colLabels=cols, loc="center",
                   cellLoc="center", bbox=[0.02, 0.12, 0.96, 0.72])
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    for (i, j), cell in tab.get_celld().items():
        if i == 0:
            cell.set_facecolor("#e8eef4"); cell.set_text_props(weight="bold")
        cell.set_linewidth(0.5)
        if j == 0:
            cell.set_text_props(ha="left")
    ax.set_title("Analytic samples by cohort and outcome", fontsize=10, pad=14)
    save(fig, "fig1_flow")

# ---------- Fig 2 外验校准 ----------
def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for ax, oc, ttl in zip(axes, ["A", "B"], ["Incident CVD", "Incident diabetes"]):
        m = json.load(open(os.path.join(RES, f"metrics_{oc}.json")))
        pts = []
        for key, sty, lab in [("ML_ext_pooled_pre", "o-", "Before recalibration"),
                              ("ML_ext_pooled_recal", "s--", "After recalibration")]:
            cal = m[key].get("cal", {})
            xs = [v["p"] for v in cal.values()]; ys = [v["y"] for v in cal.values()]
            ax.plot(xs, ys, sty, color="#1a5276" if sty.startswith("o") else "#c0392b",
                    ms=4, lw=1, label=lab)
        lim = max([max(v["p"], v["y"]) for k in ["ML_ext_pooled_pre"] for v in m[k]["cal"].values()] + [0.2])
        ax.plot([0, lim], [0, lim], ":", color="grey", lw=0.8)
        ax.set_xlabel("Predicted 5-year risk")
        ax.set_ylabel("Observed 5-year risk")
        ax.set_title(ttl, fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "fig2_calibration")

# ---------- Fig 3 SHAP ----------
def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    nice = dict(age="Age", sex="Sex (men)", edu="Education", married="Married", bmi="BMI",
                smoke3="Smoking", drink="Alcohol use", active_b="Physical activity",
                depress_b="Elevated depressive symptoms", srh_poor="Poor self-rated health",
                adl_any="Any ADL difficulty", hibp="Hypertension", cancre="Cancer", lung="Chronic lung disease",
                t0="Interval start", t1="Interval end")
    for ax, oc, ttl in zip(axes, ["A", "B"], ["Incident CVD", "Incident diabetes"]):
        fp = os.path.join(TAB, f"shap_importance_{oc}.csv")
        d = pd.read_csv(fp, index_col=0)["mean_abs_shap"]
        d = d.drop([v for v in ["t0", "t1"] if v in d.index]).sort_values().tail(10)
        ax.barh(range(len(d)), d.values, color="#1a5276", height=0.65)
        ax.set_yticks(range(len(d)))
        ax.set_yticklabels([nice.get(i, i) for i in d.index], fontsize=8)
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("mean |SHAP value|")
    fig.tight_layout()
    save(fig, "fig3_shap")

# ---------- Fig 4 g-computation ----------
def fig4():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    labs = {"train_pooled": "Training pool", "ext_pooled": "Pooled validation",
            "CHARLS": "CHARLS", "MHAS": "MHAS", "KLoSA": "KLoSA"}
    mv = {"bmi_18.5-23.9": "BMI to 18.5-23.9", "no_current_smoke": "Current smoking stopped",
          "active": "Physical activity", "no_elev_depress": "Depressive symptoms",
          "combined": "All combined"}
    for ax, oc, ttl in zip(axes, ["A", "B"], ["Incident CVD", "Incident diabetes"]):
        g = pd.read_csv(os.path.join(TAB, f"gcomp_{oc}.csv"))
        y = np.arange(len(g))[::-1]
        for k, (col, lab) in enumerate(mv.items()):
            x = g[col].values * 100
            ax.scatter(x, y + (k - 2) * 0.12, s=14, zorder=3,
                       color=["#1a5276", "#2e86c1", "#7fb3d5", "#e67e22", "#c0392b"][k],
                       label=lab if oc == "A" else None)
        ax.set_yticks(y)
        ax.set_yticklabels([labs.get(v, v) for v in g["pop"]], fontsize=8)
        ax.axvline(0, color="grey", lw=0.7, ls=":")
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("Preventable fraction of 5-year events (%)")
        if oc == "A":
            ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, "fig4_gcomp")

# ---------- Table 1 ----------
def table1():
    rows = []
    for c in ["HRS", "SHARE", "ELSA", "CHARLS", "MHAS", "KLoSA"]:
        b = load_bl(c)
        n = len(b)
        age = b["age"]
        rows.append({
            "cohort": c, "N": n,
            "age_mean": round(age.mean(), 1),
            "women_pct": round(100 * (b["sex"] == 0).mean(), 1),
            "edu_low_pct": round(100 * (b["edu"] == 0).mean(), 1),
            "married_pct": round(100 * (b["married"] == 1).mean(), 1),
            "bmi_mean": round(b["bmi"].mean(), 1),
            "current_smoke_pct": round(100 * (b["smoke3"] == 2).mean(), 1),
            "hypertension_pct": round(100 * (b["hibp"] == 1).mean(), 1),
            "diabetes_pct": round(100 * (b["diab"] == 1).mean(), 1),
            "cvd_pct": round(100 * ((b["heart"] == 1) | (b["stroke"] == 1)).mean(), 1),
            "depress_pct": round(100 * (b["depress_b"] == 1).mean(), 1),
            "median_fu": round(b["t_cens"].median(), 0),
        })
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB, "table1_baseline.csv"), index=False)
    return t

# ---------- docx 三线表 ----------
def three_line(docx_path, title, header, rows, note=None, widths=None):
    from docx import Document
    from docx.shared import Pt, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    doc = Document()
    doc.add_heading(title, level=1)
    tb = doc.add_table(rows=1 + len(rows), cols=len(header))
    tb.style = "Table Grid"
    tb.style = doc.styles["Normal"].font and tb.style
    # 去掉竖线: 手动设边框由格式模板处理, 此处用简单三线表
    for j, h in enumerate(header):
        cell = tb.rows[0].cells[j]
        cell.text = str(h)
        for p in cell.paragraphs:
            for r in p.runs:
                r.font.bold = True
                r.font.size = Pt(9)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            cell = tb.rows[i + 1].cells[j]
            cell.text = str(v)
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
    if note:
        doc.add_paragraph(note)
    doc.save(docx_path)
    print("saved", docx_path, flush=True)

def tables_docx():
    t1 = table1()
    hdr = ["Cohort", "N", "Age", "Women %", "Edu low %", "Married %", "BMI",
           "Current smoking %", "Hypertension %", "Diabetes %", "CVD %",
           "Depressive symptoms %", "Median follow-up, y"]
    rows = []
    for _, r in t1.iterrows():
        rows.append([r["cohort"], r["N"], r["age_mean"], r["women_pct"], r["edu_low_pct"],
                     r["married_pct"], r["bmi_mean"], r["current_smoke_pct"],
                     r["hypertension_pct"], r["diabetes_pct"], r["cvd_pct"],
                     r["depress_pct"], r["median_fu"]])
    three_line(os.path.join(TAB, "table1_baseline.docx"),
               "Table 1. Baseline characteristics of analytic samples (age 60+), by cohort",
               hdr, rows,
               note="Baseline is the first wave at which the participant was 60 years or older with ascertainable "
                    "outcomes (HRS 1992-2020; SHARE 2004-2022; ELSA 2002-2021; CHARLS 2011-2018; MHAS 2015-2021, "
                    "heart disease item from wave 4; KLoSA 2006-2018). Education: three levels. Depressive symptoms: "
                    "cohort-specific instrument at its standard cutoff. CVD: diagnosed heart disease or stroke. "
                    "Values are means or percentages at baseline; median follow-up in years.")
    # Table 2 主性能 (A/B 两结局, ML vs Cox vs Simple)
    nice = {"train": "Training pool", "ext": "External validation"}
    for oc, ocname in [("A", "incident CVD"), ("B", "incident diabetes")]:
        m = json.load(open(os.path.join(RES, f"metrics_{oc}.json")))
        rows = []
        for model, mname in [("ML", "XGBoost competing-risk (CIF)"),
                             ("Cox", "Penalized Cox"), ("Simple", "5-variable Cox")]:
            for split in ["train", "ext"]:
                for coh in (["HRS", "SHARE", "ELSA"] if split == "train" else ["CHARLS", "MHAS", "KLoSA"]):
                    k = f"{model}_{split}_{coh}"
                    v = m.get(k)
                    if not v:
                        continue
                    rows.append([mname, coh, v["n"], v["events"], v.get("auc"), v.get("auprc"),
                                 v.get("brier"), v.get("calib_int"), v.get("calib_slope")])
            kp = m.get(f"ML_{split == 'ext' and 'ext' or 'pooled'}_all")
        # pooled rows
        for k, lab in [("ML_pooled_all", "XGBoost competing-risk (CIF)"), ("ML_ext_pooled_pre", "XGBoost, external pooled (before recalibration)"),
                       ("ML_ext_pooled_recal", "XGBoost, external pooled (after recalibration)")]:
            v = m.get(k)
            if v:
                rows.append([lab, "Pooled", v["n"], v["events"], v.get("auc"), v.get("auprc"),
                             v.get("brier"), v.get("calib_int"), v.get("calib_slope")])
        tno = 2 if oc == "A" else 3
        three_line(os.path.join(TAB, f"table{tno}_main_{oc}.docx"),
                   f"Table {tno}. Model performance at 5 years, outcome {oc} ({ocname})",
                   ["Model", "Cohort", "N", "Events", "AUC", "AUPRC", "Brier", "Calibration intercept", "Calibration slope"],
                   rows,
                   note="Training pool: HRS+SHARE+ELSA pooled. External validation cohorts were scored with frozen models. "
                        "Outcome A: incident CVD (first report of heart disease or stroke) among participants free of both at "
                        "baseline; outcome B: incident diabetes among participants without diagnosed diabetes. Metrics at 5 years "
                        "among participants with informative five-year status. Calibration intercept and slope from logistic "
                        "recalibration of the logit risk; excl5 = proportion lost to follow-up before 5 years without event or death.")

def table3():
    ga = pd.read_csv(os.path.join(TAB, "gcomp_A.csv"))
    gb = pd.read_csv(os.path.join(TAB, "gcomp_B.csv"))
    labs = {"train_pooled": "Training pool", "CHARLS": "CHARLS", "MHAS": "MHAS", "KLoSA": "KLoSA"}
    mv = ["bmi_18.5-23.9", "no_current_smoke", "active", "no_elev_depress", "combined"]
    rows = []
    for ocname, g in [("Incident CVD", ga), ("Incident diabetes", gb)]:
        for _, r in g.iterrows():
            rows.append([ocname, labs.get(r["pop"], r["pop"]), r["n"],
                         f"{100*r['bmi_18.5-23.9']:.1f}", f"{100*r['no_current_smoke']:.1f}",
                         f"{100*r['active']:.1f}", f"{100*r['no_elev_depress']:.1f}",
                         f"{100*r['combined']:.1f}"])
    three_line(os.path.join(TAB, "table4_gcomp.docx"),
               "Table 4. Preventable fraction of five-year events under counterfactual shifts of modifiable factors (%)",
               ["Outcome", "Population", "N", "BMI to 18.5-23.9", "Stop current smoking",
                "Physical activity", "Lower depressive symptoms", "All combined"],
               rows,
               note="Preventable fraction = 1 minus the ratio of mean counterfactual to observed five-year cumulative "
                    "incidence, from the fitted competing-risk model. Shifts: BMI into 18.5-23.9 kg/m2; current smokers "
                    "to former; inactive to active; elevated depressive symptoms to not elevated; all four combined. "
                    "Bootstrap 95% confidence intervals (1,000 resamples) for the combined scenario in the pooled "
                    "validation sample are in Table S5.")

def main():
    table3()
    tables_docx()

if __name__ == "__main__":
    main()

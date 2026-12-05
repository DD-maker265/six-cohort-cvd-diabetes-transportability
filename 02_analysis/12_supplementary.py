# -*- coding: utf-8 -*-
"""Generate supplementary result tables (events and follow-up, variable mapping, fairness, landmark, g-computation confidence intervals)."""
import os, sys, json
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
RES = r"D:\课题资料\论文\cardio_diabetol\results"
TAB = os.path.join(RES, "tables")
DATA = r"D:\课题资料\论文\cardio_diabetol\data"

def three_line(docx_path, title, header, rows, note=None):
    from docx import Document
    from docx.shared import Pt
    doc = Document()
    doc.add_heading(title, level=1)
    tb = doc.add_table(rows=1 + len(rows), cols=len(header))
    tb.style = "Table Grid"
    for j, h in enumerate(header):
        cell = tb.rows[0].cells[j]
        cell.text = str(h)
        for p in cell.paragraphs:
            for r in p.runs:
                r.font.bold = True; r.font.size = Pt(9)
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

REN = ["age", "sex", "edu", "married", "bmi", "smoke3", "drink", "active_b",
       "depress_b", "srh_poor", "adl_any", "hibp", "cancre", "lung"]

def load_bl(c):
    b = pd.read_pickle(os.path.join(DATA, f"bl_{c}.pkl"))
    b = b.rename(columns={x + "_f": x for x in REN if x + "_f" in b.columns})
    for x in REN:
        if x in b.columns:
            b[x] = pd.to_numeric(b[x], errors="coerce")
    return b

def s1():
    rows = []
    for c in ["HRS", "SHARE", "ELSA", "CHARLS", "MHAS", "KLoSA"]:
        b = load_bl(c)
        cvd_free = b[(b["heart"] == 0) & (b["stroke"] == 0)]
        dm_free = b[b["diab"] == 0]
        rows.append({
            "cohort": c, "N_baseline": len(b),
            "A_N": len(cvd_free), "A_events": int(cvd_free["eA"].sum()),
            "A_deaths": int(cvd_free["t_D"].notna().sum()),
            "A_median_fu": round(cvd_free["t_cens"].median(), 0),
            "B_N": len(dm_free), "B_events": int(dm_free["eB"].sum()),
            "B_deaths": int(dm_free["t_D"].notna().sum()),
            "B_median_fu": round(dm_free["t_cens"].median(), 0),
        })
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB, "s2_events_followup.csv"), index=False)
    three_line(os.path.join(TAB, "s2_events_followup.docx"),
               "Supplementary Table S2. Analytic samples, incident events, deaths and follow-up by cohort",
               list(t.columns), t.values.tolist(),
               note="Outcome A (CVD-free sample): participants free of diagnosed heart disease and stroke at baseline, "
                    "incident CVD = first new report of heart disease or stroke at follow-up. Outcome B (diabetes-free): "
                    "participants without diagnosed diabetes at baseline, incident diabetes = first new report. Deaths are "
                    "competing events during the same follow-up. Follow-up in years from personal baseline to event, death "
                    "or last informative wave.")

def s3():
    rows = []
    for oc in ["A", "B"]:
        m = json.load(open(os.path.join(RES, f"metrics_{oc}.json")))
        for k, v in m.get("fairness_ext", {}).items():
            rows.append(dict(outcome=oc, subgroup=k, n=v["n"], events=v["events"], auc=v["auc"]))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB, "s9_fairness.csv"), index=False)
    three_line(os.path.join(TAB, "s9_fairness.docx"),
               "Supplementary Table S9. Five-year AUC by subgroup, pooled external validation",
               ["Outcome", "Subgroup", "N", "Events", "AUC"], t.values.tolist(),
               note="Subgroups: sex_men/women; age bands 60-69, 70-79, 80+; education low/mid/high.")

def s4():
    rows = []
    for oc in ["A", "B"]:
        fp = os.path.join(TAB, f"landmark_{oc}.csv")
        if os.path.exists(fp):
            t = pd.read_csv(fp)
            t.insert(0, "outcome", oc)
            rows.append(t)
    if not rows:
        print("landmark tables not ready"); return
    t = pd.concat(rows, ignore_index=True)
    t.to_csv(os.path.join(TAB, "s4_landmark.csv"), index=False)
    three_line(os.path.join(TAB, "s4_landmark.docx"),
               "Supplementary Table S4. Dynamic (landmark) versus static prediction of events in years 2 to 5",
               list(t.columns), t.values.tolist())

def s5():
    rows = []
    for oc in ["A", "B"]:
        fp = os.path.join(RES, f"gcomp_ci_{oc}.json")
        if os.path.exists(fp):
            ci = json.load(open(fp))
            for k, v in ci.items():
                rows.append(dict(outcome=oc, scenario=k, ci_low=v[0], ci_high=v[1]))
    if not rows:
        print("gcomp CI not ready"); return
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB, "s5_gcomp_ci.csv"), index=False)
    three_line(os.path.join(TAB, "s5_gcomp_ci.docx"),
               "Supplementary Table S5. Preventable fractions, pooled external validation, bootstrap 95% CI (1000 replications)",
               ["Outcome", "Scenario", "2.5%", "97.5%"], t.values.tolist())

def s2():
    m = [["age", "rXagem_b/12 (HRS), rXagey", "harmonised"],
         ["sex", "ragender", "1=men, 2=women"],
         ["education", "raedyrs / raeducl / raeduc_c", "3 levels"],
         ["marital", "rXmstat", "married/partnered vs other"],
         ["BMI", "rXbmi / rXmbmi / KLoSA C105/C107", "most recent carried forward (<=6 y)"],
         ["smoking", "rXsmokev, rXsmoken / KLoSA C116, C117", "never/former/current"],
         ["alcohol", "rXdrink or rXdrink3m (SHARE), rXdrinkl (CHARLS), C122 (KLoSA)", "current use"],
         ["physical activity", "rXvgactx (HRS/SHARE), rXvgactx_e (ELSA; 2-5 scale recoded), rXvgact_c (CHARLS), C108 (KLoSA)", "vigorous activity at least monthly (HRS/SHARE/ELSA); CHARLS 0/1 vigorous; KLoSA = regular exercise at least once a week (construct differs, noted as limitation)"],
         ["depressive symptoms", "rXcesd (HRS), rXeurod (SHARE), rXcesd (ELSA; CESD-8, 0-8), rXcesd10 (CHARLS), rXcesd_m (MHAS), KLoSA C142-151", "cohort-specific cutoff"],
         ["self-rated health", "rXshlt / KLoSA C001", "fair or poor"],
         ["ADL difficulty", "rXadlw (HRS), rXadla (SHARE/ELSA/MHAS), rXadlwa (CHARLS), KLoSA C201-207", "any difficulty"],
         ["hypertension", "rXhibpe / KLoSA C006", "doctor diagnosis"],
         ["cancer", "rXcancre / KLoSA C016", "doctor diagnosis"],
         ["chronic lung disease", "rXlunge / KLoSA C023", "doctor diagnosis; not available in MHAS"],
         ["diabetes (outcome)", "rXdiabe / KLoSA C011", "doctor diagnosis; KLoSA wave 1 asks ever-diagnosed and later waves ask about diagnosis since the previous interview, so status is accumulated within person (running maximum) before use"],
         ["heart disease (outcome)", "rXhearte (rXhrtatte MHAS) / KLoSA C033", "doctor diagnosis"],
         ["stroke (outcome)", "rXstroke / KLoSA C038", "doctor diagnosis"],
         ["death", "rXiwstat=5; KLoSA exit interviews w02-w10 (2008-2024)", "competing event"]]
    t2 = pd.DataFrame(m, columns=["Variable", "Source variables", "Operationalisation"])
    t2.to_csv(os.path.join(TAB, "s1_variables.csv"), index=False, encoding="utf-8-sig")
    three_line(os.path.join(TAB, "s1_variables.docx"),
               "Supplementary Table S1. Variable definitions and sources across cohorts",
               list(t2.columns), t2.values.tolist())

def s6():
    rows = []
    for oc in ["A", "B", "C"]:
        fp = os.path.join(TAB, f"thresholds_{oc}.csv")
        if os.path.exists(fp):
            t = pd.read_csv(fp)
            rows.append(t)
    if not rows:
        print("thresholds not ready"); return
    t = pd.concat(rows, ignore_index=True)
    t.to_csv(os.path.join(TAB, "s3_thresholds.csv"), index=False)
    three_line(os.path.join(TAB, "s3_thresholds.docx"),
               "Supplementary Table S3. Threshold metrics at fixed 10% and 20% cut-points, pooled external validation (before recalibration)",
               list(t.columns), t.values.tolist(),
               note="flagged_pct is the proportion of participants whose predicted five-year risk met or exceeded the cut-point.")

def s7():
    """S8 数据源: 11 输出的 cv_{A,B,C}.csv (折级AUC)"""
    rows = []
    for oc in ["A", "B", "C"]:
        fp = os.path.join(TAB, f"cv_{oc}.csv")
        if not os.path.exists(fp):
            print("cv missing:", oc); continue
        t = pd.read_csv(fp)
        t.insert(0, "outcome", oc)
        rows.append(t)
    if not rows:
        print("no cv data"); return
    t = pd.concat(rows, ignore_index=True)
    t.to_csv(os.path.join(TAB, "s8_pooled_cv.csv"), index=False)
    three_line(os.path.join(TAB, "s8_pooled_cv.docx"),
               "Supplementary Table S8. Cross-validated discrimination within the training pool, by fold",
               list(t.columns), t.values.tolist(),
               note="Outcome A = incident CVD; outcome B = incident diabetes; outcome C = CVD in diabetes. "
                    "Ten folds, participant-level assignment stratified by cohort.")

def s8():
    fp = os.path.join(TAB, "s6_cvd_secspec.csv")
    if not os.path.exists(fp):
        print("s8 not ready"); return
    t = pd.read_csv(fp)
    three_line(os.path.join(TAB, "s6_cvd_secspec.docx"),
               "Supplementary Table S6. Sensitivity analyses: SHARE+ELSA training specification and persistent self-report outcome",
               list(t.columns), t.values.tolist(),
               note="Upper panel: the CVD model refitted on SHARE and ELSA only, motivated by the leave-one-cohort-out result that the HRS contribution did not transfer. Lower panel: incident diabetes in CHARLS redefined as a report that persisted at the next informative wave.")

def s9():
    fp = os.path.join(TAB, "s7_charls_lab.csv")
    if not os.path.exists(fp):
        print("s9 not ready"); return
    t = pd.read_csv(fp)
    three_line(os.path.join(TAB, "s7_charls_lab.docx"),
               "Supplementary Table S7. CHARLS biomarker sensitivity: excluding laboratory-defined diabetes at baseline",
               list(t.columns), t.values.tolist(),
               note="Laboratory-defined diabetes: HbA1c 6.5% or higher or fasting plasma glucose 126 mg/dL or higher. Among CHARLS participants without self-reported diabetes at baseline who had blood measurements, 13.5% met the laboratory definition.")

def s10():
    """S10 (专家④): 六队列统一 QC 审计 — 逐变量原始标签/映射核验"""
    fp = os.path.join(TAB, "qc_spec_labels.csv")
    if not os.path.exists(fp):
        print("s10 not ready"); return
    t = pd.read_csv(fp)
    t = t[["cohort", "variable", "raw_var", "exists", "label", "verdict"]]
    three_line(os.path.join(TAB, "s10_qc_labels.docx"),
               "Supplementary Table S10. Unified quality-control audit: raw source variable, label and mapping verification per cohort",
               list(t.columns), t.values.tolist(),
               note="verdict OK = raw label matched the intended construct automatically; REVIEW = label phrasing "
                    "differed and was manually verified; MISSING = variable absent (ELSA rXmbmi exists only in even "
                    "nurse waves w2-w8; ELSA rXcesd8 did not exist and was corrected to rXcesd). The audit led to two "
                    "corrections (ELSA physical activity, ELSA depressive symptoms) and the KLoSA death-ascertainment "
                    "extension; all results were regenerated.")

def s10b():
    """S10b: 逐变量 pw/bl 缺失率与分布"""
    fp = os.path.join(TAB, "qc_variable_summary.csv")
    if not os.path.exists(fp):
        print("s10b not ready"); return
    t = pd.read_csv(fp)
    three_line(os.path.join(TAB, "s10b_qc_variables.docx"),
               "Supplementary Table S10 (continued). Per-variable person-wave and baseline completeness, distributions and wave coverage",
               list(t.columns), t.values.tolist(),
               note="pw = person-wave level; bl = personal baseline level. wave_coverage lists non-missing counts by wave.")

def s10c():
    """S10c: 逐队纳入排除流程"""
    fp = os.path.join(TAB, "qc_exclusions.csv")
    if not os.path.exists(fp):
        print("s10c not ready"); return
    t = pd.read_csv(fp)
    three_line(os.path.join(TAB, "s10c_qc_exclusions.docx"),
               "Supplementary Table S10 (continued). Cohort inclusion flow: person-wave counts, eligibility and baselines",
               list(t.columns), t.values.tolist(),
               note="elig = age >= 60 with complete diabetes/heart disease/stroke and sex at that wave; "
                    "bl_n = personal baselines (first eligible wave with at least one further informative wave).")

def s12():
    """S12 (专家①): 重校准包 — 池化交叉拟合+跨国LOO (22) 与逐队内部交叉拟合 (30)"""
    parts = []
    fp = os.path.join(TAB, "recal_crossfit.csv")
    if os.path.exists(fp):
        t = pd.read_csv(fp); t.insert(0, "design", "pooled cross-fit and cross-cohort transfer (22)")
        parts.append(t)
    fp = os.path.join(TAB, "recal_percohort.csv")
    if os.path.exists(fp):
        t = pd.read_csv(fp); t.insert(0, "design", "within-cohort cross-fit (30)")
        parts.append(t)
    if not parts:
        print("s12 not ready"); return
    t = pd.concat(parts, ignore_index=True)
    t.to_csv(os.path.join(TAB, "s12_recal_package.csv"), index=False, encoding="utf-8-sig")
    three_line(os.path.join(TAB, "s12_recal_package.docx"),
               "Supplementary Table S12. Recalibration designs: pooled cross-fitting, cross-cohort transfer and within-cohort cross-fitting (all out-of-fold)",
               list(t.columns), t.values.tolist(),
               note="int_only = intercept-only (offset) update; int_slope = intercept plus slope; OOF = out-of-fold "
                    "predictions. CITL = observed minus mean predicted probability (probability scale); ICI = 10-bin "
                    "integrated calibration index. LOO = update fitted in the two other external cohorts and applied "
                    "to the held-out cohort. Within-cohort designs use only that cohort's data (two-fold "
                    "participant-level cross-fitting, five random fold seeds, mean reported).")

def s13():
    """S13 (专家③): KLoSA 分性别核验"""
    fp = os.path.join(TAB, "klosa_sex.csv")
    if not os.path.exists(fp):
        print("s13 not ready"); return
    t = pd.read_csv(fp)
    three_line(os.path.join(TAB, "s13_klosa_sex.docx"),
               "Supplementary Table S13. KLoSA external validation stratified by sex",
               list(t.columns), t.values.tolist(),
               note="Sex coding 1=men, 0=women (KLoSA w01gender1 5=women corrected 2026-10-21). AUC 95% CI from "
                    "1000 participant-level bootstrap replications. Homogeneous performance across sexes indicates "
                    "the coding correction introduced no sex-specific artefact.")

def s14():
    """S11 (专家②): HRS 负迁移包 — 体积匹配消融 + 域分类器 + 20 种子×权重梯度"""
    parts = []
    for oc in ["A", "B"]:
        fp = os.path.join(TAB, f"hrs_ablation_{oc}.csv")
        if os.path.exists(fp):
            t = pd.read_csv(fp)
            if "outcome" not in t.columns:
                t.insert(0, "outcome", oc)
            parts.append(t)
    if os.path.exists(os.path.join(TAB, "hrs_domain.csv")):
        t = pd.read_csv(os.path.join(TAB, "hrs_domain.csv"))
        t.insert(0, "component", "domain classifier (HRS vs European, 5-fold AUC)")
        parts.append(t.rename(columns={"fold": "fold/weight", "auc": "auc"}))
    fp = os.path.join(TAB, "hrs_seeds_gradient_summary.csv")
    if os.path.exists(fp):
        t = pd.read_csv(fp); t.insert(0, "component", "weight gradient (20 seeds)")
        parts.append(t)
    if not parts:
        print("s11 not ready"); return
    t = pd.concat(parts, ignore_index=True)
    t.to_csv(os.path.join(TAB, "s11_negative_transfer.csv"), index=False, encoding="utf-8-sig")
    three_line(os.path.join(TAB, "s11_negative_transfer.docx"),
               "Supplementary Table S11. Negative transfer of the HRS contribution: volume-matched ablation, domain classifier and 20-seed weight gradient",
               list(t.columns), t.values.tolist(),
               note="Upper panel: CVD/diabetes models refitted with SHARE+ELSA, plus HRS, volume-matched, or HRS alone. "
                    "Lower panel: HRS person-period rows weighted 0/25/50/75/100% of unit weight through XGBoost sample "                    "weights, with every training row retained and total development size unchanged (only the 0% "                    "condition removes HRS rows); pooled and per-cohort external AUC. The frozen-pipeline (seed 2026) "                    "primary comparison of 25% versus 0% weight gave a paired difference of -0.0475 "                    "(participant-level bootstrap 95% CI -0.0548 to -0.0402); across-seed means are descriptive "
                    "mean and SD across 20 random seeds. Domain classifier: 16-feature XGBoost separating HRS from "
                    "SHARE+ELSA, 5-fold cross-validated AUC.")

def s15():
    """S14 (专家审计包): 结局C核验/IPCW/重校准机制/折外对照/树数上限/超界单元/SHARE分国"""
    parts = []
    for name, label in [("outcomeC_audit.csv", "outcome C: per-cohort risk vs event rate (Simpson decomposition)"),
                        ("ipcw_klosawindow.csv", "IPCW (Uno) time-dependent AUC and KLoSA window sensitivity"),
                        ("c_recal_audit.csv", "recalibration mechanism audit (Spearman, complement identity)"),
                        ("c_recal_oof.csv", "outcome C recalibration: in-sample vs out-of-fold"),
                        ("tree_cap_sensitivity.csv", "boosting-round cap sensitivity (2000 vs 3000)"),
                        ("p03_violation_impact.csv", "h1+h2>1 cells: correction-rule impact"),
                        ("share_country_auc.csv", "SHARE country-level AUC (descriptive, in-sample)")]:
        fp = os.path.join(TAB, name)
        if os.path.exists(fp):
            t = pd.read_csv(fp); t.insert(0, "component", label); parts.append(t)
    if not parts:
        print("s14 audits not ready"); return
    t = pd.concat(parts, ignore_index=True)
    t.to_csv(os.path.join(TAB, "s14_expert_audits.csv"), index=False, encoding="utf-8-sig")
    three_line(os.path.join(TAB, "s14_expert_audits.docx"),
               "Supplementary Table S14. Additional audits: outcome C decomposition, IPCW AUC, recalibration mechanism, out-of-fold recalibration, tree-cap sensitivity and boundary cells",
               list(t.columns), t.values.tolist(),
               note="Components: pooled outcome C shows case-mix misalignment (mean predicted risk runs opposite to "
                    "observed rates between cohorts); IPCW AUC uses the Uno estimator with competing deaths handled "
                    "as censored; the recalibration mechanism audit shows the negative fitted slope and the exact "
                    "complement identity for outcome C; out-of-fold recalibration used 5x2-fold participant-level "
                    "cross-fitting; the tree-cap analysis raised the boosting limit from 2,000 to 3,000 for the "
                    "selected configuration; boundary cells are person-band predictions with raw cause-specific "
                    "hazard sum above one (3 of 987,393; one development participant).")


def s14_legacy():
    """S14 (专家②): HRS 多随机种子 × 权重梯度 (保留独立明细表)"""
    fp = os.path.join(TAB, "hrs_seeds_gradient_summary.csv")
    if not os.path.exists(fp):
        print("s14 not ready (31 pending)"); return
    t = pd.read_csv(fp)
    three_line(os.path.join(TAB, "s14_hrs_gradient.docx"),
               "Supplementary Table S14. HRS training weight gradient across 20 random seeds",
               list(t.columns), t.values.tolist(),
               note="HRS person-period rows weighted 0% (excluded), 25%, 50%, 75%, 100% (primary specification) of "
                    "unit weight; other training rows weight 1. Mean and SD of pooled external AUC across 20 random "
                    "seeds (initialisation, subsampling and early-stopping split).")

def combined():
    """S1-S14 merge to a single docx"""
    from docx import Document
    from docx.shared import Pt
    doc = Document()
    doc.add_heading("Supplementary Tables S1-S14 (S10 in three parts)", level=1)
    files = [("S1. Variable definitions and sources across cohorts", "s1_variables.csv", None),
             ("S2. Analytic samples, incident events, deaths and follow-up by cohort", "s2_events_followup.csv",
              "Outcome A (CVD-free sample): participants free of diagnosed heart disease and stroke at baseline; incident CVD = first new report at follow-up. Outcome B (diabetes-free): participants without diagnosed diabetes at baseline. Deaths are competing events. Follow-up in years."),
             ("S9. Five-year AUC by subgroup, pooled external validation", "s9_fairness.csv",
              "Subgroups: sex_men/women; age bands 60-69, 70-79, 80+; education low/mid/high."),
             ("S4. Dynamic (landmark) versus static prediction of events in years 2 to 5", "s4_landmark.csv",
              "Outcome A = incident CVD; outcome B = incident diabetes; static = baseline covariates; dynamic = covariates updated at each band start."),
             ("S5. Preventable fractions, pooled external validation, bootstrap 95% CI", "s5_gcomp_ci.csv",
              "Combined = all four modifiable factors shifted simultaneously."),
             ("S6. Threshold metrics at fixed 10% and 20% cut-points, pooled external validation", "s3_thresholds.csv",
              "flagged_pct = proportion of participants whose predicted five-year risk met or exceeded the cut-point; before recalibration."),
             ("S8. Pooled six-cohort model, ten-fold cross-validation (sensitivity)", "s8_pooled_cv.csv",
              "All six cohorts pooled for training; folds at participant level stratified by cohort. Comparison only; primary design keeps CHARLS, MHAS and KLoSA fully external."),
             ("S6. SHARE+ELSA training specification and persistent self-report outcome", "s6_cvd_secspec.csv",
              "Upper panel: CVD model refitted on SHARE and ELSA only. Lower panel: CHARLS incident diabetes requiring the report to persist at the next informative wave."),
             ("S7. CHARLS biomarker sensitivity: excluding laboratory-defined diabetes at baseline", "s7_charls_lab.csv",
              "Laboratory-defined diabetes: HbA1c 6.5% or higher or fasting plasma glucose 126 mg/dL or higher; 13.5% of self-report-negative participants with blood measurements met the definition."),
             ("S10. Unified quality-control audit: raw source variable, label and mapping verification", "qc_spec_labels.csv",
              "verdict OK = raw label matched the intended construct; REVIEW = manually verified; MISSING = variable absent (ELSA measured BMI exists only in even nurse waves; ELSA rXcesd8 corrected to rXcesd)."),
             ("S10 (continued). Per-variable completeness, distributions and wave coverage", "qc_variable_summary.csv",
              "pw = person-wave level; bl = personal baseline level."),
             ("S10 (continued). Cohort inclusion flow", "qc_exclusions.csv",
              "elig = age >= 60 with complete diabetes/heart disease/stroke and sex at that wave."),
             ("S12. Recalibration designs: pooled cross-fitting, cross-cohort transfer and within-cohort cross-fitting", "s12_recal_package.csv",
              "int_only = offset update, int_slope = intercept plus slope; OOF = out-of-fold; LOO = fitted in two external cohorts, applied to the held-out cohort."),
             ("S13. KLoSA external validation stratified by sex", "klosa_sex.csv",
              "AUC 95% CI from 1000 participant-level bootstrap replications; sex coding corrected 2026-10-21."),
             ("S11. Negative transfer: volume-matched ablation, domain classifier and 20-seed weight gradient", "s11_negative_transfer.csv",
              "HRS rows weighted 0/25/50/75/100% of unit weight; 20 random seeds per weight."),
             ("S14. Additional audits: outcome C decomposition, IPCW AUC, recalibration mechanism, out-of-fold recalibration, tree-cap sensitivity, boundary cells", "s14_expert_audits.csv",
              "See component labels within the table.")]
    for title, csv, note in files:
        fp = os.path.join(TAB, csv)
        if not os.path.exists(fp):
            print("skip", csv); continue
        t = pd.read_csv(fp)
        doc.add_heading(title, level=2)
        tb = doc.add_table(rows=1 + len(t), cols=len(t.columns))
        tb.style = "Table Grid"
        for j, h in enumerate(t.columns):
            c = tb.rows[0].cells[j]; c.text = str(h)
            for pp in c.paragraphs:
                for rr in pp.runs:
                    rr.font.bold = True; rr.font.size = Pt(8)
        for i, row in enumerate(t.values.tolist()):
            for j, v in enumerate(row):
                c = tb.rows[i + 1].cells[j]; c.text = str(v)
                for pp in c.paragraphs:
                    for rr in pp.runs:
                        rr.font.size = Pt(8)
        if note:
            pp = doc.add_paragraph(); rr = pp.add_run("Note: " + note); rr.font.size = Pt(8.5)
    out = os.path.join(RES, "supplementary_tables.docx")
    doc.save(out)
    print("saved", out)

if __name__ == "__main__":
    s1(); s2(); s3(); s4(); s5(); s6(); s7(); s8(); s9()
    s10(); s10b(); s10c(); s14(); s12(); s13(); s15()
    combined()
    print("DONE")

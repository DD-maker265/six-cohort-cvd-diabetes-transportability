# -*- coding: utf-8 -*-
"""Variable-level quality control: definitions, raw-label mapping verification, and per-variable availability and distributions."""
import os, sys
import pandas as pd
import numpy as np
import pyreadstat

sys.stdout.reconfigure(encoding="utf-8")
BASE = r"D:\课题资料\论文\global_aging\harmonized"
DATA = r"D:\课题资料\论文\cardio_diabetol\data"
RES = r"D:\课题资料\论文\cardio_diabetol\results"
TAB = os.path.join(RES, "tables")

# ---- 逐队 spec (与 06_build_cohorts.py 一一对应, 含 2026-10-21 ELSA vgactx_e 修复) ----
SPEC = {
    "HRS": dict(fp=os.path.join(BASE, "HRS", "RAND", "randhrs1992_2022v1.dta"), id="hhidpn",
                raw=dict(age="r1agem_b", diab="r1diabe", heart="r1hearte", stroke="r1stroke",
                         hibp="r1hibpe", cancre="r1cancre", lung="r1lunge", bmi="r1bmi",
                         smokev="r1smokev", smoken="r1smoken", drink="r1drink", mstat="r1mstat",
                         srh="r1shlt", adl="r1adlw", dead="r1iwstat", activ="r7vgactx",
                         depress="r2cesd", sex="ragender", edu="raedyrs")),
    "SHARE": dict(fp=os.path.join(BASE, "SHARE", "gh", "GH_SHARE_g_rel9-0-0_ALL_datasets_stata",
                                  "GH_SHARE_g.dta"), id="mergeid",
                  raw=dict(age="r1agey", diab="r1diabe", heart="r1hearte", stroke="r1stroke",
                           hibp="r1hibpe", cancre="r1cancre", lung="r1lunge", bmi="r1bmi",
                           smokev="r1smokev", smoken="r1smoken", drink="r1drink3m", mstat="r1mstat",
                           srh="r1shlt", adl="r1adla", dead="r1iwstat", activ="r1vgactx",
                           depress="r1eurod", sex="ragender", edu="raeducl")),
    "ELSA": dict(fp=os.path.join(BASE, "ELSA", "data", "UKDA-5050-stata", "stata", "stata13_se",
                                 "gh_elsa_h.dta"), id="idauniq",
                 raw=dict(age="r1agey", diab="r1diabe", heart="r1hearte", stroke="r1stroke",
                          hibp="r1hibpe", cancre="r1cancre", lung="r1lunge", bmi="r1mbmi",
                          smokev="r1smokev", smoken="r1smoken", drink="r1drink", mstat="r1mstat",
                          srh="r1shlt", adl="r1adla", dead="r1iwstat", activ="r1vgactx_e",
                          depress="r1cesd8", sex="ragender", edu="raeducl")),
    "CHARLS": dict(fp=os.path.join(BASE, "Charls", "H_CHARLS_D", "H_CHARLS_D_Data.dta"), id="ID",
                   raw=dict(age="r1agey", diab="r1diabe", heart="r1hearte", stroke="r1stroke",
                            hibp="r1hibpe", cancre="r1cancre", lung="r1lunge", bmi="r1mbmi",
                            smokev="r1smokev", smoken="r1smoken", drink="r1drinkl", mstat="r1mstat",
                            srh="r1shlt", adl="r1adlwa", dead="r1iwstat", activ="r1vgact_c",
                            depress="r1cesd10", sex="ragender", edu="raeduc_c")),
    "MHAS": dict(fp=os.path.join(BASE, "MHAS", "H_MHAS_d.dta"), id="unhhidnp",
                 raw=dict(age="r1agey", diab="r1diabe", heart="r4hrtatte", stroke="r1stroke",
                          hibp="r1hibpe", cancre="r1cancre", bmi="r1bmi",
                          smokev="r1smokev", smoken="r1smoken", drink="r1drink", mstat="r1mstat",
                          srh="r1shlt", adl="r1adla", dead="r1iwstat",
                          depress="r1cesd_m", sex="ragender", edu="raedyrs")),
    "KLoSA": dict(fp=os.path.join(BASE, "KLoSA", "main", "w01_e.dta"), id="pid",
                  raw=dict(hibp="w01C006", diab="w01C011", cancre="w01C016", lung="w01C023",
                           heart="w01C033", stroke="w01C038", active="w01C108",
                           smokev="w01C116", smoken="w01C117", drink="w01C122", srh="w01C001",
                           depress="w01C142", adl="w01C201", bmi_w="w01C105", bmi_h="w01C107",
                           sex="w01gender1", edu="w01A003", mar="w01A006", byear="w01year1")),
}

# 语义关键词 (小写包含匹配; 命中=OK, 否则 REVIEW)
KEY = {
    "age": ("age",), "diab": ("diabet",), "heart": ("heart",), "stroke": ("stroke",),
    "hibp": ("hypertens", "blood pressure"), "cancre": ("cancer",), "lung": ("lung",),
    "bmi": ("bmi", "body mass", "weight"), "smokev": ("ever smoke", "smoked"),
    "smoken": ("now smoke", "currently", "smok"), "drink": ("drink", "alcohol"),
    "mstat": ("marital",), "srh": ("health",), "adl": ("adl", "activities of daily"),
    "dead": ("status", "alive", "interview"), "activ": ("vigor", "physical activ"),
    "depress": ("cesd", "depress", "euro-d"), "sex": ("sex", "gender"),
    "edu": ("educ", "school", "isced"), "active": ("vigor", "activ"),
    "bmi_w": ("weight",), "bmi_h": ("height",), "mar": ("marri",), "byear": ("year of birth", "birth"),
}

# pw 层各列的分析语义类型: 连续=mean/SD, 其余=类别计数
CONT = {"age", "bmi", "depress", "chrn", "edu"}
rows_lbl, rows_var, rows_exc = [], [], []
for coh, sp in SPEC.items():
    print(f"=== {coh} ===", flush=True)
    _, meta = pyreadstat.read_dta(sp["fp"], metadataonly=True,
                                  encoding="latin1" if coh == "KLoSA" else None)
    names = set(meta.column_names)
    lab_of = dict(zip(meta.column_names, meta.column_labels))
    # (a) 标签对照
    for std, rv in sp["raw"].items():
        exists = rv in names
        label = str(lab_of.get(rv, "")) if exists else ""
        kws = KEY.get(std, ())
        low = label.lower()
        verdict = "OK" if exists and any(k in low for k in kws) else ("MISSING" if not exists else "REVIEW")
        rows_lbl.append(dict(cohort=coh, variable=std, raw_var=rv, exists=exists,
                             label=label[:120], verdict=verdict))
        if verdict != "OK":
            print(f"  [!] {std} <- {rv}: exists={exists} label={label[:80]} verdict={verdict}", flush=True)
    # (b) pw/bl 分布
    pw = pd.read_pickle(os.path.join(DATA, f"pw_{coh}.pkl"))
    bl = pd.read_pickle(os.path.join(DATA, f"bl_{coh}.pkl"))
    bl = bl.rename(columns={c + "_f": c for c in ["bmi", "smoke3", "drink", "active_b",
                                                   "depress_b", "srh_poor", "adl_any",
                                                   "hibp", "cancre", "lung"]})
    bl_feat = {c: c for c in ["age", "sex", "edu", "married", "bmi", "chrn", "smoke3", "drink",
                              "active_b", "depress_b", "srh_poor", "adl_any", "hibp",
                              "cancre", "lung", "diab", "heart", "stroke"]}
    def dist(v):
        v = v.dropna()
        if len(v) == 0:
            return "all-missing"
        if v.name in CONT or not (v.dropna().isin([0, 1]).all() and v.nunique() <= 6):
            try:
                q1, q3 = v.quantile([0.25, 0.75])
                return f"{v.mean():.2f}±{v.std():.2f} [{q1:.1f}-{q3:.1f}]"
            except Exception:
                pass
        vc = v.value_counts().head(4)
        return "; ".join(f"{k}×{c}" for k, c in vc.items()) + (f"; +{v.nunique()-4}级" if v.nunique() > 4 else "")
    for c in sorted(set(list(pw.columns))):
        if c in ("cohort",):
            continue
        v = pd.to_numeric(pw[c], errors="coerce")
        cov = v.notna().groupby(pw["wave"]).sum()
        cov_s = "|".join(f"{int(k)}:{int(n)}" for k, n in cov.items() if n > 0)
        rows_var.append(dict(level="pw", cohort=coh, variable=c, n=int(len(v)),
                             n_nonmissing=int(v.notna().sum()),
                             miss_pct=round(float(v.isna().mean() * 100), 1),
                             distribution=dist(v.rename(c)), wave_coverage=cov_s))
    for c in sorted(bl_feat):
        if c not in bl.columns:
            rows_var.append(dict(level="bl", cohort=coh, variable=c, n=int(len(bl)),
                                 n_nonmissing=0, miss_pct=100.0, distribution="absent", wave_coverage=""))
            continue
        v = pd.to_numeric(bl[c], errors="coerce")
        rows_var.append(dict(level="bl", cohort=coh, variable=c, n=int(len(v)),
                             n_nonmissing=int(v.notna().sum()),
                             miss_pct=round(float(v.isna().mean() * 100), 1),
                             distribution=dist(v.rename(c)), wave_coverage=""))
    # (c) 纳入流程
    pw2 = pw.copy()
    pw2["age"] = pd.to_numeric(pw2["age"], errors="coerce")
    for c in ["diab", "heart", "stroke", "sex"]:
        pw2[c] = pd.to_numeric(pw2[c], errors="coerce")
    n_ids = pw2["id"].nunique()
    n60 = int((pw2["age"] >= 60).sum())
    elig = pw2[(pw2["age"] >= 60) & pw2[["diab", "heart", "stroke", "sex"]].notna().all(axis=1)]
    n_elig_rows, n_elig_ids = len(elig), elig["id"].nunique()
    rows_exc.append(dict(cohort=coh, pw_rows=int(len(pw2)), pw_ids=n_ids,
                         rows_age60=n60, elig_rows=n_elig_rows, elig_ids=n_elig_ids,
                         bl_n=int(len(bl)),
                         bl_minus_elig=int(len(bl) - n_elig_ids)))

pd.DataFrame(rows_lbl).to_csv(os.path.join(TAB, "qc_spec_labels.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(rows_var).to_csv(os.path.join(TAB, "qc_variable_summary.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(rows_exc).to_csv(os.path.join(TAB, "qc_exclusions.csv"), index=False, encoding="utf-8-sig")
print("\n--- exclusions ---")
print(pd.DataFrame(rows_exc).to_string(index=False))
print("DONE 33")

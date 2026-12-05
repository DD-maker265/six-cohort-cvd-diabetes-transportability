# -*- coding: utf-8 -*-
"""Aggregate variable quality-control summaries for the harmonised analysis set."""
import os
import sys
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
DATA = r"D:\课题资料\论文\cardio_diabetol\data"
RES = r"D:\课题资料\论文\cardio_diabetol\results"

ID_LIKE = {"id", "wave", "pid", "mergeid", "unhhidnp", "idauniq", "hhidpn"}
CONT = {"age", "bmi", "depress", "chrn", "edu"}


def dist_pair(v, name, is_bmi=False):
    v = v.dropna()
    if len(v) == 0:
        return "all-missing", "all-missing"
    def fmt(vals):
        if len(vals) == 0:
            return "no valid values"
        q1, q3 = vals.quantile([0.25, 0.75])
        return f"{vals.mean():.2f}\u00b1{vals.std():.2f} [{q1:.1f}-{q3:.1f}]"
    raw = fmt(v)
    cl = v[v >= 0]
    if is_bmi:
        cl = cl[(cl >= 12) & (cl <= 60)]
    return raw, fmt(cl)


rows = []
for coh in ["HRS", "SHARE", "ELSA", "CHARLS", "MHAS", "KLoSA"]:
    pw = pd.read_pickle(os.path.join(DATA, f"pw_{coh}.pkl"))
    bl = pd.read_pickle(os.path.join(DATA, f"bl_{coh}.pkl"))
    bl = bl.rename(columns={c + "_f": c for c in ["bmi", "smoke3", "drink", "active_b",
                                                   "depress_b", "srh_poor", "adl_any",
                                                   "hibp", "cancre", "lung"]})
    for c in sorted(set(list(pw.columns))):
        lc = c.lower()
        if c in ("cohort",) or lc in ID_LIKE or lc.endswith("_id"):
            continue
        v = pd.to_numeric(pw[c], errors="coerce")
        cov = v.notna().groupby(pw["wave"]).sum()
        cov_s = "|".join(f"{int(k)}:{int(n)}" for k, n in cov.items() if n > 0)
        raw, cln = dist_pair(v, c, is_bmi=(c == "bmi"))
        rows.append(dict(level="pw", cohort=coh, variable=c, n=int(len(v)),
                         n_nonmissing=int(v.notna().sum()),
                         miss_pct=round(float(v.isna().mean() * 100), 1),
                         dist_raw=raw, dist_clean=cln, wave_coverage=cov_s))
    bl_feat = ["age", "sex", "edu", "married", "bmi", "chrn", "smoke3", "drink",
               "active_b", "depress_b", "srh_poor", "adl_any", "hibp", "cancre",
               "lung", "diab", "heart", "stroke"]
    for c in bl_feat:
        if c not in bl.columns:
            rows.append(dict(level="bl", cohort=coh, variable=c, n=int(len(bl)),
                             n_nonmissing=0, miss_pct=100.0,
                             dist_raw="absent", dist_clean="absent", wave_coverage=""))
            continue
        v = pd.to_numeric(bl[c], errors="coerce")
        raw, cln = dist_pair(v, c, is_bmi=(c == "bmi"))
        rows.append(dict(level="bl", cohort=coh, variable=c, n=int(len(v)),
                         n_nonmissing=int(v.notna().sum()),
                         miss_pct=round(float(v.isna().mean() * 100), 1),
                         dist_raw=raw, dist_clean=cln, wave_coverage=""))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "tables", "qc_variable_summary_v2.csv"),
          index=False, encoding="utf-8-sig")
chk = df[(df.level == "pw") & (df.variable == "bmi") & (df.cohort.isin(["CHARLS", "ELSA"]))]
chk2 = df[(df.level == "pw") & (df.variable == "raeducl") & (df.cohort == "ELSA")]
print(chk[["cohort", "dist_raw", "dist_clean"]].to_string())
print(chk2[["cohort", "dist_raw", "dist_clean"]].to_string())
print("saved qc_variable_summary_v2.csv")

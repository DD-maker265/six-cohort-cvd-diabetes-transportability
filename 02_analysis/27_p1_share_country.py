# -*- coding: utf-8 -*-
"""SHARE country-level decomposition of external performance."""
import os, sys
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
import pyreadstat

sys.stdout.reconfigure(encoding="utf-8")
DATA = r"D:\课题资料\论文\cardio_diabetol\data"
RES = r"D:\课题资料\论文\cardio_diabetol\results"
TAB = os.path.join(RES, "tables")

GH = r"D:\课题资料\论文\global_aging\harmonized\SHARE\gh\GH_SHARE_g_rel9-0-0_ALL_datasets_stata\GH_SHARE_g.dta"
df, _ = pyreadstat.read_dta(GH, usecols=["mergeid", "country"])
df = df.rename(columns={"country": "cntry"})
df["mergeid"] = df["mergeid"].astype(str).str.strip()

rows = []
for oc in ["A", "B"]:
    pred = pd.read_pickle(os.path.join(RES, f"pred_{oc}.pkl"))
    p = pred[pred.cohort == "SHARE"].copy()
    p["mergeid"] = p["id"].astype(str).str.strip()
    b = pd.read_pickle(os.path.join(DATA, "bl_SHARE.pkl"))
    b["mergeid"] = b["id"].astype(str).str.strip()
    ev_col, t_col = ("eA", "t_A") if oc == "A" else ("eB", "t_B")
    p2 = b[["mergeid", ev_col, "t_cens", t_col]].merge(
        p[["mergeid", "risk_ml"]], on="mergeid", how="inner")
    m = ((p2[t_col].notna() & (p2[t_col] <= 5)) | (p2["t_cens"] >= 5))
    p2 = p2.merge(df[["mergeid", "cntry"]], on="mergeid", how="left")
    g2 = p2[(p2[t_col].notna() & (p2[t_col] <= 5)) | (p2["t_cens"] >= 5)]
    g2 = g2[g2.cntry.notna()]
    print(f"outcome {oc}: 国家匹配率 {g2.cntry.notna().mean():.1%}, 国家数 {g2.cntry.nunique()}")
    for c, gg in g2.groupby("cntry", observed=True):
        yy = ((gg[t_col] <= 5) & (gg[ev_col] == 1)).astype(int)
        if len(gg) < 300 or yy.sum() < 30:
            continue
        auc = roc_auc_score(yy, gg.risk_ml)
        rows.append(dict(outcome=oc, country=c, n=len(gg), events=int(yy.sum()),
                         auc=round(auc, 3)))

out = pd.DataFrame(rows).sort_values(["outcome", "auc"])
out.to_csv(os.path.join(TAB, "share_country_auc.csv"), index=False, encoding="utf-8-sig")
print(out.to_string(index=False))
print("DONE 27")

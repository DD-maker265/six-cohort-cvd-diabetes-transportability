# -*- coding: utf-8 -*-
"""Volume-matched HRS ablation (SHARE and ELSA subsampled to matched training size)."""
import os, sys, json
import importlib.util
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE, "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)
FEATS = m8.FEATS
SEED = 2026
RES = r"D:\课题资料\论文\cardio_diabetol\results"
TAB = os.path.join(RES, "tables")

bl = m8.load()
CONT = ["age", "bmi", "bmi_change", "chrn", "edu"]

def smd(a, b):
    a, b = pd.to_numeric(a, errors="coerce").dropna(), pd.to_numeric(b, errors="coerce").dropna()
    if len(a) < 2 or len(b) < 2:
        return np.nan
    s = np.sqrt((a.var() + b.var()) / 2)
    return abs(a.mean() - b.mean()) / s if s > 0 else 0.0

def build_rows(pop):
    return m8.person_period(pop.reset_index(drop=True))

for oc in ["A", "B"]:
    print(f"########## Outcome {oc} ##########", flush=True)
    pop = m8.model_pop(bl, oc).dropna(subset=["t_cens"])
    ext = pop[pop.cohort.isin(m8.EXT)].reset_index(drop=True)
    m_inf = ((ext["t_ev"].notna() & (ext["t_ev"] <= m8.H)) |
             (ext["t_D"].notna() & (ext["t_D"] <= m8.H)) |
             (ext["t_cens"] >= m8.H))
    d_ext = ext[m_inf].copy()
    y_ext = ((d_ext["t_ev"] <= m8.H) & (d_ext["event"] == 1)).astype(float)
    m_inf_tr = ((pop["t_ev"].notna() & (pop["t_ev"] <= m8.H)) |
                (pop["t_D"].notna() & (pop["t_D"] <= m8.H)) |
                (pop["t_cens"] >= m8.H))
    d_tr_all = pop[m_inf_tr]

    se = pop[pop.cohort.isin(["SHARE", "ELSA"])].reset_index(drop=True)
    hrs = pop[pop.cohort == "HRS"].reset_index(drop=True)

    variants = {}
    variants["S+E (ref)"] = se
    variants["S+E+HRS"] = pop[pop.cohort.isin(["HRS", "SHARE", "ELSA"])].reset_index(drop=True)
    # 体积匹配: S+E 降采样至 |S+E|行-|HRS|行, 再加 HRS 全量 (总行数 ~ S+E)
    rng = np.random.default_rng(SEED)
    rows_se = len(build_rows(se))
    rows_hrs = len(build_rows(hrs))
    f = min(0.9, rows_hrs / max(rows_se, 1))          # S+E 保留 (1-f) 使总行数 ~ S+E
    se_ids = se["id_u"].unique()   # 人级子采样用复合 ID (专家 P1-1)
    drop_ids = set(rng.choice(se_ids, size=int(len(se_ids) * f), replace=False))
    se_sub = se[~se["id_u"].isin(drop_ids)].reset_index(drop=True)
    variants["vol-matched: S+Esub+HRS"] = pd.concat([se_sub, hrs], ignore_index=True)
    variants["HRS alone"] = hrs

    rows = []
    for name, tr in variants.items():
        pp = build_rows(tr)
        m1, m2 = m8.fit_xgb(pp, FEATS)
        risk = m8.cif5(m1, m2, d_ext, FEATS)
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y_ext, risk)
        rows.append(dict(outcome=oc, train=name, n_rows=len(pp), ext_auc=round(float(auc), 3)))
        print(f"  [{oc}] {name}: rows={len(pp)}, pooled ext AUC={auc:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(TAB, f"hrs_ablation_{oc}.csv"), index=False)

# ---------- SMD 表 ----------
rows = []
EXT_POOL = bl[bl.cohort.isin(m8.EXT)]
for feat in FEATS:
    for ref_name, ref in [("vs_pooled_ext", EXT_POOL), ("vs_SE", bl[bl.cohort.isin(["SHARE", "ELSA"])])]:
        h = bl[bl.cohort == "HRS"][feat]
        rows.append(dict(feature=feat, comparison=ref_name,
                         smd=round(smd(h, ref[feat]), 3)))  # 2026-10-21 修复: 此前误传整个 DataFrame, to_numeric 必崩
pd.DataFrame(rows).to_csv(os.path.join(TAB, "hrs_smd.csv"), index=False)
print("SMD saved")

# ---------- 域分类器 ----------
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_predict
tr = bl[bl.cohort.isin(["HRS", "SHARE", "ELSA"])].reset_index(drop=True)
X = tr[FEATS].astype(float)
ydom = (tr.cohort == "HRS").astype(int)
clf = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.1, n_jobs=8,
                    random_state=SEED, eval_metric="logloss", tree_method="hist")
from sklearn.model_selection import cross_val_score
aucs = cross_val_score(clf, X, ydom, cv=5, scoring="roc_auc")
pd.DataFrame(dict(fold=range(1, 6), auc=aucs.round(3))).to_csv(
    os.path.join(TAB, "hrs_domain.csv"), index=False)
print("域分类器 5折 AUC:", [round(a, 3) for a in aucs], "mean=", round(aucs.mean(), 3))
print("DONE 25")

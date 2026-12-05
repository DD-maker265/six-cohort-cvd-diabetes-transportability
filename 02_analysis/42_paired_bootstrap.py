# -*- coding: utf-8 -*-
"""Paired participant-level bootstrap for HRS weight comparisons, outcome A."""
import os
import sys
import json
import importlib.util
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = r"D:\课题资料\论文\cardio_diabetol\results"
DATA = r"D:\课题资料\论文\cardio_diabetol\data"
H = 5.0

spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE, "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)
FEATS = m8.FEATS
bp = json.load(open(os.path.join(DATA, "best_params.json")))["best_cfg"]


def fit_weighted(pp, feats, seed, w):
    """与 31/08 同协议: 参与者级 10% 早停集 + 两阶段全量重拟合; HRS 行 sample_weight=w"""
    common = dict(n_estimators=2000, max_depth=4, learning_rate=0.03,
                  subsample=0.8, colsample_bytree=0.7, min_child_weight=50,
                  eval_metric="logloss", n_jobs=8, random_state=seed, tree_method="hist",
                  early_stopping_rounds=50)
    X = pp[feats + ["t0", "t1"]].values.astype(float)
    rs = np.random.default_rng(seed)
    if w == 0.0:
        pp_use = pp.loc[~pp["_is_hrs"]].reset_index(drop=True)
        sw = None
        uids = pp_use["pid"].unique()
    else:
        pp_use = pp
        sw = np.where(pp["_is_hrs"].values, w, 1.0)
        uids = pp["pid"].unique()
    eids = set(rs.choice(uids, size=int(round(0.10 * len(uids))), replace=False))
    m = pp_use["pid"].isin(eids).values
    assert set(pp_use.loc[m, "pid"]).isdisjoint(set(pp_use.loc[~m, "pid"]))
    Xu = pp_use[feats + ["t0", "t1"]].values.astype(float)
    Xv, yv1, yv2 = Xu[m], pp_use.y_event.values[m], pp_use.y_death.values[m]
    m1 = XGBClassifier(**common)
    m1.fit(Xu, pp_use.y_event, sample_weight=sw, eval_set=[(Xv, yv1)], verbose=False)
    m2 = XGBClassifier(**common)
    m2.fit(Xu, pp_use.y_death, sample_weight=sw, eval_set=[(Xv, yv2)], verbose=False)
    b1 = int(getattr(m1, "best_iteration", common["n_estimators"] - 1)) + 1
    b2 = int(getattr(m2, "best_iteration", common["n_estimators"] - 1)) + 1
    c1 = {k: v for k, v in common.items() if k != "early_stopping_rounds"}
    c1["n_estimators"] = b1
    c2 = {k: v for k, v in common.items() if k != "early_stopping_rounds"}
    c2["n_estimators"] = b2
    f1 = XGBClassifier(**c1)
    f1.fit(Xu, pp_use.y_event, sample_weight=sw)
    f2 = XGBClassifier(**c2)
    f2.fit(Xu, pp_use.y_death, sample_weight=sw)
    return f1, f2, b1, b2


bl = m8.load()
pop = m8.model_pop(bl, "A").dropna(subset=["t_cens"])
pop = pop.loc[:, ~pop.columns.duplicated()]
pred = pd.read_pickle(os.path.join(RES, "pred_A.pkl"))
pop = pop.merge(pred[["id", "cohort", "risk_ml"]], on=["id", "cohort"], how="inner")
pop = pop.dropna(subset=["t_cens", "risk_ml"])
tr = pop[pop.cohort.isin(m8.TRAIN)].reset_index(drop=True)
tr["_is_hrs"] = tr["cohort"].values == "HRS"
pp = m8.person_period(tr)
pp["_is_hrs"] = (tr["cohort"].values == "HRS")[pp.pid.values]
ext = pop[pop.cohort.isin(m8.EXT)].reset_index(drop=True)
mm = ((ext["t_ev"].notna() & (ext["t_ev"] <= H)) |
      (ext["t_D"].notna() & (ext["t_D"] <= H)) |
      (ext["t_cens"] >= H))
mb = mm.to_numpy()
d = ext[mm].reset_index(drop=True)
y = ((d["t_ev"] <= H) & (d["event"] == 1)).astype(float).values
arr_coh = ext["cohort"].to_numpy()[mb]
n = len(d)
print(f"ext informative n={n}, events={int(y.sum())}", flush=True)

risks = {}
for w in [0.0, 0.25, 1.0]:
    pp_w = pp if w > 0 else pp  # 剔除在 fit_weighted 内处理
    m1, m2, b1, b2 = fit_weighted(pp, FEATS, 2026, w)
    risk = m8.cif5(m1, m2, ext, FEATS)
    risks[w] = risk[mb]
    print(f"w={w}: point AUC={roc_auc_score(y, risks[w]):.4f} (trees {b1}/{b2})", flush=True)

# 与线上主设定一致性哨兵 (w=1.0 应与 shipped pred 完全一致)
assert np.abs(risks[1.0] - d.risk_ml.values).max() <= 1e-9, "w=1.0 与线上 pred 不一致"
print("哨兵: w=1.0 与 shipped pred_A 逐位一致 ✓", flush=True)

rng = np.random.default_rng(2026)
B = 1000
aucs = {w: [] for w in risks}
diffs25, diffs100 = [], []
ids_arr = d["id_u"].astype(str).to_numpy()
uniq = np.unique(ids_arr)
for b in range(B):
    pick = rng.choice(uniq, size=len(uniq), replace=True)
    idx = np.concatenate([np.where(ids_arr == p)[0] for p in pick])
    yy = y[idx]
    if not (0 < yy.sum() < len(yy)):
        continue
    a = {w: roc_auc_score(yy, risks[w][idx]) for w in risks}
    for w in risks:
        aucs[w].append(a[w])
    diffs25.append(a[0.25] - a[0.0])
    diffs100.append(a[1.0] - a[0.0])


def ci(v):
    return round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)


rows = []
for w in sorted(risks):
    lo, hi = ci(aucs[w])
    rows.append(dict(hrs_weight=w, n_boot=len(aucs[w]),
                     auc_point=round(float(roc_auc_score(y, risks[w])), 4),
                     ci_lo=lo, ci_hi=hi))
d25_lo, d25_hi = ci(diffs25)
d10_lo, d10_hi = ci(diffs100)
rows.append(dict(hrs_weight="paired diff 25% - 0% (primary)", n_boot=len(diffs25),
                 auc_point=round(float(np.mean(diffs25)), 4), ci_lo=d25_lo, ci_hi=d25_hi))
rows.append(dict(hrs_weight="paired diff 100% - 0%", n_boot=len(diffs100),
                 auc_point=round(float(np.mean(diffs100)), 4), ci_lo=d10_lo, ci_hi=d10_hi))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "tables", "hrs_weight_paired_bootstrap.csv"),
          index=False, encoding="utf-8-sig")
print(df.to_string(index=False))
print("DONE 42")

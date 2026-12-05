# -*- coding: utf-8 -*-
"""Sensitivity analysis of the boosting-round cap."""
import os
import sys
import json
import importlib.util
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = r"D:\课题资料\论文\cardio_diabetol\results"
DATA = r"D:\课题资料\论文\cardio_diabetol\data"
H = 5.0
EPS = 1e-4

spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE, "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)
FEATS = m8.FEATS
bp = json.load(open(os.path.join(DATA, "best_params.json")))["best_cfg"]


def fit_cap(pp, feats, seed, cap):
    common = dict(n_estimators=cap, max_depth=4, learning_rate=0.03,
                  subsample=0.8, colsample_bytree=0.7, min_child_weight=50,
                  eval_metric="logloss", n_jobs=8, random_state=seed, tree_method="hist",
                  early_stopping_rounds=50)
    X = pp[feats + ["t0", "t1"]].values.astype(float)
    rs = np.random.default_rng(seed)
    uids = pp["pid"].unique()
    eids = set(rs.choice(uids, size=int(round(0.10 * len(uids))), replace=False))
    m = pp["pid"].isin(eids).values
    assert set(pp.loc[m, "pid"]).isdisjoint(set(pp.loc[~m, "pid"]))
    m1 = XGBClassifier(**common)
    m1.fit(X, pp.y_event, eval_set=[(X[m], pp.y_event.values[m])], verbose=False)
    m2 = XGBClassifier(**common)
    m2.fit(X, pp.y_death, eval_set=[(X[m], pp.y_death.values[m])], verbose=False)
    b1 = int(getattr(m1, "best_iteration", cap - 1)) + 1
    b2 = int(getattr(m2, "best_iteration", cap - 1)) + 1
    # 两阶段: 全量固定树数重拟合
    c1 = {k: v for k, v in common.items() if k != "early_stopping_rounds"}
    c1["n_estimators"] = b1
    c2 = {k: v for k, v in common.items() if k != "early_stopping_rounds"}
    c2["n_estimators"] = b2
    f1 = XGBClassifier(**c1)
    f1.fit(X, pp.y_event)
    f2 = XGBClassifier(**c2)
    f2.fit(X, pp.y_death)
    return f1, f2, b1, b2


rows = []
bl = m8.load()
for oc in ["A", "C"]:
    print(f"### Outcome {oc} (cap 2000 vs 3000)", flush=True)
    pop = m8.model_pop(bl, oc).dropna(subset=["t_cens"])
    pop = pop.loc[:, ~pop.columns.duplicated()]
    pred = pd.read_pickle(os.path.join(RES, f"pred_{oc}.pkl"))
    pop = pop.merge(pred[["id", "cohort", "risk_ml"]], on=["id", "cohort"], how="inner")
    pop = pop.dropna(subset=["t_cens", "risk_ml"])
    # 先取外验池并与 pred 对齐 (2026-10-22 修复: 掩码/子集全部在 ext 上, 杜绝位置错位)
    ext = pop[pop.cohort.isin(m8.EXT)].reset_index(drop=True)
    mm = ((ext["t_ev"].notna() & (ext["t_ev"] <= H)) |
          (ext["t_D"].notna() & (ext["t_D"] <= H)) |
          (ext["t_cens"] >= H))
    mb = mm.to_numpy()
    d = ext[mm].reset_index(drop=True)
    y = ((d["t_ev"] <= H) & (d["event"] == 1)).astype(float).values
    arr_coh = ext["cohort"].to_numpy()[mb]
    tr = pop[pop.cohort.isin(m8.TRAIN)].reset_index(drop=True)

    for cap in [3000]:
        pp = m8.person_period(tr)
        m1, m2, b1, b2 = fit_cap(pp, FEATS, 2026, cap)
        risk = m8.cif5(m1, m2, ext, FEATS)
        rd = risk[mb]
        rec = dict(outcome=oc, cap=cap, best_iter_event=b1, best_iter_death=b2,
                   pooled_auc=round(float(roc_auc_score(y, rd)), 4),
                   pooled_brier=round(float(brier_score_loss(y, rd)), 4))
        for coh in m8.EXT:
            cm = arr_coh == coh
            rec["auc_" + coh] = round(float(roc_auc_score(y[cm], rd[cm])), 3)
        lg = np.log(np.clip(rd, EPS, 1 - EPS) / (1 - np.clip(rd, EPS, 1 - EPS)))
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(lg.reshape(-1, 1), y)
        rec["pooled_slope"] = round(float(lr.coef_[0][0]), 3)
        rows.append(rec)
        print("  cap={cap}: iter={best_iter_event}/{best_iter_death} pooled={pooled_auc} "
              "CHARLS={auc_CHARLS} MHAS={auc_MHAS} KLoSA={auc_KLoSA} "
              "slope={pooled_slope}".format(**rec), flush=True)

# 对照行: 现行 cap=2000 (来自 metrics json)
for oc in ["A", "C"]:
    m = json.load(open(os.path.join(RES, f"metrics_{oc}.json")))
    v = m["ML_ext_pooled_pre"]
    rec = dict(outcome=oc, cap=2000, best_iter_event="1999/2000 (see manifest)", best_iter_death="",
               pooled_auc=v["auc"], pooled_brier=v["brier"], pooled_slope=v["calib_slope"])
    for coh in m8.EXT:
        rec["auc_" + coh] = m[f"ML_ext_{coh}"]["auc"]
    rows.append(rec)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "tables", "tree_cap_sensitivity.csv"), index=False, encoding="utf-8-sig")
print(df.to_string(index=False))
print("DONE 40")

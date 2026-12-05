# -*- coding: utf-8 -*-
"""Pooled intercept-and-slope recalibration with two-fold participant-level cross-fitting."""
import os, sys, json
import importlib.util
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = r"D:\课题资料\论文\cardio_diabetol\results"
TAB = os.path.join(RES, "tables")
EXT = ["CHARLS", "MHAS", "KLoSA"]
H = 5.0
SEED = 2026

spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE, "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)

bl = m8.load()
FEATS = m8.FEATS

def eval_block(y, p):
    """CITL / 斜率 / binned ICI / Brier"""
    from sklearn.linear_model import LogisticRegression
    y = np.asarray(y, float); p = np.asarray(p, float)
    eps = 1e-4
    lg = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    out = dict(mean_pred=round(float(p.mean()), 4), mean_obs=round(float(y.mean()), 4),
               citl=round(float(y.mean() - p.mean()), 4),
               brier=round(float(((p - y) ** 2).mean()), 4))
    if 0 < y.sum() < len(y):
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(lg.reshape(-1, 1), y)
        out["slope"] = round(float(lr.coef_[0][0]), 3)
        q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
        ici = 0.0
        for b in range(10):
            m = q == b
            if m.any():
                ici += m.sum() * abs(y[m].mean() - p[m].mean())
        out["ici"] = round(float(ici / len(y)), 4)
    else:
        out["slope"] = np.nan; out["ici"] = np.nan
    return out

def apply_recal(lg, b0, b1=None):
    lg = np.asarray(lg, float)
    z = b0 if b1 is None else b0 + b1 * lg
    z = np.broadcast_to(np.asarray(z, float), lg.shape)
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

rows = []
for oc in ["A", "B"]:
    print(f"### Outcome {oc}", flush=True)
    pop = m8.model_pop(bl, oc).dropna(subset=["t_cens"])
    tr = pop[pop.cohort.isin(m8.TRAIN)].reset_index(drop=True)
    pp = m8.person_period(tr)
    m1, m2 = m8.fit_xgb(pp, FEATS)
    pop["risk_ml"] = m8.cif5(m1, m2, pop, FEATS)
    ext = pop[pop.cohort.isin(EXT)].reset_index(drop=True)
    m = ((ext["t_ev"].notna() & (ext["t_ev"] <= H)) |
         (ext["t_D"].notna() & (ext["t_D"] <= H)) |
         (ext["t_cens"] >= H))
    d = ext[m].copy().reset_index(drop=True)
    d["y"] = ((d["t_ev"] <= H) & (d["event"] == 1)).astype(float).values
    y = d["y"].values
    eps = 1e-4
    d["lg"] = np.log(np.clip(d.risk_ml, eps, 1 - eps) / (1 - np.clip(d.risk_ml, eps, 1 - eps)))

    # --- 原始 (未重校准) ---
    rows.append(dict(outcome=oc, spec="pre", pop="pooled", **eval_block(y, d.risk_ml.values)))
    for c in EXT:
        dc = d[d.cohort == c]
        rows.append(dict(outcome=oc, spec="pre", pop=c, **eval_block(dc["y"], dc.risk_ml.values)))

    # --- (a) 按队列 LOO: 他国拟合 -> 本国应用 ---
    from sklearn.linear_model import LogisticRegression
    for c in EXT:
        tr_c = d[d.cohort != c]
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(tr_c["lg"].values.reshape(-1, 1), y[tr_c.index])
        b0, b1 = float(lr.intercept_[0]), float(lr.coef_[0][0])
        dc = d[d.cohort == c]
        p_rec = apply_recal(dc["lg"].values, b0, b1)
        rows.append(dict(outcome=oc, spec=f"LOO_{c}_int+slope", pop=c, **eval_block(dc["y"], p_rec)))
        p_off = apply_recal(dc["lg"].values, b0)
        rows.append(dict(outcome=oc, spec=f"LOO_{c}_int-only", pop=c, **eval_block(dc["y"], p_off)))

    # --- (b) 池化 2 折交叉拟合 ---
    rng = np.random.default_rng(SEED)
    fold = rng.integers(0, 2, len(d))
    oof = np.full(len(d), np.nan)
    for f in [0, 1]:
        tr_f, te_f = d[fold != f], d[fold == f]
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(tr_f["lg"].values.reshape(-1, 1), y[tr_f.index])
        oof[fold == f] = apply_recal(te_f["lg"].values,
                                     float(lr.intercept_[0]), float(lr.coef_[0][0]))
    rows.append(dict(outcome=oc, spec="2fold_int+slope_oof", pop="pooled", **eval_block(y, oof)))
    # 分队列出折外表现
    for c in EXT:
        dc = d[d.cohort == c]
        rows.append(dict(outcome=oc, spec="2fold_oof", pop=c, **eval_block(dc.y, oof[d.cohort == c])))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(TAB, "recal_crossfit.csv"), index=False, encoding="utf-8-sig")
print(df.to_string(index=False))
print("DONE 22")

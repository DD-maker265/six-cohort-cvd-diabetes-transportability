# -*- coding: utf-8 -*-
"""Intercept-only out-of-fold updates and pooled out-of-fold calibration metrics."""
import os
import sys
import importlib.util
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = r"D:\课题资料\论文\cardio_diabetol\results"
H = 5.0
EPS = 1e-4

spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE, "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)
bl = m8.load()

rows = []
for oc in ["A", "B", "C"]:
    pred = pd.read_pickle(os.path.join(RES, f"pred_{oc}.pkl"))
    pop = m8.model_pop(bl, oc).dropna(subset=["t_cens"])
    pop = pop.loc[:, ~pop.columns.duplicated()]
    pop = pop.merge(pred[["id", "cohort", "risk_ml"]], on=["id", "cohort"], how="inner")
    pop = pop[pop.cohort.isin(m8.EXT)].reset_index(drop=True)   # 池化外验 (T3 口径)
    pop = pop.dropna(subset=["risk_ml"])
    ev_c, tv_c = ("eA", "t_A") if oc in ("A", "C") else ("eB", "t_B")
    pop["event"] = pop[ev_c]
    pop["t_ev"] = pop[tv_c]
    mk = ((pop["t_ev"].notna() & (pop["t_ev"] <= H)) |
          (pop["t_D"].notna() & (pop["t_D"] <= H)) |
          (pop["t_cens"] >= H))
    d = pop[mk].reset_index(drop=True)
    y = ((d["t_ev"] <= H) & (d["event"] == 1)).astype(float).values
    p = d.risk_ml.values.astype(float)
    lg = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
    oof = np.full(len(d), np.nan)
    for sd in [2026, 2027, 2028, 2029, 2030]:
        rng = np.random.default_rng(sd)
        fold = rng.integers(0, 2, len(d))
        for f in [0, 1]:
            tr, te = fold != f, fold == f
            lr = LogisticRegression(C=1e6, max_iter=1000, fit_intercept=True)
            lr.fit(y[tr].reshape(-1, 1), y[tr])          # 占位防未用警告
            # offset-only: 在 logit 尺度仅拟合截距 (即对数几率先验校正)
            p_train = p[tr]
            m_obs = y[tr].mean()
            m_pred = p_train.mean()
            shift = np.log(np.clip(m_obs, EPS, 1 - EPS) / (1 - np.clip(m_obs, EPS, 1 - EPS))) - \
                    np.log(np.clip(m_pred, EPS, 1 - EPS) / (1 - np.clip(m_pred, EPS, 1 - EPS)))
            oof[te] = 1 / (1 + np.exp(-(lg[te] + shift)))
    # 评价: 校准前 vs 截距-only 折外
    lgv = np.log(np.clip(oof, EPS, 1 - EPS) / (1 - np.clip(oof, EPS, 1 - EPS)))
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(lgv.reshape(-1, 1), y)
    q = pd.qcut(pd.Series(oof).rank(method="first"), 10, labels=False)
    ici = 0.0
    for b in range(10):
        m = (q == b).values
        if m.any():
            ici += m.sum() * abs(y[m].mean() - oof[m].mean())
    q0 = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
    ici0 = 0.0
    for b in range(10):
        m = (q0 == b).values
        if m.any():
            ici0 += m.sum() * abs(y[m].mean() - p[m].mean())
    rows.append(dict(outcome=oc, n=len(y), events=int(y.sum()),
                     brier_pre=round(float(((p - y) ** 2).mean()), 4),
                     ici_pre=round(float(ici0 / len(y)), 4),
                     brier_oof=round(float(((oof - y) ** 2).mean()), 4),
                     ici_oof=round(float(ici / len(y)), 4)))
    print(oc, rows[-1], flush=True)

pd.DataFrame(rows).to_csv(os.path.join(RES, "tables", "int_only_oof_pooled.csv"),
                          index=False, encoding="utf-8-sig")
print("DONE 44")

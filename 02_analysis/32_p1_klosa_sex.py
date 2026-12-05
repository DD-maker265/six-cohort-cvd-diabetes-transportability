# -*- coding: utf-8 -*-
"""KLoSA external performance stratified by sex."""
import os, sys
import importlib.util
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = r"D:\课题资料\论文\cardio_diabetol\results"
H = 5.0
EPS = 1e-4
B = 1000  # 人级 bootstrap (用户规则: 全部 1000 次)

spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE, "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)

bl = m8.load()


def cal_block(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    out = dict(n=int(len(y)), events=int(y.sum()),
               event_rate=round(float(y.mean()), 4),
               mean_pred=round(float(p.mean()), 4),
               citl=round(float(y.mean() - p.mean()), 4),
               brier=round(float(((p - y) ** 2).mean()), 4))
    if 0 < y.sum() < len(y):
        lg = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(lg.reshape(-1, 1), y)
        out["slope"] = round(float(lr.coef_[0][0]), 3)
        q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
        ici = 0.0
        for b in range(10):
            m = (q == b).values
            if m.any():
                ici += m.sum() * abs(y[m].mean() - p[m].mean())
        out["ici"] = round(float(ici / len(y)), 4)
        out["auc"] = round(float(roc_auc_score(y, p)), 3)
    else:
        out["slope"] = np.nan
        out["ici"] = np.nan
        out["auc"] = np.nan
    return out


rows = []
for oc in ["A", "B", "C"]:
    print(f"### Outcome {oc}", flush=True)
    pred = pd.read_pickle(os.path.join(RES, f"pred_{oc}.pkl"))
    pop = m8.model_pop(bl, oc)
    pop = pop.loc[:, ~pop.columns.duplicated()]
    pop = pop.merge(pred[["id", "cohort", "risk_ml"]], on=["id", "cohort"], how="inner")
    pop = pop.dropna(subset=["t_cens", "risk_ml"])
    m = ((pop["t_ev"].notna() & (pop["t_ev"] <= H)) |
         (pop["t_D"].notna() & (pop["t_D"] <= H)) |
         (pop["t_cens"] >= H))
    d = pop[m].reset_index(drop=True)
    d = d[d.cohort == "KLoSA"].reset_index(drop=True)
    d["y"] = ((d["t_ev"] <= H) & (d["event"] == 1)).astype(float)

    for sex, lab in [(1.0, "male"), (0.0, "female"), ("all", "pooled")]:
        dd = d if sex == "all" else d[d.sex == sex]
        y = dd["y"].values
        p = dd.risk_ml.values
        rec = dict(outcome=oc, sex=lab, **cal_block(y, p))
        # 人级 bootstrap 1000 次 AUC CI
        if 0 < y.sum() < len(y):
            rng = np.random.default_rng(2026)
            aucs = []
            n = len(dd)
            for _ in range(B):
                idx = rng.integers(0, n, n)
                yy, pp = y[idx], p[idx]
                if 0 < yy.sum() < len(yy):
                    aucs.append(roc_auc_score(yy, pp))
            rec["auc_lo"] = round(float(np.percentile(aucs, 2.5)), 3)
            rec["auc_hi"] = round(float(np.percentile(aucs, 97.5)), 3)
            rec["n_boot"] = len(aucs)
        rows.append(rec)
        print(f"  {oc} {lab}: {rec}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "tables", "klosa_sex.csv"), index=False, encoding="utf-8-sig")
print("DONE 32")

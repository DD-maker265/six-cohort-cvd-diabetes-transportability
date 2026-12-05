# -*- coding: utf-8 -*-
"""Pooled-development sensitivity analyses."""
import os, sys, json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = r"D:\课题资料\论文\cardio_diabetol\results"
TAB = os.path.join(RES, "tables")
SEED = 2026

import importlib.util
spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE, "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)

if __name__ == "__main__":
    bl = m8.load()
    rows = []
    for oc in ["A", "B", "C"]:
        pop = m8.model_pop(bl, oc).dropna(subset=["t_cens"]).reset_index(drop=True)
        pp = m8.person_period(pop)
        pids = pop[["id", "cohort"]]
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
        oof = np.full(len(pop), np.nan)
        for fi, (tri, tei) in enumerate(skf.split(pids, pids["cohort"])):
            # 2026-10-22 修复 (同 11): 折键=位置索引(人键), 原写法与原始 id 不同空间导致泄漏
            fold_ids = set(int(i) for i in tei)
            assert pp["pid"].nunique() == len(pop), "pp.pid 与人数不一致"
            m1, m2 = m8.fit_xgb(pp[~pp.pid.isin(fold_ids)], m8.FEATS, seed=SEED + fi)
            te = pop.loc[tei].reset_index(drop=True)
            oof[tei] = m8.cif5(m1, m2, te, m8.FEATS)
            print(f"[pooled {oc} fold {fi+1}]", flush=True)
        m = ((pop["t_ev"].notna() & (pop["t_ev"] <= 5)) |
             (pop["t_D"].notna() & (pop["t_D"] <= 5)) |
             (pop["t_cens"] >= 5)).to_numpy()
        y = (((pop["t_ev"] <= 5) & (pop["event"] == 1)).to_numpy().astype(float))[m]
        r = np.asarray(oof)[m]
        ok = ~np.isnan(r)
        y, r = y[ok], r[ok]
        eps = 1e-4
        lg = np.log(np.clip(r, eps, 1 - eps) / (1 - np.clip(r, eps, 1 - eps)))
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(lg.reshape(-1, 1), y)
        rows.append(dict(outcome=oc, n=int(ok.sum()), events=int(y.sum()),
                         cv_auc=round(float(roc_auc_score(y, r)), 3),
                         brier=round(float(brier_score_loss(y, r)), 4),
                         calib_slope=round(float(lr.coef_[0][0]), 2)))
        print(rows[-1], flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB, "s7_pooled_cv.csv"), index=False)
    json.dump(rows, open(os.path.join(RES, "pooled_cv.json"), "w"), indent=1)
    print(t.to_string(index=False))
    print("DONE")

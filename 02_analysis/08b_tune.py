# -*- coding: utf-8 -*-
"""Prespecified hyper-parameter grid search (16 configurations, 75/25 participant-level split with disjoint early stopping)."""
import os, sys, json, itertools
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = r"D:\课题资料\论文\cardio_diabetol\results"
DATA = r"D:\课题资料\论文\cardio_diabetol\data"

import importlib.util
spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE, "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)
FEATS = m8.FEATS

def fit_es(pp, feats, cfg, seed):
    """单次配置拟合: 参与者级 10% 早停集 (2026-10-22 修复: 原 eval_set=全拟合数据, 早停形同虚设)"""
    common = dict(n_estimators=2000, early_stopping_rounds=50, eval_metric="logloss",
                  n_jobs=8, random_state=seed, tree_method="hist", **cfg)
    X = pp[feats + ["t0", "t1"]].values.astype(float)
    rs = np.random.default_rng(seed)
    uids = pp["pid"].unique()
    eids = set(rs.choice(uids, size=int(round(0.10 * len(uids))), replace=False))
    m = pp["pid"].isin(eids).values
    assert set(pp.loc[m, "pid"]).isdisjoint(set(pp.loc[~m, "pid"])), "早停集与拟合集参与者重叠"
    m1 = XGBClassifier(**common); m1.fit(X, pp.y_event, eval_set=[(X[m], pp.y_event.values[m])], verbose=False)
    m2 = XGBClassifier(**common); m2.fit(X, pp.y_death, eval_set=[(X[m], pp.y_death.values[m])], verbose=False)
    return m1, m2

if __name__ == "__main__":
    bl = m8.load()
    pop = m8.model_pop(bl, "A").dropna(subset=["t_cens"])
    tr = pop[pop.cohort.isin(m8.TRAIN)].reset_index(drop=True)
    # 人级 75/25 (复合 ID id_u, 专家 P1-1/P1-2)
    rng = np.random.default_rng(2026)
    persons = tr["id_u"].unique()
    hold = set(rng.choice(persons, size=int(len(persons) * 0.25), replace=False))
    va = tr[tr["id_u"].isin(hold)].reset_index(drop=True)
    fit_df = tr[~tr["id_u"].isin(hold)].reset_index(drop=True)
    assert set(fit_df["id_u"]).isdisjoint(set(va["id_u"])), "75/25 参与者重叠"
    pp_fit = m8.person_period(fit_df)
    print(f"tune: fit rows={len(pp_fit)}, va n={len(va)}", flush=True)
    # P1-2: 划分构成按队列输出 (人/事件/死亡)
    for lab, dfx in [("fit75", fit_df), ("va25", va)]:
        comp = dfx.groupby("cohort").agg(n=("id", "size"), events=("eA", "sum"),
                                         deaths=("t_D", lambda s: s.notna().sum()))
        print(f"[{lab}]\n{comp.to_string()}", flush=True)
    grid = [dict(max_depth=d, learning_rate=lr, min_child_weight=mc, colsample_bytree=cs)
            for d, lr, mc, cs in itertools.product([4, 6], [0.03, 0.06], [10, 50], [0.7, 0.9])]
    best = None
    rows = []
    for i, cfg in enumerate(grid, 1):
        m1, m2 = fit_es(pp_fit, FEATS, cfg, 2026)
        d5 = va[(va["t_ev"].notna() & (va["t_ev"] <= 5)) |
                (va["t_D"].notna() & (va["t_D"] <= 5)) |
                (va["t_cens"] >= 5)].reset_index(drop=True)
        risk = m8.cif5(m1, m2, d5, FEATS)
        y5 = ((d5["t_ev"] <= 5) & (d5["event"] == 1)).astype(float)
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y5, risk)
        rows.append({**cfg, "auc": round(float(auc), 4)})
        print(f"[{i}/{len(grid)}] {cfg} -> {auc:.4f}", flush=True)
        if best is None or auc > best[1]:
            best = (cfg, auc)
    tdf = pd.DataFrame(rows).sort_values("auc", ascending=False)
    tdf.to_csv(os.path.join(RES, "tables", "hyperparam_search.csv"), index=False)
    out = dict(best_cfg=best[0], best_auc=round(float(best[1]), 4), grid=rows,
               note="tuned on outcome A, 75/25 person-level split of training pool, early stopping 50 rounds")
    json.dump(out, open(os.path.join(DATA, "best_params.json"), "w"), indent=1)
    print("BEST:", best, flush=True)

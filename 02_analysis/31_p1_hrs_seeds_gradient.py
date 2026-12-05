# -*- coding: utf-8 -*-
"""HRS sample-weight gradient across 20 random seeds (pooled external AUCs)."""
import os, sys, json
import importlib.util
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = r"D:\课题资料\论文\cardio_diabetol\results"
DATA = r"D:\课题资料\论文\cardio_diabetol\data"
H = 5.0
SEEDS = list(range(1, 21))            # 20 个随机种子
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]  # HRS 行权重梯度

spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE, "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)

from xgboost import XGBClassifier

bl = m8.load()
FEATS = m8.FEATS


def fit_weighted(pp, feats, seed, sw=None, tag=""):
    """与 08.fit_xgb 完全相同的协议 (参与者级早停 + 两阶段全量重拟合), 增加 sample_weight"""
    common = dict(n_estimators=400, max_depth=4, learning_rate=0.05,
                  subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                  eval_metric="logloss", n_jobs=8, random_state=seed, tree_method="hist")
    bp = os.path.join(DATA, "best_params.json")
    if os.path.exists(bp):
        cfg = json.load(open(bp)).get("best_cfg", {})
        if cfg:
            common.update(cfg)
            common["n_estimators"] = 2000
            common["early_stopping_rounds"] = 50
    X = pp[feats + ["t0", "t1"]].values.astype(float)
    if common.get("early_stopping_rounds"):
        # 参与者级 10% 早停集 (与 08.fit_xgb 同规则, 2026-10-22)
        rs = np.random.default_rng(seed)
        uids = pp["pid"].unique()
        eval_ids = set(rs.choice(uids, size=int(round(0.10 * len(uids))), replace=False))
        m = pp["pid"].isin(eval_ids).values
        assert set(pp.loc[m, "pid"]).isdisjoint(set(pp.loc[~m, "pid"]))
        Xv, yv1, yv2 = X[m], pp.y_event.values[m], pp.y_death.values[m]
        m1 = XGBClassifier(**common)
        m1.fit(X, pp.y_event, sample_weight=sw, eval_set=[(Xv, yv1)], verbose=False)
        m2 = XGBClassifier(**common)
        m2.fit(X, pp.y_death, sample_weight=sw, eval_set=[(Xv, yv2)], verbose=False)
        b1 = int(getattr(m1, "best_iteration", common["n_estimators"] - 1)) + 1
        b2 = int(getattr(m2, "best_iteration", common["n_estimators"] - 1)) + 1
        cf1 = {**common, "n_estimators": b1}; cf1.pop("early_stopping_rounds", None)
        cf2 = {**common, "n_estimators": b2}; cf2.pop("early_stopping_rounds", None)
        f1 = XGBClassifier(**cf1); f1.fit(X, pp.y_event, sample_weight=sw)
        f2 = XGBClassifier(**cf2); f2.fit(X, pp.y_death, sample_weight=sw)
        return f1, f2
    m1 = XGBClassifier(**common)
    m1.fit(X, pp.y_event, sample_weight=sw)
    m2 = XGBClassifier(**common)
    m2.fit(X, pp.y_death, sample_weight=sw)
    return m1, m2


def window_eval(oc):
    """外验窗内评价集 (与 28/30 同口径) + 全外验特征行 (cif5 用) + 位置掩码"""
    pop = m8.model_pop(bl, oc)
    pop = pop.dropna(subset=["t_cens"])
    ext = pop[pop.cohort.isin(m8.EXT)].reset_index(drop=True)
    m = ((ext["t_ev"].notna() & (ext["t_ev"] <= H)) |
         (ext["t_D"].notna() & (ext["t_D"] <= H)) |
         (ext["t_cens"] >= H))
    mb = m.to_numpy()
    d = ext[mb].reset_index(drop=True)
    d["y5"] = ((d["t_ev"] <= H) & (d["event"] == 1)).astype(float)
    return ext, d, mb


outcomes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["A"]
rows = []
for oc in outcomes:
    print(f"\n########## Outcome {oc} ##########", flush=True)
    pop = m8.model_pop(bl, oc)
    pop = pop.dropna(subset=["t_cens"])
    tr = pop[pop.cohort.isin(m8.TRAIN)].reset_index(drop=True)
    pp = m8.person_period(tr)
    print(f"pp rows={len(pp)}", flush=True)
    is_hrs_rows = (tr["cohort"].values == "HRS")[pp.pid.values]
    print(f"HRS pp rows={int(is_hrs_rows.sum())} / {len(pp)}", flush=True)
    ext, d, mb = window_eval(oc)
    y = d["y5"].values
    arr_coh = ext["cohort"].to_numpy()[mb]

    for w in WEIGHTS:
        if w == 0.0:
            pp_w = pp.loc[~is_hrs_rows].reset_index(drop=True)
            sw = None
        else:
            pp_w = pp
            sw = np.where(is_hrs_rows, w, 1.0)
        for seed in SEEDS:
            m1, m2 = fit_weighted(pp_w, FEATS, seed, sw)
            risk = m8.cif5(m1, m2, ext, FEATS)
            risk_d = risk[mb]  # ext 与 cif5 输出同序, 按位置取窗内子集
            rec = dict(outcome=oc, hrs_weight=w, seed=seed,
                       pooled_auc=round(float(roc_auc_score(y, risk_d)), 4),
                       n=len(y), events=int(y.sum()))
            for coh in m8.EXT:
                cm = arr_coh == coh
                rec[f"{coh.lower()}_auc"] = round(float(roc_auc_score(y[cm], risk_d[cm])), 4) \
                    if 0 < y[cm].sum() < cm.sum() else np.nan
            rows.append(rec)
            print(f"  w={w} seed={seed}: pooled={rec['pooled_auc']}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "tables", "hrs_seeds_gradient.csv"), index=False, encoding="utf-8-sig")
summ = df.groupby(["outcome", "hrs_weight"]).agg(
    n_seeds=("seed", "nunique"),
    pooled_mean=("pooled_auc", "mean"), pooled_sd=("pooled_auc", "std"),
    charls_mean=("charls_auc", "mean"), charls_sd=("charls_auc", "std"),
    mhas_mean=("mhas_auc", "mean"), mhas_sd=("mhas_auc", "std"),
    klosa_mean=("klosa_auc", "mean"), klosa_sd=("klosa_auc", "std"),
).round(4).reset_index()
summ.to_csv(os.path.join(RES, "tables", "hrs_seeds_gradient_summary.csv"),
            index=False, encoding="utf-8-sig")
print(summ.to_string(index=False))
print("DONE 31")

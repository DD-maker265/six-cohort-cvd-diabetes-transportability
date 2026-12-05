# -*- coding: utf-8 -*-
"""Out-of-fold recalibration for cardiovascular disease among participants with diabetes."""
import os
import sys
import json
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

pred = pd.read_pickle(os.path.join(RES, "pred_C.pkl"))
pop = m8.model_pop(bl, "C").dropna(subset=["t_cens"])
pop = pop.loc[:, ~pop.columns.duplicated()]
pop = pop.merge(pred[["id", "cohort", "risk_ml"]], on=["id", "cohort"], how="inner")
pop = pop[pop.cohort.isin(m8.EXT)].reset_index(drop=True)   # 仅外验池 (2026-10-22)
pop = pop.dropna(subset=["risk_ml"])
pop["event"] = pop["eA"]
pop["t_ev"] = pop["t_A"]
mm = ((pop["t_ev"].notna() & (pop["t_ev"] <= H)) |
      (pop["t_D"].notna() & (pop["t_D"] <= H)) |
      (pop["t_cens"] >= H))
d = pop[mm].reset_index(drop=True)
y = ((d["t_ev"] <= H) & (d["event"] == 1)).astype(float).values
p_raw = d.risk_ml.values.astype(float)
lg = np.log(np.clip(p_raw, EPS, 1 - EPS) / (1 - np.clip(p_raw, EPS, 1 - EPS)))


def blk(pv):
    pv = np.asarray(pv, float)
    lgv = np.log(np.clip(pv, EPS, 1 - EPS) / (1 - np.clip(pv, EPS, 1 - EPS)))
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(lgv.reshape(-1, 1), y)
    q = pd.qcut(pd.Series(pv).rank(method="first"), 10, labels=False)
    ici = 0.0
    for b in range(10):
        m = (q == b).values
        if m.any():
            ici += m.sum() * abs(y[m].mean() - pv[m].mean())
    return dict(slope=round(float(lr.coef_[0][0]), 3), ici=round(float(ici / len(y)), 4),
                brier=round(float(((pv - y) ** 2).mean()), 4))


sl_in, ici_in, br_in = blk(p_raw)["slope"], blk(p_raw)["ici"], blk(p_raw)["brier"]
print("in-sample (08 口径): slope=%s ICI=%s Brier=%s" % (sl_in, ici_in, br_in), flush=True)

oof = np.full(len(d), np.nan)
fold_slopes = []
for sd in [2026, 2027, 2028, 2029, 2030]:
    rng = np.random.default_rng(sd)
    fold = rng.integers(0, 2, len(d))
    for f in [0, 1]:
        tr, te = fold != f, fold == f
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(lg[tr].reshape(-1, 1), y[tr])
        b1f = float(lr.coef_[0][0])
        fold_slopes.append(round(b1f, 3))
        z = float(lr.intercept_[0]) + b1f * lg[te]
        oof[te] = 1 / (1 + np.exp(-z))
sl_o, ici_o, br_o = blk(oof)["slope"], blk(oof)["ici"], blk(oof)["brier"]
print("各折拟合斜率:", fold_slopes, flush=True)
print("OOF 交叉拟合 (5x2折): slope=%s ICI=%s Brier=%s" % (sl_o, ici_o, br_o), flush=True)

# 拟合内对照: 用 08 落盘的 recal_beta 在同一外验集上应用
m = json.load(open(os.path.join(RES, "metrics_C.json")))
b0_r, b1_r = m["recal_beta"]
p_rec_ins = 1 / (1 + np.exp(-(b0_r + b1_r * lg)))
sl_i, ici_i, br_i = blk(p_rec_ins)["slope"], blk(p_rec_ins)["ici"], blk(p_rec_ins)["brier"]
rep_pre = m["ML_ext_pooled_pre"]["brier"]
rep_rec = m["ML_ext_pooled_recal"]["brier"]
print("metrics 报告: pre Brier=%s -> recal Brier=%s (拟合内)" % (rep_pre, rep_rec))

out = pd.DataFrame([
    dict(spec="pre (uncalibrated)", slope=-0.103, ici=0.1388, brier=0.1030),
    dict(spec="recalibration, in-sample (08 coefficients applied)", slope=sl_i, ici=ici_i, brier=br_i),
    dict(spec="recalibration, out-of-fold (5x2-fold participant-level cross-fitting)", slope=sl_o, ici=ici_o, brier=br_o),
])
out.to_csv(os.path.join(RES, "tables", "c_recal_oof.csv"), index=False, encoding="utf-8-sig")
print(out.to_string(index=False))
print("saved", os.path.join(RES, "tables", "c_recal_oof.csv"))
print("DONE 41")

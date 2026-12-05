# -*- coding: utf-8 -*-
"""Within-cohort recalibration analyses (out-of-fold)."""
import os, sys
import importlib.util
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = r"D:\课题资料\论文\cardio_diabetol\results"
H = 5.0
EPS = 1e-4
SEEDS = [2026, 2027, 2028, 2029, 2030]

spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE, "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)

bl = m8.load()


def eval_block(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    lg = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
    out = dict(n=int(len(y)), events=int(y.sum()),
               mean_pred=round(float(p.mean()), 4), mean_obs=round(float(y.mean()), 4),
               citl=round(float(y.mean() - p.mean()), 4),
               brier=round(float(((p - y) ** 2).mean()), 4))
    if 0 < y.sum() < len(y):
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
    else:
        out["slope"] = np.nan
        out["ici"] = np.nan
    return out


def apply_recal(lg, b0, b1=None):
    lg = np.asarray(lg, float)
    z = b0 if b1 is None else b0 + b1 * lg
    z = np.broadcast_to(np.asarray(z, float), lg.shape)
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def ext_eval(oc):
    """外验窗内评价集 (与 28 同口径): pred + bl 合并, 三分掩码"""
    pred = pd.read_pickle(os.path.join(RES, f"pred_{oc}.pkl"))
    pop = m8.model_pop(bl, oc)
    pop = pop.loc[:, ~pop.columns.duplicated()]
    pop = pop.merge(pred[["id", "cohort", "risk_ml"]], on=["id", "cohort"], how="inner")
    pop = pop.dropna(subset=["t_cens", "risk_ml"])
    m = ((pop["t_ev"].notna() & (pop["t_ev"] <= H)) |
         (pop["t_D"].notna() & (pop["t_D"] <= H)) |
         (pop["t_cens"] >= H))
    return pop[m].reset_index(drop=True)


rows = []
for oc in ["A", "B", "C"]:
    print(f"### Outcome {oc}", flush=True)
    d = ext_eval(oc)
    d["y"] = ((d["t_ev"] <= H) & (d["event"] == 1)).astype(float)
    d["lg"] = np.log(np.clip(d.risk_ml, EPS, 1 - EPS) / (1 - np.clip(d.risk_ml, EPS, 1 - EPS)))
    for coh in m8.EXT:
        dc = d[d.cohort == coh].reset_index(drop=True)
        y = dc["y"].values
        lg = dc["lg"].values
        rec = dict(outcome=oc, cohort=coh, spec="pre", **eval_block(y, dc.risk_ml.values))
        rows.append(rec)
        if int(y.sum()) < 20 or len(y) < 100:
            print(f"  [warn] {oc} {coh} 事件/样本过少, 跳过重校准", flush=True)
            continue
        agg = {"int_only": {}, "int_slope": {}}
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            fold = rng.integers(0, 2, len(dc))
            for spec_name, use_slope in [("int_only", False), ("int_slope", True)]:
                oof = np.full(len(dc), np.nan)
                for f in [0, 1]:
                    tr_m, te_m = fold != f, fold == f
                    if tr_m.sum() == 0 or te_m.sum() == 0 or len(np.unique(y[tr_m])) < 2:
                        continue
                    lr = LogisticRegression(C=1e6, max_iter=1000)
                    lr.fit(lg[tr_m].reshape(-1, 1), y[tr_m])
                    b0, b1 = float(lr.intercept_[0]), float(lr.coef_[0][0])
                    oof[te_m] = apply_recal(lg[te_m], b0, b1 if use_slope else None)
                eb = eval_block(y, oof)
                for k, v in eb.items():
                    agg[spec_name].setdefault(k, []).append(v)
        for spec_name, dd in agg.items():
            rec = dict(outcome=oc, cohort=coh, spec=spec_name + "_oof")
            for k, vs in dd.items():
                arr = np.asarray(vs, float)
                rec[k] = int(round(float(arr[0]))) if k in ("n", "events") \
                    else round(float(np.nanmean(arr)), 4)
                if k in ("citl", "slope", "ici", "brier") and len(arr) > 1:
                    rec[k + "_sd"] = round(float(np.nanstd(arr, ddof=1)), 4)
            rows.append(rec)
        print(f"  {oc} {coh} done", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "tables", "recal_percohort.csv"), index=False, encoding="utf-8-sig")
print(df.to_string(index=False))
print("DONE 30")

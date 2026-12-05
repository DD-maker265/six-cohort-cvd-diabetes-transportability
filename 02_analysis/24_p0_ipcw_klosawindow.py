# -*- coding: utf-8 -*-
"""Inverse-probability-of-censoring-weighted AUC and KLoSA early-window sensitivity analysis."""
import os, sys
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
DATA = r"D:\课题资料\论文\cardio_diabetol\data"
RES = r"D:\课题资料\论文\cardio_diabetol\results"
H = 5.0

def uno_auc(T, E5, risk, h=5.0):
    T = np.asarray(T, float); E5 = np.asarray(E5, int); risk = np.asarray(risk, float)
    cenT = np.where(T <= h, T, h)
    cenE = np.where(T <= h, E5, 0)
    times = np.unique(cenT[cenE == 0]); S = 1.0; Gt = {}
    for t in times:
        at_risk = int((cenT >= t).sum())
        c = int(((cenT == t) & (cenE == 0)).sum())
        if at_risk > 0 and c > 0:
            S *= (1 - c / at_risk)
        Gt[t] = S
    def G(t):
        tt = cenT[cenT <= t]
        return Gt.get(tt.max(), 1.0) if len(tt) else 1.0
    cases = np.where((E5 == 1) & (T <= h))[0]
    ctrl = np.where(T > h)[0]
    if len(cases) == 0 or len(ctrl) == 0: return np.nan
    num = den = 0.0
    for i in cases:
        wi = 1.0 / max(G(T[i]), 1e-4)
        num += wi * (risk[i] > risk[ctrl]).sum()
        den += wi * len(ctrl)
    return num / den

rows = []
for oc in ["A", "B"]:
    pred = pd.read_pickle(os.path.join(RES, f"pred_{oc}.pkl"))
    ext_cohs = ["CHARLS", "MHAS", "KLoSA"]
    for coh in ext_cohs + ["pooled"]:
        b = pd.read_pickle(os.path.join(DATA, f"bl_{coh}.pkl")) if coh != "pooled" else pd.concat(
            [pd.read_pickle(os.path.join(DATA, f"bl_{c}.pkl")) for c in ext_cohs], ignore_index=True)
        b["cohort"] = coh if coh != "pooled" else b["cohort"]
        p = pred[pred.cohort == coh] if coh != "pooled" else pred[pred.cohort.isin(ext_cohs)]
        pop = b.merge(p, on=["id", "cohort"], how="inner").dropna(subset=["t_cens", "risk_ml"])
        ev, tv = ("eA", "t_A") if oc == "A" else ("eB", "t_B")
        pop["event"] = pop[ev]
        pop["t_ev"] = pop[tv]
        m = ((pop["t_ev"].notna() & (pop["t_ev"] <= H)) |
             (pop["t_D"].notna() & (pop["t_D"] <= H)) |
             (pop["t_cens"] >= H))
        d = pop[m].copy()
        d["T"] = np.minimum(np.where(d["event"] == 1, d["t_ev"], np.inf),
                            np.where(d["t_D"].notna(), d["t_D"], np.inf))
        d["T"] = np.minimum(d["T"], d["t_cens"])
        E5 = ((d["event"] == 1) & (d["t_ev"] <= H)).astype(int).values
        T5 = np.minimum(d["T"].values, H)
        auc_std = roc_auc_score(E5, d.risk_ml)
        auc_ipcw = uno_auc(d["T"].values, E5, d.risk_ml.values)   # 传未截断 T: 对照=T>5
        rows.append(dict(outcome=oc, pop=coh, n=len(d), events=int(E5.sum()),
                         auc_binary=round(auc_std, 3), auc_ipcw=round(auc_ipcw, 3)))

# KLoSA 基线窗口敏感性: w1-w3 (死亡随访覆盖至 2016)
pred = pd.read_pickle(os.path.join(RES, "pred_A.pkl"))
predB = pd.read_pickle(os.path.join(RES, "pred_B.pkl"))
bk = pd.read_pickle(os.path.join(DATA, "bl_KLoSA.pkl"))
for oc, pr, ev in [("A", pred, "eA"), ("B", predB, "eB")]:
    pop = bk.merge(pr, on=["id", "cohort"], how="inner").dropna(subset=["t_cens", "risk_ml"])
    sub = pop[pop["wave0"].isin([1, 2, 3])]
    m = ((sub[ev].notna() & (sub["t_" + ("A" if oc == "A" else "B")] <= H)) |
         (sub["t_D"].notna() & (sub["t_D"] <= H)) |
         (sub["t_cens"] >= H))
    dd = sub[m]
    y = (dd[ev] == 1).astype(float)
    rows.append(dict(outcome=oc, pop="KLoSA_w1-3", n=len(dd), events=int(y.sum()),
                     auc_binary=round(roc_auc_score(y, dd.risk_ml), 3), auc_ipcw=np.nan))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "tables", "ipcw_klosawindow.csv"), index=False, encoding="utf-8-sig")
print(df.to_string(index=False))
print("DONE 24")

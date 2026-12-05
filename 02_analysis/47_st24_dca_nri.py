# -*- coding: utf-8 -*-
"""Decision curves with two-fold cross-fitted recalibrated predictions and continuous NRI with bootstrap confidence intervals."""
import os
import sys
import importlib.util
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = r"D:\课题资料\论文\cardio_diabetol\results"
TAB = os.path.join(RES, "tables")
SEED = 2026
H = 5.0
EPS = 1e-4

spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE, "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)
bl = m8.load()
FEATS = m8.FEATS


def apply_recal(lg, b0, b1):
    z = b0 + b1 * lg
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def slope(y, p):
    lg = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(lg.reshape(-1, 1), y)
    return float(lr.coef_[0][0])


rows24 = []
nri_rows = []
rng = np.random.default_rng(SEED)
for oc in ["A", "B", "C"]:
    pred = pd.read_pickle(os.path.join(RES, f"pred_{oc}.pkl"))
    pop = m8.model_pop(bl, oc).dropna(subset=["t_cens"])
    pop = pop.loc[:, ~pop.columns.duplicated()]
    pop = pop.merge(pred[["id", "cohort", "risk_ml"]], on=["id", "cohort"], how="inner")
    pop = pop.dropna(subset=["risk_ml"])
    ev_c, tv_c = ("eA", "t_A") if oc in ("A", "C") else ("eB", "t_B")
    pop["event"] = pop[ev_c]
    pop["t_ev"] = pop[tv_c]
    mm = ((pop["t_ev"].notna() & (pop["t_ev"] <= H)) |
          (pop["t_D"].notna() & (pop["t_D"] <= H)) |
          (pop["t_cens"] >= H))
    dall = pop[mm].reset_index(drop=True)
    dall["y"] = ((dall["t_ev"] <= H) & (dall["event"] == 1)).astype(float).values
    d = dall[dall.cohort.isin(m8.EXT)].reset_index(drop=True)
    b0, b1 = json.load(open(os.path.join(RES, f"metrics_{oc}.json")))["recal_beta"]
    lg = np.log(np.clip(d.risk_ml, EPS, 1 - EPS) / (1 - np.clip(d.risk_ml, EPS, 1 - EPS)))
    d["lg"] = lg.values
    d["p_rec"] = apply_recal(lg.values, b0, b1)
    y = d["y"].values

    # ---- ST24 v2: external pooled + per-cohort + all-six mechanism (标注) ----
    a_pre = roc_auc_score(y, d.risk_ml.values)
    a_post = roc_auc_score(y, d.p_rec.values)
    sp = float(np.corrcoef(
        np.argsort(np.argsort(lg.values)), np.argsort(np.argsort(d.p_rec.values)))[0, 1])
    rows24.append(dict(outcome=oc, sample="external_pooled", cohort="POOLED",
                       n=len(d), events=int(y.sum()), auc_pre=round(a_pre, 3),
                       auc_post=round(a_post, 3), auc_sum=round(a_pre + a_post, 3),
                       spearman=round(sp, 3),
                       note="frozen predictions + recalibration coefficients estimated on this "
                            "sample (in-sample update; OOF estimates in ST22/ST25)"))
    for coh in m8.EXT:
        dc = d[d.cohort == coh]
        yc = dc["y"].values
        a0 = roc_auc_score(yc, dc.risk_ml.values)
        a1 = roc_auc_score(yc, dc.p_rec.values)
        rows24.append(dict(outcome=oc, sample="external_cohort", cohort=coh,
                           n=len(dc), events=int(yc.sum()), auc_pre=round(a0, 3),
                           auc_post=round(a1, 3), auc_sum=round(a0 + a1, 3),
                           spearman=round(float(np.corrcoef(
                               np.argsort(np.argsort(dc.risk_ml.values)),
                               np.argsort(np.argsort(dc.p_rec.values)))[0, 1]), 3),
                           note=""))
    a0m = roc_auc_score(dall["y"].values, dall.risk_ml.values)
    lg_all = np.log(np.clip(dall.risk_ml, EPS, 1 - EPS) / (1 - np.clip(dall.risk_ml, EPS, 1 - EPS)))
    pall = apply_recal(lg_all.values, b0, b1)
    a1m = roc_auc_score(dall["y"].values, pall)
    rows24.append(dict(outcome=oc, sample="all_six_cohorts_MECHANISM", cohort="ALL",
                       n=len(dall), events=int(dall["y"].sum()), auc_pre=round(a0m, 3),
                       auc_post=round(a1m, 3), auc_sum=round(a0m + a1m, 3),
                       spearman=round(float(np.corrcoef(
                           np.argsort(np.argsort(lg_all.values)),
                           np.argsort(np.argsort(pall)))[0, 1]), 3),
                       note="mechanism illustration only: development+external mixed sample, "
                            "external-fitted update applied; NOT an external validation result"))

    # ---- 交叉拟合 OOF 再校准 -> DCA ----
    fold = rng.integers(0, 2, len(d))
    oof = np.full(len(d), np.nan)
    for f in [0, 1]:
        tr_f, te_f = d[fold != f], d[fold == f]
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(tr_f["lg"].values.reshape(-1, 1), y[tr_f.index])
        oof[fold == f] = apply_recal(te_f["lg"].values,
                                     float(lr.intercept_[0]), float(lr.coef_[0][0]))
    th = np.arange(0.05, 0.55, 0.05)
    n = len(d)
    dca_rows = []
    for t in th:
        dca_rows.append(dict(
            outcome=oc, threshold=round(t, 2),
            treat_none=0.0,
            treat_all=round(y.mean() - (1 - y.mean()) * (t / (1 - t)), 4),
            original=round(float(((d.risk_ml.values >= t) & (y == 1)).sum() / n
                                 - ((d.risk_ml.values >= t) & (y == 0)).sum() / n
                                 * (t / (1 - t))), 4),
            recalibrated_oof=round(float(((oof >= t) & (y == 1)).sum() / n
                                         - ((oof >= t) & (y == 0)).sum() / n
                                         * (t / (1 - t))), 4)))
    pd.DataFrame(dca_rows).to_csv(os.path.join(TAB, f"dca_oof_{oc}.csv"),
                                  index=False, encoding="utf-8-sig")

    # ---- NRI: 连续 NRI (ML vs penalized Cox) + bootstrap CI ----
    tr = pop[pop.cohort.isin(m8.TRAIN)].reset_index(drop=True)
    med = tr[FEATS].median()
    cc = tr.copy()
    for c in FEATS:
        cc[c] = cc[c].fillna(med[c])
    sur = cc.copy()
    sur["T"] = np.minimum(np.where(sur["event"] == 1, sur["t_ev"], np.inf),
                          np.where(sur["t_D"].notna(), sur["t_D"], np.inf))
    sur["T"] = np.minimum(sur["T"], sur["t_cens"]).clip(lower=0.1)
    sur["E"] = ((sur["event"] == 1) & (sur["t_ev"] <= sur["T"] + 1e-9)).astype(int)
    from lifelines import CoxPHFitter
    cph = CoxPHFitter(penalizer=0.01, l1_ratio=0.2)
    cph.fit(sur[FEATS + ["T", "E"]], "T", "E")
    dc = d.copy()
    for c in FEATS:
        dc[c] = dc[c].fillna(med[c])
    dc["risk_cox"] = 1 - cph.predict_survival_function(dc[FEATS], times=[H]).iloc[0].values
    m_r, c_r = dc.risk_ml.values, dc.risk_cox.values
    case, ctrl = y == 1, y == 0

    def nri_of(idx):
        mm_, cc_, m_, c_ = case[idx], ctrl[idx], m_r[idx], c_r[idx]
        up_c = (m_ > c_)[mm_].mean(); down_c = (m_ < c_)[mm_].mean()
        up_n = (m_ > c_)[cc_].mean(); down_n = (m_ < c_)[cc_].mean()
        return (up_c - down_c) + (down_n - up_n)

    nri_pt = nri_of(np.arange(len(dc)))
    boot = []
    for _ in range(1000):
        idx = rng.choice(len(dc), size=len(dc), replace=True)
        boot.append(nri_of(idx))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    up_c = (m_r > c_r)[case].mean(); down_c = (m_r < c_r)[case].mean()
    up_n = (m_r > c_r)[ctrl].mean(); down_n = (m_r < c_r)[ctrl].mean()
    nri_rows.append(dict(outcome=oc, comparison="XGBoost vs penalized Cox",
                         population="pooled external, informative five-year status",
                         n=len(dc), events=int(y.sum()),
                         nri_event=round(float(up_c - down_c), 3),
                         nri_nonevent=round(float(down_n - up_n), 3),
                         nri_total=round(float(nri_pt), 3),
                         ci_lo=round(float(lo), 3), ci_hi=round(float(hi), 3),
                         note="continuous NRI at the five-year horizon; competing deaths as "
                              "non-target-event controls; bootstrap 1,000"))
    print(f"[{oc}] ST24v2+DCA+OOF done; NRI={nri_pt:.3f} ({lo:.3f},{hi:.3f})", flush=True)

pd.DataFrame(rows24).to_csv(os.path.join(TAB, "c_recal_audit_v2.csv"),
                            index=False, encoding="utf-8-sig")
pd.DataFrame(nri_rows).to_csv(os.path.join(TAB, "nri_ci.csv"),
                              index=False, encoding="utf-8-sig")
print("saved c_recal_audit_v2.csv, nri_ci.csv", flush=True)

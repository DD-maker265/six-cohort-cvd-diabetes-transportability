# -*- coding: utf-8 -*-
"""Extract person-band cells with raw cause-specific hazard sum above one (boundary-cell analysis)."""
import os
import sys
import importlib.util
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = r"D:\课题资料\论文\cardio_diabetol\results"
H = 5.0

spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE, "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)
FEATS = m8.FEATS

TG = np.array([(0.0, 2.0), (2.0, 4.0), (4.0, 6.0)])


def cif_from_h(h1, h2, rule):
    """给定 (3,n) 原始 hazard, 按 rule 修正后递推 5 年 CIF
    clip: 现行规则, 生存递减 max(1-h1-h2, 0)
    rescale: 超界单元两原因别概率按比例重缩放至和为 1 (h'=h/(h1+h2))
    """
    h1c, h2c = h1.copy(), h2.copy()
    if rule == "rescale":
        for k in range(3):
            v = (h1c[k] + h2c[k]) > 1
            ssum = h1c[k][v] + h2c[k][v]
            h1c[k][v] = h1c[k][v] / ssum
            h2c[k][v] = h2c[k][v] / ssum
    surv = np.cumprod(np.clip(1 - h1c - h2c, 0, 1), axis=0)
    inc = h1c * np.vstack([np.ones(h1.shape[1]), surv[:-1]])
    c4 = inc[:2].sum(axis=0)
    c6 = inc.sum(axis=0)
    return c4 + (c6 - c4) * 0.5


rows, impacts = [], []
bl = m8.load()
for oc in ["A", "C"]:
    print(f"### Outcome {oc}", flush=True)
    pop = m8.model_pop(bl, oc).dropna(subset=["t_cens"]).reset_index(drop=True)
    tr = pop[pop.cohort.isin(m8.TRAIN)].reset_index(drop=True)
    pp = m8.person_period(tr)
    m1, m2 = m8.fit_xgb(pp, FEATS, tag=f"p2_{oc}")
    X = np.hstack([np.tile(pop[FEATS].values.astype(float), (3, 1)),
                   np.repeat(TG, len(pop), axis=0)])
    h1 = m1.predict_proba(X)[:, 1].reshape(3, len(pop))
    h2 = m2.predict_proba(X)[:, 1].reshape(3, len(pop))
    for k in range(3):
        for i in np.where(h1[k] + h2[k] > 1)[0]:
            r = pop.iloc[i]
            rows.append(dict(outcome=oc, cohort=r["cohort"], id_u=r["id_u"],
                             age=round(float(r["age"]), 1),
                             band="({:.0f},{:.0f}]".format(TG[k][0], TG[k][1]),
                             h1=round(float(h1[k][i]), 4), h2=round(float(h2[k][i]), 4),
                             h_sum=round(float(h1[k][i] + h2[k][i]), 4),
                             excess=round(float(h1[k][i] + h2[k][i] - 1), 4)))
            print("  [{0}] {1} {2} band{3} h1={4:.4f} h2={5:.4f} sum={6:.4f}".format(
                oc, r["cohort"], r["id_u"], k + 1, h1[k][i], h2[k][i], h1[k][i] + h2[k][i]),
                flush=True)
    cif_clip = cif_from_h(h1, h2, "clip")
    cif_rs = cif_from_h(h1, h2, "rescale")
    dmax = float(np.abs(cif_clip - cif_rs).max())
    n_changed_person = int((np.abs(cif_clip - cif_rs) > 0).sum())
    pred = pd.read_pickle(os.path.join(RES, "pred_{0}.pkl".format(oc)))
    popm = pop.loc[:, ~pop.columns.duplicated()]
    popm = popm.merge(pred[["id", "cohort", "risk_ml"]], on=["id", "cohort"], how="inner")
    # 逐位一致性哨兵: 本脚本重训 risk 与线上 pred 完全一致 (clip 规则, 全 pop 口径)
    assert np.abs(cif_clip - popm["risk_ml"].values).max() <= 1e-9, "重训与线上预测不一致"
    mb_ext = popm["cohort"].isin(m8.EXT).to_numpy()   # 全 pop 层的外验位置掩码
    cif_clip_e = cif_clip[mb_ext]
    cif_rs_e = cif_rs[mb_ext]
    popm = popm[mb_ext].reset_index(drop=True)   # 仅外验池 (2026-10-22 修正)
    ev_c, tv_c = ("eA", "t_A") if oc in ("A", "C") else ("eB", "t_B")
    popm["event"] = popm[ev_c]
    popm["t_ev"] = popm[tv_c]
    mm = ((popm["t_ev"].notna() & (popm["t_ev"] <= H)) |
          (popm["t_D"].notna() & (popm["t_D"] <= H)) |
          (popm["t_cens"] >= H))
    mb = mm.to_numpy()          # 位置布尔掩码 (与 cif_clip_e/cif_rs_e 同序)
    d = popm[mm]
    y = ((d["t_ev"] <= H) & (d["event"] == 1)).astype(float).values
    auc_clip = roc_auc_score(y, cif_clip_e[mb])
    auc_rs = roc_auc_score(y, cif_rs_e[mb])
    # 校准指标 + 排序变化计数 (专家问题三)
    from sklearn.linear_model import LogisticRegression
    EPS = 1e-4

    def calblock(pv):
        lgv = np.log(np.clip(pv, EPS, 1 - EPS) / (1 - np.clip(pv, EPS, 1 - EPS)))
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(lgv.reshape(-1, 1), y)
        q = pd.qcut(pd.Series(pv).rank(method="first"), 10, labels=False)
        ici = 0.0
        for b in range(10):
            msk = (q == b).values
            if msk.any():
                ici += msk.sum() * abs(y[msk].mean() - pv[msk].mean())
        return round(float(lr.coef_[0][0]), 3), round(float(ici / len(y)), 4)

    sl_c, ici_c = calblock(cif_clip_e[mb])
    sl_r, ici_r = calblock(cif_rs_e[mb])
    n_rank_change = int((pd.Series(cif_rs_e[mb]).rank(method="first").values !=
                         pd.Series(cif_clip_e[mb]).rank(method="first").values).sum())
    impacts.append(dict(outcome=oc,
                        n_units=int(sum(1 for r in rows if r["outcome"] == oc)),
                        n_person_changed=n_changed_person,
                        cif_max_abs_diff=round(dmax, 6),
                        auc_clip=round(float(auc_clip), 4),
                        auc_rescale=round(float(auc_rs), 4),
                        auc_diff=round(float(abs(auc_clip - auc_rs)), 6),
                        slope_clip=sl_c, slope_rescale=sl_r,
                        ici_clip=ici_c, ici_rescale=ici_r,
                        n_rank_change=n_rank_change))
    print("  [{0}] CIF max|clip-rescale|={1:.2e}, AUC {2:.4f} vs {3:.4f}".format(
        oc, dmax, auc_clip, auc_rs), flush=True)

pd.DataFrame(rows).to_csv(os.path.join(RES, "tables", "p03_violation_units.csv"),
                          index=False, encoding="utf-8-sig")
pd.DataFrame(impacts).to_csv(os.path.join(RES, "tables", "p03_violation_impact.csv"),
                             index=False, encoding="utf-8-sig")
print(pd.DataFrame(impacts).to_string(index=False))
print("DONE 37")

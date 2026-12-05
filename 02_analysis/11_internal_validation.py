# -*- coding: utf-8 -*-
"""Ten-fold participant-level cross-validation with out-of-fold discrimination and calibration."""
import os, sys, json
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = r"D:\课题资料\论文\cardio_diabetol\data"
RES = r"D:\课题资料\论文\cardio_diabetol\results"
TAB = os.path.join(RES, "tables")
SEED = 2026
TRAIN = ["HRS", "SHARE", "ELSA"]
EXT = ["CHARLS", "MHAS", "KLoSA"]
H = 5.0
FEATS = ["age", "sex", "edu", "married", "bmi", "bmi_change", "chrn", "smoke3", "drink",
         "active_b", "depress_b", "srh_poor", "adl_any", "hibp", "cancre", "lung"]

# 复用 08 的机制
import importlib.util
spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE, "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)

def model_pop(bl, outcome):
    return m8.model_pop(bl, outcome).dropna(subset=["t_cens"])

def run_cv(pop, outcome, k=10):
    tr = pop[pop.cohort.isin(TRAIN)].reset_index(drop=True)
    pp_all = m8.person_period(tr)
    pids = tr[["id", "cohort"]].reset_index(drop=True)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=SEED)
    oof = np.full(len(tr), np.nan)
    fold_rows = []
    for fi, (tri, tei) in enumerate(skf.split(pids, pids["cohort"])):
        # 2026-10-22 修复 (专家 P0-1): 原写法取原始 id 与 pp.pid(位置索引)不在同一空间,
        # 导致重拟合训练折混入真实测试折参与者。位置索引本身即人键。
        fold_ids = set(int(i) for i in tei)
        mask_tr = ~pp_all["pid"].isin(fold_ids)
        mask_te = pp_all["pid"].isin(fold_ids)
        assert (mask_tr | mask_te).all() and not (mask_tr & mask_te).any()
        assert set(pp_all.loc[mask_te, "pid"]).isdisjoint(set(pp_all.loc[mask_tr, "pid"]))
        m1, m2 = m8.fit_xgb(pp_all[mask_tr], FEATS, seed=SEED + fi)
        te_person = tr.loc[tei].reset_index(drop=True)
        risk = m8.cif5(m1, m2, te_person, FEATS)
        oof[tei] = risk
        # 折内 5 年评估
        d = te_person
        d5 = d[(d["t_ev"].notna() & (d["t_ev"] <= H)) |
               (d["t_D"].notna() & (d["t_D"] <= H)) |
               (d["t_cens"] >= H)]
        r5 = risk[(d["t_ev"].notna() & (d["t_ev"] <= H)) |
                  (d["t_D"].notna() & (d["t_D"] <= H)) |
                  (d["t_cens"] >= H)]
        y5 = ((d5["t_ev"] <= H) & (d5["event"] == 1)).astype(float)
        eps = 1e-4
        lg = np.log(np.clip(r5, eps, 1 - eps) / (1 - np.clip(r5, eps, 1 - eps)))
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(np.asarray(lg).reshape(-1, 1), y5)
        fold_rows.append(dict(fold=fi + 1, n=len(d5), events=int(y5.sum()),
                              auc=round(float(roc_auc_score(y5, r5)), 3),
                              auprc=round(float(average_precision_score(y5, r5)), 3),
                              brier=round(float(brier_score_loss(y5, r5)), 4),
                              calib_slope=round(float(lr.coef_[0][0]), 2)))
        print(f"  [CV {outcome} fold {fi+1}/{k}] auc={fold_rows[-1]['auc']}", flush=True)
    # 池化 OOF
    d5m = ((tr["t_ev"].notna() & (tr["t_ev"] <= H)) |
           (tr["t_D"].notna() & (tr["t_D"] <= H)) |
           (tr["t_cens"] >= H)).to_numpy()
    y5 = (((tr["t_ev"] <= H) & (tr["event"] == 1)).to_numpy().astype(float))[d5m]
    r5 = np.asarray(oof)[d5m]
    ok = ~np.isnan(r5)
    y5, r5 = y5[ok], r5[ok]
    pooled_auc = roc_auc_score(y5, r5)
    folds = pd.DataFrame(fold_rows)
    mean_auc, sd_auc = folds["auc"].mean(), folds["auc"].std()
    # apparent (同 08)
    app = json.load(open(os.path.join(RES, f"metrics_{outcome}.json")))
    app_auc = None
    for key in ["ML_pooled_all"]:
        if key in app:
            app_auc = app[key]["auc"]
    out = dict(cv_mean_auc=round(float(mean_auc), 3), cv_sd_auc=round(float(sd_auc), 3),
               cv_pooled_oof_auc=round(float(pooled_auc), 3),
               apparent_auc=app_auc,
               optimism=round(float((app_auc or np.nan) - mean_auc), 3),
               cv_mean_brier=round(float(folds["brier"].mean()), 4),
               cv_mean_slope=round(float(folds["calib_slope"].mean()), 2))
    folds.to_csv(os.path.join(TAB, f"cv_{outcome}.csv"), index=False)
    json.dump(out, open(os.path.join(RES, f"cv_metrics_{outcome}.json"), "w"), indent=1)
    print(f"  [{outcome}] CV mean AUC {mean_auc:.3f}±{sd_auc:.3f}, pooled OOF {pooled_auc:.3f}, "
          f"apparent {app_auc}, optimism {out['optimism']}", flush=True)
    return out

def thresholds(pop, outcome):
    """外验池化主模型阈值指标 @10/20% (重校准前)"""
    ext = pop[pop.cohort.isin(EXT)].reset_index(drop=True)
    d = ext[(ext["t_ev"].notna() & (ext["t_ev"] <= H)) |
            (ext["t_D"].notna() & (ext["t_D"] <= H)) |
            (ext["t_cens"] >= H)].copy()
    y = ((d["t_ev"] <= H) & (d["event"] == 1)).astype(float)
    p = pd.read_pickle(os.path.join(RES, f"pred_{outcome}.pkl"))
    d = d.merge(p, on=["id", "cohort"], how="left")
    risk = d["risk_ml"]
    rows = []
    for th in [0.10, 0.20]:
        flag = risk >= th
        tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum())
        fn = int((~flag & (y == 1)).sum()); tn = int((~flag & (y == 0)).sum())
        rows.append(dict(outcome=outcome, threshold=th, flagged_pct=round(100 * flag.mean(), 1),
                         sensitivity=round(tp / (tp + fn), 3), specificity=round(tn / (tn + fp), 3),
                         ppv=round(tp / (tp + fp), 3) if tp + fp else None,
                         npv=round(tn / (tn + fn), 3)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB, f"thresholds_{outcome}.csv"), index=False)
    print(t.to_string(index=False), flush=True)
    return t

if __name__ == "__main__":
    bl = m8.load()
    for oc in ["A", "B", "C"]:
        print(f"##### {oc} #####", flush=True)
        pop = model_pop(bl, oc)
        run_cv(pop, oc)
        thresholds(pop, oc)
    print("ALL DONE")

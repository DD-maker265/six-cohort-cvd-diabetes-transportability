# -*- coding: utf-8 -*-
"""Second model specification for the cardiovascular outcome."""
import os, sys, json
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = r"D:\课题资料\论文\cardio_diabetol\results"
TAB = os.path.join(RES, "tables")
DATA = r"D:\课题资料\论文\cardio_diabetol\data"
SEED = 2026
H = 5.0

import importlib.util
spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE, "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)
FEATS = m8.FEATS

def eval5(d, risk):
    m = ((d["t_ev"].notna() & (d["t_ev"] <= H)) |
         (d["t_D"].notna() & (d["t_D"] <= H)) |
         (d["t_cens"] >= H)).to_numpy()
    d = d[m]; r = np.asarray(risk)[m]
    y = ((d["t_ev"] <= H) & (d["event"] == 1)).astype(float)
    eps = 1e-4
    lg = np.log(np.clip(r, eps, 1 - eps) / (1 - np.clip(r, eps, 1 - eps)))
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(np.asarray(lg).reshape(-1, 1), y)
    return dict(n=len(d), events=int(y.sum()), auc=round(float(roc_auc_score(y, r)), 3),
                brier=round(float(brier_score_loss(y, r)), 4),
                calib_slope=round(float(lr.coef_[0][0]), 2))

if __name__ == "__main__":
    bl = m8.load()
    out = {}
    # ---- ② SHARE+ELSA 训练的 CVD 设定 ----
    pop = m8.model_pop(bl, "A").dropna(subset=["t_cens"]).reset_index(drop=True)
    tr = pop[pop.cohort.isin(["SHARE", "ELSA"])].reset_index(drop=True)
    pp = m8.person_period(tr)
    m1, m2 = m8.fit_xgb(pp, FEATS, seed=SEED)
    risk_all = m8.cif5(m1, m2, pop, FEATS)
    pop["risk2"] = risk_all
    rows = [dict(setting="SHARE+ELSA training", pop="train (SHARE+ELSA)", **eval5(pop[pop.cohort.isin(["SHARE", "ELSA"])].reset_index(drop=True), pop[pop.cohort.isin(["SHARE", "ELSA"])]["risk2"]))]
    for c in m8.EXT:
        d = pop[pop.cohort == c].reset_index(drop=True)
        rows.append(dict(setting="SHARE+ELSA training", pop=f"ext {c}", **eval5(d, d["risk2"])))
    ext = pop[pop.cohort.isin(m8.EXT)].reset_index(drop=True)
    rows.append(dict(setting="SHARE+ELSA training", pop="ext pooled", **eval5(ext, ext["risk2"])))
    print("(A) SHARE+ELSA spec:", rows, flush=True)
    # ---- ① 持续自报定义: 新发DM要求下一有效波仍=1 (CHARLS/MHAS/KLoSA) ----
    popB = m8.model_pop(bl, "B").dropna(subset=["t_cens"]).reset_index(drop=True)
    # 需要 pw 判定持续性: 读 CHARLS pw, dm 序列
    pw_charls = pd.read_pickle(os.path.join(DATA, "pw_CHARLS.pkl"))
    pw_charls = pw_charls.sort_values(["id", "wave"])
    dm_seq = pw_charls.groupby("id")["diab"].apply(list).to_dict()
    wav_seq = pw_charls.groupby("id")["wave"].apply(list).to_dict()

    def persistent(dm_wave, wid):
        """dm_wave 后的下一个有记录波仍=1"""
        import numpy as np
        if pd.isna(dm_wave):
            return 0.0
        seq = dm_seq.get(wid); ws = wav_seq.get(wid)
        if not seq:
            return 0.0
        for k, w in enumerate(ws):
            if w == int(dm_wave) and k + 1 < len(seq):
                nxt = seq[k + 1]
                return 1.0 if nxt == 1 else 0.0
        return 0.0
    charls = popB[popB.cohort == "CHARLS"].copy()
    charls["eBp"] = [persistent(w, i) for w, i in zip(charls["dm_wave"], charls["id"])]
    # 用主模型预测 CHARLS, 但结局改持续定义
    p = pd.read_pickle(os.path.join(RES, "pred_B.pkl"))
    charls = charls.merge(p, on=["id", "cohort"], how="left")
    rows2 = [dict(setting="persistent self-report", pop=f"CHARLS (eB strict, events={int(charls['eBp'].sum())})",
                  **eval5(charls.assign(event=charls["eBp"]), charls["risk_ml"]))]
    print("(B) persistent DM:", rows2, flush=True)
    # ---- 汇总 ----
    df = pd.DataFrame(rows + rows2)
    df.to_csv(os.path.join(TAB, "s6_cvd_secspec.csv"), index=False)
    json.dump(rows + rows2, open(os.path.join(RES, "cvd_secspec.json"), "w"), indent=1)
    print(df.to_string(index=False))
    print("DONE")

# -*- coding: utf-8 -*-
"""CHARLS biomarker cross-check of self-reported diabetes."""
import os, sys, json
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression

sys.stdout.reconfigure(encoding="utf-8")
RES = r"D:\课题资料\论文\cardio_diabetol\results"
TAB = os.path.join(RES, "tables")
DATA = r"D:\课题资料\论文\cardio_diabetol\data"
BLOOD_DIR = r"D:\课题资料\论文\global_aging\harmonized\Charls\blood_extract"
H = 5.0

import importlib.util
spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE := os.path.dirname(os.path.abspath(__file__)), "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)

def load_blood(fp, idcol, glu, hba):
    df, _ = pyreadstat.read_dta(fp, usecols=[idcol, glu, hba])
    df = df.rename(columns={idcol: "id", glu: "glu", hba: "hba1c"})
    df["id"] = df["id"].astype(str).str.strip()
    # 2011 原版 11 位 ID -> 12 位: 第 10 位插 '0' (CHARLS 官方跨波映射规则)
    df.loc[df["id"].str.len() == 11, "id"] = df["id"].str[:9] + "0" + df["id"].str[9:]
    for c in ["glu", "hba1c"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[~df["hba1c"].between(3, 20), "hba1c"] = np.nan
    df.loc[~df["glu"].between(50, 600), "glu"] = np.nan
    return df.drop_duplicates("id")

if __name__ == "__main__":
    import pyreadstat
    b1 = load_blood(os.path.join(BLOOD_DIR, "Blood_20140429.dta"), "ID", "newglu", "newhba1c")
    b2 = load_blood(os.path.join(BLOOD_DIR, "Blood.dta"), "ID", "bl_glu", "bl_hbalc")
    print(f"blood A(20140429) n={len(b1)} with hba1c={b1.hba1c.notna().sum()}, glu={b1.glu.notna().sum()}")
    print(f"blood B(Blood)    n={len(b2)} with hba1c={b2.hba1c.notna().sum()}, glu={b2.glu.notna().sum()}")

    bl = m8.load()
    pop = m8.model_pop(bl, "B").dropna(subset=["t_cens"]).reset_index(drop=True)
    ch = pop[pop.cohort == "CHARLS"].copy()
    ch["id"] = ch["id"].astype(str).str.strip()
    print(f"CHARLS outcome-B baselines: {len(ch)}, by wave0: {ch.wave0.value_counts().to_dict()}")

    # 波次归属: 与各基线波人群的 ID 匹配率
    for name, b in [("A(20140429)", b1), ("B(Blood)", b2)]:
        rates = {int(w): round(b["id"].isin(ch.loc[ch.wave0 == w, "id"]).mean(), 3) for w in sorted(ch.wave0.unique())}
        print(f"  {name} baseline-wave match rates: {rates}")

    # 两个文件合并 (ID 去重, 任一文件有值即用)
    bl_all = pd.concat([b1.assign(src="A"), b2.assign(src="B")]).drop_duplicates("id", keep="first")
    ch = ch.merge(bl_all, on="id", how="left")
    ch["lab_dm"] = ((ch["hba1c"] >= 6.5) | (ch["glu"] >= 126)).astype(float)
    ch.loc[ch["hba1c"].isna() & ch["glu"].isna(), "lab_dm"] = np.nan

    withlab = ch["lab_dm"].notna().sum()
    undx = ((ch["lab_dm"] == 1) & (ch["diab"] == 0)).sum()
    print(f"with labs: {withlab}, lab-DM(undiagnosed among self-report-neg): {undx}", flush=True)

    p = pd.read_pickle(os.path.join(RES, "pred_B.pkl"))
    p["id"] = p["id"].astype(str).str.strip()
    ch = ch.merge(p[["id", "risk_ml"]], on="id", how="left")

    def ev(d):
        m = ((d["t_ev"].notna() & (d["t_ev"] <= 5)) |
             (d["t_D"].notna() & (d["t_D"] <= 5)) |
             (d["t_cens"] >= 5)).to_numpy()
        d = d[m]
        r = d["risk_ml"].to_numpy()
        y = ((d["t_ev"] <= 5) & (d["event"] == 1)).astype(float).to_numpy()
        eps = 1e-4
        lg = np.log(np.clip(r, eps, 1 - eps) / (1 - np.clip(r, eps, 1 - eps)))
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(lg.reshape(-1, 1), y)
        return dict(n=len(d), events=int(y.sum()), auc=round(float(roc_auc_score(y, r)), 3),
                    brier=round(float(brier_score_loss(y, r)), 4),
                    calib_slope=round(float(lr.coef_[0][0]), 2))

    rows = []
    # (a) 主定义 (对照, 与 main 一致)
    rows.append(dict(sample="CHARLS, standard definition (reference)", **ev(ch)))
    # (b) 化验可用子样本
    sub = ch[ch["lab_dm"].notna()].reset_index(drop=True)
    rows.append(dict(sample="CHARLS, biomarker subsample", **ev(sub)))
    # (c) 化验干净 (排除 lab-DM)
    clean = ch[ch["lab_dm"] != 1].reset_index(drop=True)
    rows.append(dict(sample="CHARLS, excluding lab-defined diabetes at baseline", **ev(clean)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB, "s7_charls_lab.csv"), index=False)
    json.dump({"rows": rows,
               "with_labs": int(withlab), "undiagnosed_lab_dm": int(undx),
               "undiagnosed_pct": round(100 * undx / max(1, withlab), 1)},
              open(os.path.join(RES, "charls_lab.json"), "w"), indent=1)
    print(t.to_string(index=False))
    print("DONE")

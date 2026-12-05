# -*- coding: utf-8 -*-
"""Assemble the analysis frame from the built cohorts and derive the modelling predictors."""
import os, sys
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
DATA = r"D:\课题资料\论文\cardio_diabetol\data"
DEP_CUT = {"HRS": 4, "SHARE": 4, "ELSA": 4, "CHARLS": 10, "MHAS": 5, "KLoSA": 10}
FCOLS = ["bmi", "smoke3", "drink", "active_b", "depress_b", "srh_poor", "adl_any",
         "hibp", "cancre", "lung"]

def prep_cohort(coh, pw):
    pw = pw.sort_values(["id", "wave"]).reset_index(drop=True)
    if coh != "KLoSA":
        pw["adl_any"] = np.where(pw["adl"].notna(), (pw["adl"] >= 1).astype(float), np.nan)
        pw["srh_poor"] = np.where(pw["srh"].between(1, 5), (pw["srh"] >= 4).astype(float), np.nan)
        pw["srh_poor"] = pd.Series(pw["srh_poor"], index=pw.index).where(pw["srh"].notna())
    else:
        pw["srh_poor"] = pw["srh"]          # KLoSA 已 0/1 (1=poor)
    if "activ" in pw.columns:
        act = pw["activ"]
    elif "active" in pw.columns:
        act = pw["active"]                  # KLoSA 列名
    else:
        act = pd.Series(np.nan, index=pw.index)   # MHAS 无活动变量
    if coh in ("HRS", "SHARE"):             # 1=每天..4=从不 -> 每月及以上
        pw["active_b"] = np.where(act.between(1, 5), (act <= 3).astype(float), np.nan)
    elif coh == "ELSA":                     # 2026-10-21: vgactx_e 为 2-5 标度 (2=>1次/周,3=1次/周,4=1-3次/月,5=从不; 负值=缺失码)
        act_n = pd.to_numeric(act, errors="coerce").where(act > 0)
        pw["active_b"] = np.where(act_n.between(2, 5), (act_n <= 4).astype(float), np.nan)
    else:                                   # CHARLS/KLoSA 已 0/1; MHAS 缺
        pw["active_b"] = act.where(act.isin([0, 1]))
    pw["depress_b"] = np.where(pw["depress"].notna(),
                               (pw["depress"] >= DEP_CUT[coh]).astype(float), np.nan)
    sv, sn = pw["smokev"], pw["smoken"]
    pw["smoke3"] = np.nan
    pw.loc[sv == 0, "smoke3"] = 0.0
    pw.loc[(sv == 1) & (sn == 0), "smoke3"] = 1.0
    pw.loc[(sv == 1) & (sn == 1), "smoke3"] = 2.0
    pw.loc[(sv == 1) & sn.isna(), "smoke3"] = 1.0
    pw["bmi"] = pd.to_numeric(pw["bmi"], errors="coerce")
    pw.loc[~pw["bmi"].between(12, 60), "bmi"] = np.nan
    chrn_cols = []
    for c in ["hibp", "diab", "heart", "stroke", "cancre", "lung"]:
        if c in pw.columns:
            pw[c] = pd.to_numeric(pw[c], errors="coerce").where(pw[c].isin([0, 1]))
            chrn_cols.append(c)
    pw["chrn"] = pw[chrn_cols].sum(axis=1, min_count=4) if chrn_cols else np.nan
    pw["dead"] = pd.to_numeric(pw["dead"], errors="coerce").fillna(0).astype(float)
    # 前一波 BMI 及其年份 (轨迹特征用): 组内 shift 一行
    pw = pw.sort_values(["id", "wyear"])
    pw["bmi_prev"] = pw.groupby("id")["bmi"].shift(1)
    pw["wyear_prevbmi"] = pw.groupby("id")["wyear"].shift(1)
    return pw

def carry_forward(pw, cols, max_gap=6):
    pw = pw.sort_values(["id", "wyear"]).copy()
    cols = [c for c in cols if c in pw.columns]
    for c in cols:
        v = pw[c]
        filled = pw.groupby("id")[c].ffill()
        last_year = pw["wyear"].where(v.notna())
        last_year = last_year.groupby(pw["id"]).ffill()
        gap = pw["wyear"] - last_year
        ok = v.notna() | (filled.notna() & gap.notna() & (gap <= max_gap))
        pw[c + "_f"] = np.where(v.notna(), v, np.where(ok, filled, np.nan))
    return pw

def build_frame(coh):
    pw = pd.read_pickle(os.path.join(DATA, f"pw_{coh}.pkl"))
    dmap = {}
    if coh == "KLoSA":
        dpath = os.path.join(DATA, "klosa_deaths.csv")
        if os.path.exists(dpath):
            ddf = pd.read_csv(dpath)
            dmap = dict(zip(ddf["id"], ddf["exit_wave"]))
    pw = prep_cohort(coh, pw)
    w2y = pw.drop_duplicates("wave").set_index("wave")["wyear"].to_dict()
    pw["informative"] = pw[["diab", "heart", "stroke", "dead"]].notna().any(axis=1)
    fcols = [c for c in FCOLS if c in pw.columns]
    pw = carry_forward(pw, fcols)
    elig = pw[pw["age"].ge(60) & pw[["diab", "heart", "stroke"]].notna().all(axis=1)
              & pw["sex"].notna()].sort_values(["id", "wave"])
    base = elig.groupby("id", as_index=False).first()
    keep = (["id", "cohort", "wave", "wyear", "age", "sex", "edu", "married", "chrn",
             "bmi_prev", "wyear_prevbmi"]
            + [c + "_f" for c in fcols] + ["diab", "heart", "stroke"])
    bl = base[keep].rename(columns={"wave": "wave0", "wyear": "wyear0"})
    # 随访信息
    info_w = pw[pw["informative"]][["id", "wave", "wyear", "diab", "heart", "stroke", "dead"]]
    sub_all = {i: g for i, g in info_w.groupby("id")}
    rows = []
    for r in bl.itertuples():
        sub = sub_all.get(r.id)
        if sub is None:
            continue
        sub = sub[sub["wave"] >= r.wave0]
        if sub["wave"].max() is np.nan or len(sub) <= 1:
            continue
        hd = sub.loc[sub["heart"] == 1, "wave"]
        st = sub.loc[sub["stroke"] == 1, "wave"]
        db = sub.loc[sub["diab"] == 1, "wave"]
        dw = sub.loc[sub["dead"] == 1, "wave"]
        if r.id in dmap:                        # KLoSA 死亡对照表
            dw = pd.Series([dmap[r.id]])
        cands = [w for w in [hd.min(), st.min()] if pd.notna(w)]
        cvd_w = int(min(cands)) if cands else np.nan
        d = dict(id=r.id, cvd_wave=cvd_w,
                 dm_wave=(int(db.min()) if len(db) else np.nan),
                 death_wave=(int(dw.min()) if len(dw) else np.nan),
                 last_wave=int(sub["wave"].max()))
        rows.append(d)
    fu = pd.DataFrame(rows)
    bl = bl.merge(fu, on="id", how="left")
    bl = bl[bl["last_wave"] > bl["wave0"]].copy()
    bl["t_cens"] = bl["last_wave"].map(w2y) - bl["wyear0"]
    bl["t_A"] = bl["cvd_wave"].map(w2y) - bl["wyear0"]
    bl["t_B"] = bl["dm_wave"].map(w2y) - bl["wyear0"]
    w2y_ext = dict(w2y)
    for _w, _y in [(8, 2020), (9, 2022), (10, 2024)]:
        if _w not in w2y_ext:
            w2y_ext[_w] = _y
    bl["t_D"] = bl["death_wave"].map(w2y_ext) - bl["wyear0"]
    bl["bmi_change"] = np.where(
        bl["bmi_prev"].notna() & bl["bmi_f"].notna() & ((bl["wyear0"] - bl["wyear_prevbmi"]) <= 12),
        bl["bmi_f"] - bl["bmi_prev"], np.nan)
    # 跨队列复合唯一 ID (专家 P1-1: 防不同队列原始编号碰撞; 队列内 merge 仍可用原始 id)
    bl["id_u"] = coh + "|" + bl["id"].astype(str)
    assert bl["id_u"].nunique() == len(bl), f"[{coh}] id_u 不唯一"
    bl["eA"] = bl["t_A"].notna().astype(float)
    bl["eB"] = bl["t_B"].notna().astype(float)
    bl.to_pickle(os.path.join(DATA, f"bl_{coh}.pkl"))
    print(f"  [{coh}] baseline N={len(bl)}, CVD={int(bl['eA'].sum())}, DM={int(bl['eB'].sum())}, "
          f"死亡={int(bl['t_D'].notna().sum())}, 中位随访={bl['t_cens'].median():.0f}y", flush=True)
    return bl

if __name__ == "__main__":
    for coh in ["HRS", "SHARE", "ELSA", "CHARLS", "MHAS", "KLoSA"]:
        print(f"=== {coh} ===", flush=True)
        build_frame(coh)
    print("DONE")

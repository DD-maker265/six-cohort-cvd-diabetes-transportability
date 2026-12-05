# -*- coding: utf-8 -*-
"""Build the analysis cohorts: personal baselines, outcome indicators, deaths and follow-up (outcomes A/B/C)."""
import pyreadstat, os, sys
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
BASE = r"D:\课题资料\论文\global_aging\harmonized"
DATA = r"D:\课题资料\论文\cardio_diabetol\data"
os.makedirs(DATA, exist_ok=True)

def show(coh, Lw, cols):
    """编码核查打印"""
    for c in cols:
        if c in Lw.columns and Lw[c].notna().any():
            d = Lw[c].value_counts(dropna=False).head(8).to_dict()
            print(f"  [{coh}] {c}: {d}")

# ---------- 通用: harmonized 宽表 -> 长表 ----------
def gw_long(coh, fp, waves, idcol, wyear, spec, person_cols):
    """spec: std -> suffix(str|None); 读所有存在的 r{i}<sfx> 列"""
    _, meta = pyreadstat.read_dta(fp, metadataonly=True)
    names = set(meta.column_names)
    use, rename = [idcol], {}
    for i in waves:
        for std, sfx in spec.items():
            s = sfx[i] if isinstance(sfx, dict) else sfx
            if s is None:
                continue
            c = f"r{i}{s}"
            if c in names:
                use.append(c)
                rename[c] = f"{std}_{i}"
    for pc in person_cols:
        if pc in names and pc not in use:
            use.append(pc)
    print(f"  [{coh}] reading {len(use)}/{len(names)} cols", flush=True)
    df, _ = pyreadstat.read_dta(fp, usecols=sorted(set(use)))
    df = df.rename(columns=rename)
    recs = []
    for i in waves:
        w = pd.DataFrame({"id": df[idcol].values, "wave": i, "wyear": wyear.get(i, i)})
        for std in spec:
            w[std] = df[f"{std}_{i}"] if f"{std}_{i}" in df.columns else np.nan
        for pc in person_cols:
            if pc in df.columns:
                w[pc] = df[pc].values
        recs.append(w)
    return pd.concat(recs, ignore_index=True)

def bin01(s):
    s = pd.to_numeric(s, errors="coerce")
    s = s.where(s.isin([0, 1]))
    return s

# ---------- HRS ----------
def build_hrs():
    fp = os.path.join(BASE, "HRS", "RAND", "randhrs1992_2022v1.dta")
    waves = range(1, 16)
    wy = {i: 1992 + 2 * (i - 1) for i in waves}
    spec = dict(age="agem_b", diab="diabe", heart="hearte", stroke="stroke", hibp="hibpe",
                cancre="cancre", lung="lunge",
                bmi="bmi", smokev="smokev", smoken="smoken", drink="drink", mstat="mstat",
                srh="shlt", adl="adlw", dead="iwstat",
                activ={i: ("vgactx" if i >= 7 else None) for i in waves},
                depress={i: ("cesd" if i >= 2 else None) for i in waves})
    Lw = gw_long("HRS", fp, waves, "hhidpn", wy, spec, ["ragender", "raedyrs", "ramstat"])
    Lw["age"] = pd.to_numeric(Lw["age"], errors="coerce") / 12.0
    Lw["sex"] = Lw["ragender"].map({1: 1.0, 2: 0.0})
    e = pd.to_numeric(Lw["raedyrs"], errors="coerce")
    Lw["edu"] = np.select([e < 12, e == 12], [0.0, 1.0], default=2.0).astype(float)
    Lw.loc[e.isna(), "edu"] = np.nan
    m = pd.to_numeric(Lw["mstat"], errors="coerce")
    Lw["married"] = m.isin([1, 2, 3, 8]).astype(float)
    Lw.loc[m.isna(), "married"] = np.nan
    Lw["hibp"] = bin01(Lw["hibp"]); Lw["diab"] = bin01(Lw["diab"])
    Lw["heart"] = bin01(Lw["heart"]); Lw["stroke"] = bin01(Lw["stroke"])
    Lw["drink"] = bin01(Lw["drink"]); Lw["smokev"] = bin01(Lw["smokev"]); Lw["smoken"] = bin01(Lw["smoken"])
    show("HRS", Lw, ["adl", "activ", "depress", "srh", "drink"])
    # iwstat: 5=death
    Lw["dead"] = (pd.to_numeric(Lw["dead"], errors="coerce") == 5).astype(float)
    Lw["activ"] = pd.to_numeric(Lw["activ"], errors="coerce")
    Lw["depress"] = pd.to_numeric(Lw["depress"], errors="coerce")
    Lw["srh"] = pd.to_numeric(Lw["srh"], errors="coerce")
    Lw["bmi"] = pd.to_numeric(Lw["bmi"], errors="coerce")
    Lw["cohort"] = "HRS"
    return Lw

# ---------- SHARE ----------
def build_share():
    fp = os.path.join(BASE, "SHARE", "gh", "GH_SHARE_g_rel9-0-0_ALL_datasets_stata", "GH_SHARE_g.dta")
    waves = [1, 2, 4, 5, 6, 7, 8, 9]
    wy = {1: 2004, 2: 2006, 4: 2010, 5: 2012, 6: 2014, 7: 2016, 8: 2018, 9: 2021}
    spec = dict(age="agey", diab="diabe", heart="hearte", stroke="stroke", hibp="hibpe",
                cancre="cancre", lung="lunge",
                bmi="bmi", smokev="smokev", smoken="smoken", drink="drink3m", mstat="mstat",
                activ="vgactx", depress="eurod", srh="shlt", adl="adla", dead="iwstat")
    Lw = gw_long("SHARE", fp, waves, "mergeid", wy, spec, ["ragender", "raeducl"])
    Lw["sex"] = Lw["ragender"].map({1: 1.0, 2: 0.0})
    e = pd.to_numeric(Lw["raeducl"], errors="coerce")
    Lw["edu"] = e.map({1: 0.0, 2: 1.0, 3: 2.0})
    m = pd.to_numeric(Lw["mstat"], errors="coerce") if "mstat" in Lw else pd.Series(np.nan, index=Lw.index)
    Lw["married"] = m.isin([1, 3]).astype(float)
    Lw.loc[m.isna(), "married"] = np.nan
    for c in ["hibp", "diab", "heart", "stroke", "drink", "smokev", "smoken"]:
        Lw[c] = bin01(Lw[c])
    show("SHARE", Lw, ["activ", "depress", "srh", "drink", "adl", "mstat"])
    Lw["dead"] = (pd.to_numeric(Lw["dead"], errors="coerce") == 5).astype(float)
    for c in ["activ", "depress", "srh", "bmi"]:
        Lw[c] = pd.to_numeric(Lw[c], errors="coerce")
    Lw["cohort"] = "SHARE"
    return Lw

# ---------- ELSA ----------
def build_elsa():
    fp = os.path.join(BASE, "ELSA", "data", "UKDA-5050-stata", "stata", "stata13_se", "gh_elsa_h.dta")
    waves = range(1, 11)
    wy = {i: 2002 + 2 * (i - 1) for i in waves}; wy[10] = 2021
    spec = dict(age="agey", diab="diabe", heart="hearte", stroke="stroke", hibp="hibpe",
                cancre="cancre", lung="lunge",
                bmi="mbmi", smokev="smokev", smoken="smoken", drink="drink", mstat="mstat",
                activ={i: ("vgactx_e" if i <= 8 else None) for i in waves},
                # 2026-10-21 修复: 原映射误用 catracte(白内障)冒充剧烈活动;
                # GH ELSA r{w}vgactx_e = "R Freq vigorous phys activ" (1-4 频次标度, 与 SHARE vgactx 同构)
                depress="cesd", srh="shlt", adl="adla", dead="iwstat")
                # 2026-10-21 修复: GH ELSA 无 rXcesd8, 实际变量 = rXcesd (CESD-8, 0-8 分, w1-w10 全齐);
                # 原 cesd8 拼写致 ELSA depress 全缺失 -> depress_b 全 NaN
    Lw = gw_long("ELSA", fp, waves, "idauniq", wy, spec, ["ragender", "raeducl"])
    Lw["sex"] = Lw["ragender"].map({1: 1.0, 2: 0.0})
    e = pd.to_numeric(Lw["raeducl"], errors="coerce")
    Lw["edu"] = e.map({1: 0.0, 2: 1.0, 3: 2.0})
    m = pd.to_numeric(Lw["mstat"], errors="coerce") if "mstat" in Lw else pd.Series(np.nan, index=Lw.index)
    Lw["married"] = m.isin([1, 3]).astype(float)
    Lw.loc[m.isna(), "married"] = np.nan
    for c in ["hibp", "diab", "heart", "stroke", "smokev", "smoken"]:
        Lw[c] = bin01(Lw[c])
    show("ELSA", Lw, ["drink", "activ", "depress", "srh", "adl"])
    Lw["dead"] = (pd.to_numeric(Lw["dead"], errors="coerce") == 5).astype(float)
    Lw["drink"] = bin01(Lw["drink"])
    for c in ["activ", "depress", "srh", "bmi"]:
        Lw[c] = pd.to_numeric(Lw[c], errors="coerce")
    Lw["cohort"] = "ELSA"
    return Lw

# ---------- CHARLS ----------
def build_charls():
    fp = os.path.join(BASE, "Charls", "H_CHARLS_D", "H_CHARLS_D_Data.dta")
    waves = range(1, 5)
    wy = {1: 2011, 2: 2013, 3: 2015, 4: 2018}
    spec = dict(age="agey", diab="diabe", heart="hearte", stroke="stroke", hibp="hibpe",
                bmi="mbmi", smokev="smokev", smoken="smoken",
                activ="vgact_c", depress="cesd10", srh="shlt", adl="adlwa", dead="iwstat", mstat="mstat",
                cancre="cancre", lung="lunge",
                drink={i: "drinkl" for i in waves})
    Lw = gw_long("CHARLS", fp, waves, "ID", wy, spec, ["ragender", "raeduc_c"])
    Lw["sex"] = Lw["ragender"].map({1: 1.0, 2: 0.0})
    e = pd.to_numeric(Lw["raeduc_c"], errors="coerce")
    Lw["edu"] = e.map({1: 0.0, 2: 0.0, 3: 1.0, 4: 2.0, 5: 2.0})
    m = pd.to_numeric(Lw["mstat"], errors="coerce") if "mstat" in Lw else pd.Series(np.nan, index=Lw.index)
    Lw["married"] = m.isin([1, 3]).astype(float)
    Lw.loc[m.isna(), "married"] = np.nan
    for c in ["hibp", "diab", "heart", "stroke", "smokev", "smoken"]:
        Lw[c] = bin01(Lw[c])
    show("CHARLS", Lw, ["drink", "activ", "depress", "srh", "adl"])
    Lw["dead"] = (pd.to_numeric(Lw["dead"], errors="coerce") == 5).astype(float)
    Lw["activ"] = pd.to_numeric(Lw["activ"], errors="coerce")
    Lw["depress"] = pd.to_numeric(Lw["depress"], errors="coerce")
    Lw["srh"] = pd.to_numeric(Lw["srh"], errors="coerce")
    Lw["bmi"] = pd.to_numeric(Lw["bmi"], errors="coerce")
    Lw["cohort"] = "CHARLS"
    return Lw

# ---------- MHAS ----------
def build_mhas():
    fp = os.path.join(BASE, "MHAS", "H_MHAS_d.dta")
    waves = range(1, 7)
    wy = {1: 2001, 2: 2003, 3: 2012, 4: 2015, 5: 2018, 6: 2021}
    spec = dict(age="agey", diab="diabe", stroke="stroke", hibp="hibpe",
                cancre="cancre",
                bmi="bmi", smokev="smokev", smoken="smoken", drink="drink", mstat="mstat",
                depress="cesd_m", srh="shlt", adl="adla", dead="iwstat",
                heart={i: ("hrtatte" if i >= 4 else None) for i in waves})
    Lw = gw_long("MHAS", fp, waves, "unhhidnp", wy, spec, ["ragender", "raedyrs"])
    Lw["sex"] = Lw["ragender"].map({1: 1.0, 2: 0.0})
    e = pd.to_numeric(Lw["raedyrs"], errors="coerce")
    Lw["edu"] = np.select([e < 12, e == 12], [0.0, 1.0], default=2.0).astype(float)
    Lw.loc[e.isna(), "edu"] = np.nan
    m = pd.to_numeric(Lw["mstat"], errors="coerce") if "mstat" in Lw else pd.Series(np.nan, index=Lw.index)
    Lw["married"] = m.isin([1, 3]).astype(float)
    Lw.loc[m.isna(), "married"] = np.nan
    for c in ["hibp", "diab", "stroke", "drink", "smokev", "smoken"]:
        Lw[c] = bin01(Lw[c])
    show("MHAS", Lw, ["heart", "depress", "srh", "drink", "adl"])
    Lw["dead"] = (pd.to_numeric(Lw["dead"], errors="coerce") == 5).astype(float)
    for c in ["depress", "srh", "bmi"]:
        Lw[c] = pd.to_numeric(Lw[c], errors="coerce")
    Lw["cohort"] = "MHAS"
    return Lw

# ---------- KLoSA ----------
KL_WY = {1: 2006, 2: 2008, 3: 2010, 4: 2012, 5: 2014, 6: 2016, 7: 2018}

def klosa_wave(w):
    tag = f"w{w:02d}"
    fp = os.path.join(BASE, "KloSA", "main", f"{tag}_e.dta")
    _, meta = pyreadstat.read_dta(fp, metadataonly=True, encoding="latin1")
    names = set(meta.column_names)
    yn = {1: 1, 5: 0}
    base_items = {  # 每波同号条目
        "hibp": (f"{tag}C006", yn), "diab": (f"{tag}C011", yn), "cancre": (f"{tag}C016", yn),
        "lung": (f"{tag}C023", yn), "heart": (f"{tag}C033", yn), "stroke": (f"{tag}C038", yn),
        "active": (f"{tag}C108", yn), "smokev": (f"{tag}C116", yn), "smoken": (f"{tag}C117", yn),
        "drink": (f"{tag}C122", yn), "srh": (f"{tag}C001", {1: 0, 2: 0, 3: 0, 4: 1, 5: 1}),
    }
    use = ["pid"] + [c for c, _ in base_items.values() if c in names]
    cesd_items = [f"{tag}C1{i:02d}" for i in range(42, 52)]
    use += [c for c in cesd_items if c in names]
    adl_items = [f"{tag}C20{i}" for i in range(1, 8)]
    use += [c for c in adl_items if c in names]
    use += [c for c in [f"{tag}C105", f"{tag}C107"] if c in names]
    if w == 1:
        use += [c for c in ["w01A003", "w01A006", "w01year1"] if c in names]
    use += [c for c in [f"{tag}gender1"] if c in names]
    df, _ = pyreadstat.read_dta(fp, usecols=list(dict.fromkeys(use)), encoding="latin1")
    rec = pd.DataFrame({"id": df["pid"], "wave": w, "wyear": KL_WY[w]})
    if f"{tag}gender1" in df.columns:
        rec["sex"] = df[f"{tag}gender1"].map({1: 1.0, 5: 0.0})   # KLoSA: 1=男, 5=女 (2026-10-21 修复: 原映射漏掉全部女性)
    for std, (c, m) in base_items.items():
        rec[std] = df[c].map(m) if c in df.columns else np.nan
    if w == 1:
        rec["edu_raw"] = df.get("w01A003")
        rec["mar_raw"] = df.get("w01A006")
        rec["byear"] = pd.to_numeric(df.get("w01year1"), errors="coerce")
    # CES-D 10 (C142-C151): 1-4 计分, C146/C149 反向; score = sum-10
    cvals = []
    for i, c in enumerate(cesd_items):
        if c not in df.columns:
            continue
        v = pd.to_numeric(df[c], errors="coerce")
        v = v.where(v.between(1, 4))
        if (i + 42) in (46, 49):
            v = 5 - v
        cvals.append(v)
    rec["depress"] = (sum(cvals) - 10) if cvals else np.nan
    # ADL: C201-C207 任一 1=需帮助
    acols = [c for c in adl_items if c in df.columns]
    if acols:
        a = df[acols].apply(pd.to_numeric, errors="coerce")
        rec["adl_any"] = (a >= 3).any(axis=1).astype(float).where(a.notna().any(axis=1))
    # BMI
    if f"{tag}C105" in df.columns and f"{tag}C107" in df.columns:
        wt = pd.to_numeric(df[f"{tag}C105"], errors="coerce")
        ht = pd.to_numeric(df[f"{tag}C107"], errors="coerce") / 100.0
        rec["bmi"] = np.where((ht > 1.2) & (ht < 2.3) & wt.between(25, 250), wt / ht**2, np.nan)
    rec["dead"] = 0.0
    print(f"  [KLoSA] {tag}: n={len(rec)}", flush=True)
    return rec

def build_klosa():
    recs = [klosa_wave(w) for w in range(1, 8)]
    Lw = pd.concat(recs, ignore_index=True)
    # 基线人口学 carry(仅 w1 行有值, 组内前向)
    for c in ["edu_raw", "mar_raw", "byear"]:
        Lw[c] = Lw.groupby("id")[c].transform("first")
    Lw["age"] = Lw["wyear"] - pd.to_numeric(Lw["byear"], errors="coerce")
    if "sex" not in Lw.columns:
        Lw["sex"] = np.nan
    Lw["edu"] = pd.to_numeric(Lw["edu_raw"], errors="coerce").map(
        {1: 0.0, 2: 0.0, 3: 0.0, 4: 1.0, 5: 1.0, 6: 2.0, 7: 2.0})
    Lw["married"] = (pd.to_numeric(Lw["mar_raw"], errors="coerce") == 1).astype(float)
    # 慢病跨波累积 (2026-10-22, 专家 P0-2): KLoSA w1=曾诊断口径, w2+="上次访谈以来新诊断"口径;
    # 不累积则晚期基线(w2+)会把"既往已诊断、本次无新诊断(答5或跳答)"者误判为基线无病。
    # 人内 cummax: 首次报告=首发事件语义不变, 基线状态变为真实累积患病。跳答 NaN 由 cummax 跳过。
    for c in ["hibp", "diab", "cancre", "lung", "heart", "stroke"]:
        Lw[c] = Lw.groupby("id")[c].cummax()
    # 死亡: exit 文件 -> 死亡对照表(死者死亡后从主文件消失, 无法在人-波表标记)
    # w02-06 在 exits/(_e 英文版), w07-10 在 exits_full/(官网后续发布版); 死亡随访延至 2024
    death_files = [(w, os.path.join(BASE, "KloSA", "exits", f"w{w:02d}_exit_e.dta"))
                   for w in range(2, 7)]
    death_files += [(w, os.path.join(BASE, "KloSA", "exits_full", fn))
                    for w, fn in [(7, "w07_exit.dta"), (8, "w08_exit.dta"),
                                  (9, "w09_exit.dta"), (10, "w10_exit_20260227.dta")]]
    deaths = []
    for w, fp in death_files:
        if not os.path.exists(fp):
            raise FileNotFoundError(f"KLoSA exit 文件缺失, 死亡随访不完整: {fp}")
        d, _ = pyreadstat.read_dta(fp, usecols=["pid"], encoding="latin1")
        deaths.append(pd.DataFrame({"id": d["pid"].dropna().astype("int64").unique(),
                                    "exit_wave": w}))
        print(f"  [KLoSA] exits w{w:02d}: {len(d)} records", flush=True)
    pd.concat(deaths, ignore_index=True).drop_duplicates("id", keep="first").to_csv(
        os.path.join(DATA, "klosa_deaths.csv"), index=False)
    show("KLoSA", Lw, ["srh", "depress", "adl_any", "edu_raw", "mar_raw"])
    Lw["cohort"] = "KLoSA"
    return Lw

# ---------- 汇总 ----------
if __name__ == "__main__":
    out = {}
    for name, fn in [("HRS", build_hrs), ("SHARE", build_share), ("ELSA", build_elsa),
                     ("CHARLS", build_charls), ("MHAS", build_mhas), ("KLoSA", build_klosa)]:
        print(f"=== {name} ===", flush=True)
        Lw = fn()
        # 统一 ADL
        if "adl_any" not in Lw:
            Lw["adl_any"] = np.nan
        Lw["depress"] = pd.to_numeric(Lw["depress"], errors="coerce")
        Lw.to_pickle(os.path.join(DATA, f"pw_{name}.pkl"))
        out[name] = len(Lw)
        print(f"  saved pw_{name}.pkl rows={len(Lw)}", flush=True)
    print(out)
    print("ALL DONE")

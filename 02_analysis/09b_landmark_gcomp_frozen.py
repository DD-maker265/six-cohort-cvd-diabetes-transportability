# -*- coding: utf-8 -*-
"""Landmark updating and g-computation with frozen released predictions."""
import os, sys, json
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
DATA = r"D:\课题资料\论文\cardio_diabetol\data"
RES = r"D:\课题资料\论文\cardio_diabetol\results"
TAB = os.path.join(RES, "tables")
SEED = 2026
TRAIN = ["HRS", "SHARE", "ELSA"]
EXT = ["CHARLS", "MHAS", "KLoSA"]
H = 5.0
FEATS = ["age", "sex", "edu", "married", "bmi", "bmi_change", "chrn", "smoke3", "drink",
         "active_b", "depress_b", "srh_poor", "adl_any", "hibp", "cancre", "lung"]
RAW_FEATS = ["bmi", "smoke3", "drink", "active_b", "depress_b", "srh_poor", "adl_any",
             "hibp", "cancre", "lung", "edu", "married"]
UPD = ["bmi", "smoke3", "drink", "active_b", "depress_b", "srh_poor", "adl_any",
       "hibp", "cancre", "lung"]
BAND = 2.0

def load():
    bls = []
    for coh in TRAIN + EXT:
        b = pd.read_pickle(os.path.join(DATA, f"bl_{coh}.pkl"))
        b = b.rename(columns={c + "_f": c for c in FEATS if c + "_f" in b.columns})
        b["cohort"] = coh
        bls.append(b)
    al = pd.concat(bls, ignore_index=True)
    for c in FEATS:
        al[c] = pd.to_numeric(al[c], errors="coerce")
    return al

def model_pop(bl, outcome):
    if outcome == "A":
        pop = bl[(bl["heart"] == 0) & (bl["stroke"] == 0)].copy(); ev, t = "eA", "t_A"
    elif outcome == "B":
        pop = bl[bl["diab"] == 0].copy(); ev, t = "eB", "t_B"
    else:
        pop = bl[(bl["diab"] == 1) & (bl["heart"] == 0) & (bl["stroke"] == 0)].copy(); ev, t = "eA", "t_A"
    pop["event"] = pop[ev]
    pop["t_ev"] = pop[t]
    return pop

def bands_rows(pop, feat_source):
    """公共2年带人-期行; feat_source: pop(静态基线)"""
    rows = []
    for r in pop.itertuples():
        tc = float(r.t_cens)
        te = float(r.t_ev) if pd.notna(r.t_ev) else np.inf
        td = float(r.t_D) if pd.notna(r.t_D) else np.inf
        end = min(te, td, tc)
        nb = int(np.ceil(min(end, 22.0) / BAND))
        for k in range(1, nb + 1):
            a, b = (k - 1) * BAND, k * BAND
            if a >= end:
                break
            y1 = 1.0 if (te > a and te <= b and (te <= td or not np.isfinite(td))) else 0.0
            y2 = 1.0 if (td > a and td <= b and not y1) else 0.0
            rows.append((r.Index, a, b, y1, y2))
            if y1 or y2:
                break
    pp = pd.DataFrame(rows, columns=["pid", "t0", "t1", "y_event", "y_death"])
    pp = pp.join(pop[FEATS], on="pid")
    return pp

def fit_pair(pp, feats, seed=SEED):
    common = dict(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=20, eval_metric="logloss",
                  n_jobs=8, random_state=seed, tree_method="hist")
    X = pp[feats + ["t0", "t1"]].values.astype(float)
    m1 = XGBClassifier(**common); m1.fit(X, pp.y_event)
    m2 = XGBClassifier(**common); m2.fit(X, pp.y_death)
    return m1, m2

def cif5(m1, m2, df, feats, t0_offset=0.0):
    grid = [(t0_offset, t0_offset + 2.0), (t0_offset + 2.0, t0_offset + 4.0), (t0_offset + 4.0, t0_offset + 6.0)]
    n = len(df)
    tg = np.array(grid, float)
    F = df[feats].values.astype(float)
    X = np.hstack([np.tile(F, (len(grid), 1)), np.repeat(tg, n, axis=0)])
    h1 = m1.predict_proba(X)[:, 1].reshape(len(grid), n)
    h2 = m2.predict_proba(X)[:, 1].reshape(len(grid), n)
    surv = np.cumprod(np.clip(1 - h1 - h2, 0, 1), axis=0)   # 互斥竞争风险正确递推 (2026-10-21 修复乘积式高估)
    inc = h1 * np.vstack([np.ones(n), surv[:-1]])
    # t0_offset+5 在第三带中点, 线性插值
    cif_prev = inc[:2].sum(axis=0)
    cif_full = inc.sum(axis=0)
    return cif_prev + (cif_full - cif_prev) * 0.5

def updated_at_landmark(pw, pop, lm_years=2.0):
    """每人 landmark 波(首个 wyear>=wyear0+2 的信息波)的时更新协变量"""
    need = ["id", "wave", "wyear"] + UPD
    pwu = pw[need].copy()
    pwu["t"] = pwu["wyear"] - pwu.groupby("id")["wyear"].transform("min")
    pwu = pwu.sort_values(["id", "t"])
    key = pop[["id"]].copy()
    key["lm_t"] = lm_years
    merged = pd.merge_asof(key.sort_values("lm_t"), pwu.sort_values("t"),
                           on="lm_t", by="id", direction="backward",
                           allow_exact_matches=True)
    return merged.set_index(pop.index) if len(merged) == len(pop) else merged

def run_landmark(pw_by_coh, pop, outcome, feats_dyn):
    """landmark 动态预测: 训练=带起点时更新特征的人-期模型; 评估=2年陆标后2-5年窗口"""
    pop = pop.copy()
    pop["id"] = pop["id"].astype(str)
    # 预分组 (O(1) 每人查询); id 统一字符串
    grp = {}
    for coh, pwc in pw_by_coh.items():
        for c in UPD:
            if c not in pwc.columns:
                pwc = pwc.assign(**{c: np.nan})
        pwu = pwc[["id", "wyear"] + UPD].copy()
        pwu["id"] = pwu["id"].astype(str)
        pwu[UPD] = pwu[UPD].apply(pd.to_numeric, errors="coerce")
        pwu = pwu.dropna(how="all", subset=UPD).sort_values(["id", "wyear"])
        grp[coh] = {k: v for k, v in pwu.groupby("id")}

    def bands_for(sub, use_updated):
        rows = []
        static_dyn_cols = []
        for r in sub.itertuples():
            seq = grp.get(r.cohort, {}).get(r.id)
            if seq is None:
                continue
            seq = seq[seq["wyear"] >= r.wyear0]
            te = r.t_ev if pd.notna(r.t_ev) else np.inf
            td = r.t_D if pd.notna(r.t_D) else np.inf
            end = min(te, td, r.t_cens)
            nb = int(np.ceil(min(end, 22.0) / BAND))
            si = 0
            for k in range(1, nb + 1):
                a = (k - 1) * BAND
                if a >= end:
                    break
                while si < len(seq) and seq["wyear"].iloc[si] <= r.wyear0 + a:
                    si += 1
                if si == 0:
                    continue
                fv = seq.iloc[si - 1]
                y1 = 1.0 if (te > a and te <= a + BAND and (te <= td or not np.isfinite(td))) else 0.0
                y2 = 1.0 if (td > a and td <= a + BAND and not y1) else 0.0
                d = dict(pid=r.Index, t0=a, t1=a + BAND, y_event=y1, y_death=y2)
                for c in FEATS:
                    d[c] = getattr(r, c) if c not in UPD else fv[c]
                rows.append(d)
                if y1 or y2:
                    break
        return pd.DataFrame(rows)

    ppd = bands_for(pop[pop.cohort.isin(TRAIN)].reset_index(drop=True), True)
    print(f"  [LM] dynamic person-period rows={len(ppd)}", flush=True)
    m1d, m2d = m8.fit_xgb(ppd, FEATS, tag=f"frozen-LM-{oc}")

    def updated_frame(s):
        s = s.copy()
        s["id"] = s["id"].astype(str)
        out = []
        for coh, ssub in s.groupby("cohort"):
            pwc = pw_by_coh[coh]
            for c in UPD:
                if c not in pwc.columns:
                    pwc = pwc.assign(**{c: np.nan})
            pwu = pwc[["id", "wyear"] + UPD].copy()
            pwu["id"] = pwu["id"].astype(str)
            pwu[UPD] = pwu[UPD].apply(pd.to_numeric, errors="coerce")
            pwu = pwu.dropna(subset=["id"]).dropna(how="all", subset=UPD).groupby(["id", "wyear"], as_index=False).last()
            ssub = ssub.copy()
            ssub["lmw"] = ssub["wyear0"] + 2
            mg = pd.merge_asof(ssub[["id", "lmw"]].sort_values("lmw"),
                               pwu.sort_values("wyear"),
                               left_on="lmw", right_on="wyear", by="id", direction="backward")
            mg = mg.drop_duplicates("id").set_index("id")
            for c in UPD:
                ssub[c + "_u"] = pd.to_numeric(mg[c].reindex(ssub["id"]).values)
            out.append(ssub)
        return pd.concat(out).reset_index(drop=True)

    res = []
    for label, sel in [("ext_pooled", pop.cohort.isin(EXT)),
                       ("train_pooled", pop.cohort.isin(TRAIN))]:
        e = pop[sel].reset_index(drop=True)
        ar = e[(e["t_cens"] > 2) & ~((e["t_ev"] <= 2) & (e["event"] == 1)) & ~(e["t_D"] <= 2)].copy()
        ar = updated_frame(ar)
        y = ((ar["t_ev"] > 2) & (ar["t_ev"] <= 5) & (ar["event"] == 1)).astype(float)
        for cname in ["static", "dynamic"]:
            use = [c + "_u" if (c in UPD and cname == "dynamic") else c for c in FEATS]
            dd = ar[use].copy()
            dd.columns = FEATS
            risk = cif5(m1d, m2d, dd, FEATS, t0_offset=2.0)
            ok = pd.notna(risk)
            auc = roc_auc_score(y[ok], risk[ok]) if 0 < y[ok].sum() < ok.sum() else np.nan
            res.append(dict(window="2-5y", set=label, features=cname, n=int(ok.sum()),
                            events=int(y[ok].sum()), auc=round(float(auc), 3)))
    return pd.DataFrame(res), (m1d, m2d, ppd)

def run_gcomp(m1, m2, pop, outcome):
    """可预防分数: 单因子+联合迁移"""
    shifts = {
        "bmi_18.5-23.9": lambda d: d.assign(bmi=np.where(d["bmi"].between(18.5, 23.9), d["bmi"], 22.0)),
        "no_current_smoke": lambda d: d.assign(smoke3=np.minimum(d["smoke3"], 1.0)),
        "active": lambda d: d.assign(active_b=1.0),
        "no_elev_depress": lambda d: d.assign(depress_b=0.0),
    }
    rows = []
    for label, sel in [("train_pooled", pop.cohort.isin(TRAIN)),
                       ("ext_pooled", pop.cohort.isin(EXT))] +                        [(c, pop.cohort == c) for c in EXT]:
        d = pop[sel].reset_index(drop=True)
        base = cif5(m1, m2, d, FEATS).mean()
        row = dict(pop=label, n=len(d), mean_CIF5=round(float(base), 4))
        allmask = d.copy()
        for nm, f in shifts.items():
            sh = f(d)
            row[nm] = round(float(1 - cif5(m1, m2, sh, FEATS).mean() / base), 4)
        dc = d
        for nm, f in shifts.items():
            dc = f(dc)
        row["combined"] = round(float(1 - cif5(m1, m2, dc, FEATS).mean() / base), 4)
        rows.append(row)
        print(f"  [GC {label}] base={base:.4f} combined={row['combined']}", flush=True)
    gdf = pd.DataFrame(rows)
    # 池化外验 bootstrap CI (1000次)
    ext = pop[pop.cohort.isin(EXT)].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    base = cif5(m1, m2, ext, FEATS)
    boots = {"combined": [], "bmi_18.5-23.9": []}
    def shift_all(d):
        d = d.assign(bmi=np.where(d["bmi"].between(18.5, 23.9), d["bmi"], 22.0),
                     smoke3=np.minimum(d["smoke3"], 1.0),
                     active_b=1.0, depress_b=0.0)
        return d
    for b in range(1000):
        idx = rng.integers(0, len(ext), len(ext))
        eb = ext.iloc[idx].reset_index(drop=True)
        bb = base[idx].mean()
        boots["combined"].append(1 - cif5(m1, m2, shift_all(eb), FEATS).mean() / bb)
        shb = eb.assign(bmi=np.where(eb["bmi"].between(18.5, 23.9), eb["bmi"], 22.0))
        boots["bmi_18.5-23.9"].append(1 - cif5(m1, m2, shb, FEATS).mean() / bb)
    ci = {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
          for k, v in boots.items()}
    return gdf, ci

def nri(y, m, c):
    """连续NRI (ML vs Cox)"""
    y = np.asarray(y); m = np.asarray(m); c = np.asarray(c)
    case, ctrl = y == 1, y == 0
    up_c = (m > c)[case].mean(); down_c = (m < c)[case].mean()
    up_n = (m > c)[ctrl].mean(); down_n = (m < c)[ctrl].mean()
    return dict(nri_event=round(float(up_c - down_c), 3), nri_nonevent=round(float(down_n - up_n), 3),
                nri_total=round(float((up_c - down_c) + (down_n - up_n)), 3))

if __name__ == "__main__":
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("m8b", os.path.join(os.path.dirname(os.path.abspath(__file__)), "08_main.py"))
    m8 = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(m8)
    bl = m8.load()
    import importlib.util
    spec7 = importlib.util.spec_from_file_location("f07", os.path.join(os.path.dirname(__file__), "07_frame.py"))
    f07 = importlib.util.module_from_spec(spec7)
    spec7.loader.exec_module(f07)
    pw_by_coh = {}
    for c in TRAIN + EXT:
        pwc = pd.read_pickle(os.path.join(DATA, f"pw_{c}.pkl"))
        pw_by_coh[c] = f07.prep_cohort(c, pwc)
    for oc in ["A", "B"]:
        print(f"########## Outcome {oc} ##########", flush=True)
        pop = model_pop(bl, oc).dropna(subset=["t_cens"])
        # 静态模型(与08同参同种子, 重训保证本脚本独立可复现)
        tr = pop[pop.cohort.isin(TRAIN)].reset_index(drop=True)
        pp = m8.person_period(tr)
        m1, m2 = m8.fit_xgb(pp, FEATS, tag=f"frozen-{oc}")
        pop["risk_ml"] = cif5(m1, m2, pop, FEATS)
        _pred = pd.read_pickle(os.path.join(RES, f"pred_{oc}.pkl"))
        _chk = pop[["id", "cohort"]].copy()
        _chk["risk_new"] = pop["risk_ml"]
        _mm = _chk.merge(_pred, on=["id", "cohort"], how="inner")
        _d = float(np.abs(_mm["risk_new"] - _mm["risk_ml"]).max())
        print(f"  [frozen-assert {oc}] n={len(_mm)}/{len(_pred)} max|diff|={_d:.3e}", flush=True)
        assert _d < 1e-9, f"冻结复现失败 ({oc}): {_d}"
        # ---- NRI: ML vs Cox (外验池化) ----
        from lifelines import CoxPHFitter
        med, mod = tr[FEATS].median(), tr[FEATS].mode().iloc[0]
        cc = tr.copy()
        for c in FEATS:
            cc[c] = cc[c].fillna(med.get(c) if not pd.isna(med.get(c)) else mod.get(c))
        cc["T"] = np.minimum(np.where(cc["event"] == 1, cc["t_ev"], np.inf),
                             np.where(cc["t_D"].notna(), cc["t_D"], np.inf))
        cc["T"] = np.minimum(cc["T"], cc["t_cens"]).clip(lower=0.1)
        cc["E"] = ((cc["event"] == 1) & (cc["t_ev"] <= cc["T"] + 1e-9)).astype(int)
        cph = CoxPHFitter(penalizer=0.01, l1_ratio=0.2)
        cph.fit(cc[FEATS + ["T", "E"]], "T", "E")
        ext = pop[pop.cohort.isin(EXT)].reset_index(drop=True)
        exc = ext.copy()
        for c in FEATS:
            exc[c] = exc[c].fillna(med.get(c) if not pd.isna(med.get(c)) else mod.get(c))
        exc["risk_cox"] = 1 - cph.predict_survival_function(exc[FEATS], times=[H]).iloc[0].values
        d5 = ext[(ext["t_ev"].notna() & (ext["t_ev"] <= H)) |
                 (ext["t_D"].notna() & (ext["t_D"] <= H)) |
                 (ext["t_cens"] >= H)]
        y5 = ((d5["t_ev"] <= H) & (d5["event"] == 1)).astype(float).values
        nri_row = nri(y5, d5["risk_ml"].values, exc.loc[d5.index, "risk_cox"].values)
        pd.DataFrame([nri_row]).to_csv(os.path.join(TAB, f"nri_{oc}.csv"), index=False)
        print("  NRI:", nri_row, flush=True)
        # ---- landmarking ----
        lm_tab, _ = run_landmark(pw_by_coh, pop, oc, FEATS)
        lm_tab.to_csv(os.path.join(TAB, f"landmark_{oc}.csv"), index=False)
        print(lm_tab.to_string(index=False), flush=True)
        # ---- g-computation ----
        gdf, ci = run_gcomp(m1, m2, pop, oc)
        gdf.to_csv(os.path.join(TAB, f"gcomp_{oc}.csv"), index=False)
        json.dump(ci, open(os.path.join(RES, f"gcomp_ci_{oc}.json"), "w"))
        print(gdf.to_string(index=False), flush=True)
    print("ALL DONE")

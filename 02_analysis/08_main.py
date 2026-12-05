# -*- coding: utf-8 -*-
"""Main pipeline: person-period construction, XGBoost cause-specific hazard fitting, competing-risk recursion, and frozen predictions."""
import os, sys, json
import pandas as pd
import numpy as np
from xgboost import XGBClassifier

sys.stdout.reconfigure(encoding="utf-8")
DATA = r"D:\课题资料\论文\cardio_diabetol\data"
RES = r"D:\课题资料\论文\cardio_diabetol\results"
TAB = os.path.join(RES, "tables")
os.makedirs(TAB, exist_ok=True)
SEED = 2026
TRAIN = ["HRS", "SHARE", "ELSA"]
EXT = ["CHARLS", "MHAS", "KLoSA"]
H = 5.0  # 时窗

FEATS = ["age", "sex", "edu", "married", "bmi", "bmi_change", "chrn", "smoke3", "drink",
         "active_b", "depress_b", "srh_poor", "adl_any", "hibp", "cancre", "lung"]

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
    # 专家 P1-1: 跨队列复合 ID 唯一性断言 (id_u 由 07 生成 = cohort|raw_id)
    if "id_u" in al.columns:
        assert al["id_u"].is_unique, "id_u 跨队列不唯一 — 复合 ID 构造失败"
    return al

def model_pop(bl, outcome):
    """结局建模人群"""
    if outcome == "A":
        pop = bl[(bl["heart"] == 0) & (bl["stroke"] == 0)].copy()
        ev, t = "eA", "t_A"
    elif outcome == "B":
        pop = bl[bl["diab"] == 0].copy()
        ev, t = "eB", "t_B"
    else:  # C: 糖尿病者新发CVD
        pop = bl[(bl["diab"] == 1) & (bl["heart"] == 0) & (bl["stroke"] == 0)].copy()
        ev, t = "eA", "t_A"
    pop["event"] = pop[ev]
    pop["t_ev"] = pop[t]
    return pop

BAND = 2.0
MAXT = 22.0

def person_period(pop):
    """人-期展开: 公共 2 年带 (0,2],(2,4],...; 事件/死亡按带归属, 同带事件优先"""
    rows = []
    for r in pop.itertuples():
        tc = float(r.t_cens)
        te = float(r.t_ev) if pd.notna(r.t_ev) else np.inf
        td = float(r.t_D) if pd.notna(r.t_D) else np.inf
        end = min(te, td, tc)
        nb = int(np.ceil(min(end, MAXT) / BAND))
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

FITLOG = []   # 每次拟合记录: 早停集统计(人数/行数/事件/死亡) + 两模型各自最优迭代数 (专家 P1-4/Q5)


def fit_xgb(pp, feats, seed=SEED, tag=""):
    common = dict(n_estimators=400, max_depth=4, learning_rate=0.05,
                  subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                  eval_metric="logloss", n_jobs=8, random_state=seed, tree_method="hist")
    bp = os.path.join(DATA, "best_params.json")
    if os.path.exists(bp):
        cfg = json.load(open(bp)).get("best_cfg", {})
        if cfg:
            common.update(cfg)
            # lr 0.03 需要足够棵数: 加早停
            common["n_estimators"] = 2000
            common["early_stopping_rounds"] = 50
    X = pp[feats + ["t0", "t1"]].values.astype(float)
    if common.get("early_stopping_rounds"):
        # --- 早停集: 参与者级 10% (2026-10-22 专家 P0-1; 原 row 级抽样已废除) ---
        rs = np.random.default_rng(seed)
        uids = pp["pid"].unique()          # pid = pop 行索引 = 1 人 (person_period 展开)
        eval_ids = set(rs.choice(uids, size=int(round(0.10 * len(uids))), replace=False))
        m = pp["pid"].isin(eval_ids).values
        # 断言: 拟合侧与早停集参与者完全不重叠
        assert set(pp.loc[m, "pid"]).isdisjoint(set(pp.loc[~m, "pid"]))
        Xv, yv1, yv2 = X[m], pp.y_event.values[m], pp.y_death.values[m]
        m1 = XGBClassifier(**common); m1.fit(X, pp.y_event, eval_set=[(Xv, yv1)], verbose=False)
        m2 = XGBClassifier(**common); m2.fit(X, pp.y_death, eval_set=[(Xv, yv2)], verbose=False)
        b1 = int(getattr(m1, "best_iteration", common["n_estimators"] - 1)) + 1
        b2 = int(getattr(m2, "best_iteration", common["n_estimators"] - 1)) + 1
        FITLOG.append(dict(tag=tag or f"fit{len(FITLOG)}", seed=seed,
                           n_person=int(len(uids)), n_rows=int(len(pp)),
                           es_person=int(len(uids) - len(eval_ids)), es_rows=int(m.sum()),
                           es_events=int(yv1.sum()), es_deaths=int(yv2.sum()),
                           best_iter_event=b1, best_iter_death=b2))
        print(f"  [fit{tag}] es_person={len(uids)-len(eval_ids)}/{len(uids)} es_rows={int(m.sum())} "
              f"ev={int(yv1.sum())} dth={int(yv2.sum())} best_iter={b1}/{b2}", flush=True)
        # --- 两阶段 (专家 Q5): 用全部行、固定各自最优树数重拟合 —— 终版模型 100% 参与者参与拟合;
        #     事件与死亡模型分别确定迭代数 ---
        cf1 = {**common, "n_estimators": b1}; cf1.pop("early_stopping_rounds", None)
        cf2 = {**common, "n_estimators": b2}; cf2.pop("early_stopping_rounds", None)
        f1 = XGBClassifier(**cf1); f1.fit(X, pp.y_event)
        f2 = XGBClassifier(**cf2); f2.fit(X, pp.y_death)
        return f1, f2
    # 不用 scale_pos_weight: CIF 需要 hazard 概率本身校准
    m1 = XGBClassifier(**common)
    m1.fit(X, pp.y_event)
    m2 = XGBClassifier(**common)
    m2.fit(X, pp.y_death)
    return m1, m2

def cif5(m1, m2, df, feats):
    """5年CIF: 标准区间网格 (0,2],(2,4],(4,5]"""
    grid = [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0)]   # (4,6] 完整带 + t=5 线性插值
    n = len(df)
    tg = np.array(grid, float)
    F = df[feats].values.astype(float)
    X = np.hstack([np.tile(F, (len(grid), 1)), np.repeat(tg, n, axis=0)])  # 行序=(grid, person)
    h1 = m1.predict_proba(X)[:, 1].reshape(len(grid), n)
    h2 = m2.predict_proba(X)[:, 1].reshape(len(grid), n)
    surv = np.cumprod(np.clip(1 - h1 - h2, 0, 1), axis=0)   # 互斥竞争风险正确递推 (2026-10-21 修复乘积式高估)
    inc = h1 * np.vstack([np.ones(n), surv[:-1]])
    # t=5 在第三带中点, 线性插值
    cif4 = inc[:2].sum(axis=0)
    cif6 = inc.sum(axis=0)
    return cif4 + (cif6 - cif4) * 0.5

def metrics_at5(y, risk, weight=None):
    """AUC/AUPRC/Brier + 校准(十分位)"""
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
    y, risk = np.asarray(y, float), np.asarray(risk, float)
    out = dict(n=int(len(y)), events=int(y.sum()))
    if 0 < y.sum() < len(y):
        out["auc"] = round(float(roc_auc_score(y, risk)), 3)
        out["auprc"] = round(float(average_precision_score(y, risk)), 3)
        out["brier"] = round(float(brier_score_loss(y, risk)), 4)
        q = pd.qcut(risk, 10, duplicates="drop")
        cal = pd.DataFrame({"q": q.astype(str), "y": y, "p": risk}).groupby("q").agg(
            p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        out["cal"] = cal.round(4).to_dict("index")
        # 校准斜率
        eps = 1e-4
        lg = np.log(np.clip(risk, eps, 1 - eps) / (1 - np.clip(risk, eps, 1 - eps)))
        if 0 < y.sum() < len(y):
            from sklearn.linear_model import LogisticRegression
            lr = LogisticRegression(C=1e6, max_iter=1000)
            lr.fit(lg.reshape(-1, 1), y)
            out["calib_intercept"] = round(float(lr.intercept_[0]), 2)
            out["calib_slope"] = round(float(lr.coef_[0][0]), 2)
    return out

def evaluate(pop, pred_col, label, store):
    """5年时点评估(5年内失访且无事件者剔除)"""
    d = pop[(pop["t_ev"].notna() & (pop["t_ev"] <= H)) |
            (pop["t_D"].notna() & (pop["t_D"] <= H)) |
            (pop["t_cens"] >= H)].copy()
    excluded = 1 - len(d) / len(pop)
    y = ((d["t_ev"] <= H) & (d["event"] == 1)).astype(float)
    m = metrics_at5(y, d[pred_col])
    m["excluded_pre5y"] = round(excluded, 3)
    store[label] = m
    return d, y

def dca(y, risk, thresholds):
    """决策曲线(简单净获益, 5年时点)"""
    y, risk = np.asarray(y), np.asarray(risk)
    n = len(y)
    nb = {"treat_all": [y.mean() - (1 - y.mean()) * (t / (1 - t)) for t in thresholds]}
    for name, r in [("model", risk)]:
        nb[name] = []
        for t in thresholds:
            pred = r >= t
            tp = (pred & (y == 1)).sum()
            fp = (pred & (y == 0)).sum()
            nb[name].append(tp / n - fp / n * (t / (1 - t)))
    return pd.DataFrame({"threshold": thresholds, **nb})

def impute_with_train(df, feats, med, mod):
    df = df.copy()
    for c in feats:
        if c in med and df[c].isna().any():
            df[c] = df[c].fillna(med[c])
        elif c in mod and df[c].isna().any():
            df[c] = df[c].fillna(mod[c])
    return df

def run_outcome(bl, outcome):
    print(f"\n########## Outcome {outcome} ##########", flush=True)
    pop = model_pop(bl, outcome)
    pop = pop.dropna(subset=["t_cens"])
    # 特征缺失率
    miss = pop[FEATS].isna().mean().round(3)
    print("missing:", dict(miss[miss > 0]), flush=True)
    tr = pop[pop.cohort.isin(TRAIN)].reset_index(drop=True)
    pp_tr = person_period(tr)
    feats = FEATS
    m1, m2 = fit_xgb(pp_tr, feats)
    # 预测 CIF5 (全人群)
    pop["risk_ml"] = cif5(m1, m2, pop, feats)
    store = {}
    res_rows = []
    d_all, y_all = evaluate(pop, "risk_ml", f"ML_pooled_all", store)
    for coh in TRAIN:
        d, y = evaluate(pop[pop.cohort == coh].reset_index(drop=True), "risk_ml", f"ML_train_{coh}", store)
    ext_rows = []
    for coh in EXT:
        d, y = evaluate(pop[pop.cohort == coh].reset_index(drop=True), "risk_ml", f"ML_ext_{coh}", store)
        ext_rows.append((coh, d, y))
    # ---- 基准: cause-specific penalized Cox (lifelines, 完整病例) ----
    from lifelines import CoxPHFitter
    med = tr[feats].median(); mod = tr[feats].mode().iloc[0]
    cc = impute_with_train(tr, feats, med, mod)
    # 人-期 -> Cox: 用事件时间(删失死亡), cause-specific
    sur = cc.copy()
    sur["T"] = np.minimum(np.where(sur["event"] == 1, sur["t_ev"], np.inf),
                          np.where(sur["t_D"].notna(), sur["t_D"], np.inf))
    sur["T"] = np.minimum(sur["T"], sur["t_cens"]).clip(lower=0.1)
    sur["E"] = ((sur["event"] == 1) & (sur["t_ev"] <= sur["T"] + 1e-9)).astype(int)
    cph = CoxPHFitter(penalizer=0.01, l1_ratio=0.2)
    cph.fit(sur[feats + ["T", "E"]], "T", "E")
    def cox_risk(df):
        dd = impute_with_train(df, feats, med, mod)
        X = dd[feats]
        S5 = cph.predict_survival_function(X, times=[H]).iloc[0]
        dd["risk_cox"] = 1 - S5.values
        return dd
    for coh in TRAIN + EXT:
        dd = cox_risk(pop[pop.cohort == coh].reset_index(drop=True))
        evaluate(dd, "risk_cox", f"Cox_{'train' if coh in TRAIN else 'ext'}_{coh}", store)
    # ---- 简易评分基准: 5变量 Cox ----
    simple = ["age", "sex", "bmi", "smoke3", "hibp"]
    sc = impute_with_train(tr, simple, med, mod)
    sc["T"] = np.minimum(np.where(sc["event"] == 1, sc["t_ev"], np.inf),
                         np.where(sc["t_D"].notna(), sc["t_D"], np.inf))
    sc["T"] = np.minimum(sc["T"], sc["t_cens"]).clip(lower=0.1)
    sc["E"] = ((sc["event"] == 1) & (sc["t_ev"] <= sc["T"] + 1e-9)).astype(int)
    cph2 = CoxPHFitter(penalizer=0.01)
    cph2.fit(sc[simple + ["T", "E"]], "T", "E")
    for coh in TRAIN + EXT:
        dd = impute_with_train(pop[pop.cohort == coh].reset_index(drop=True), simple, med, mod)
        dd["risk_simple"] = 1 - cph2.predict_survival_function(dd[simple], times=[H]).iloc[0].values
        evaluate(dd, "risk_simple", f"Simple_{'train' if coh in TRAIN else 'ext'}_{coh}", store)
    # ---- 外验重校准(池化) ----
    ext = pd.concat([pop[pop.cohort == c] for c in EXT]).reset_index(drop=True)
    d, y = evaluate(ext, "risk_ml", "ML_ext_pooled_pre", store)
    eps = 1e-4
    lg = np.log(np.clip(d["risk_ml"], eps, 1 - eps) / (1 - np.clip(d["risk_ml"], eps, 1 - eps)))
    from sklearn.linear_model import LogisticRegression
    yv = ((d["t_ev"] <= H) & (d["event"] == 1)).astype(float).values
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(lg.values.reshape(-1, 1), yv)
    b0, b1 = float(lr.intercept_[0]), float(lr.coef_[0][0])
    ext = ext.copy()
    ext["risk_rec"] = np.nan
    ext.loc[d.index, "risk_rec"] = 1 / (1 + np.exp(-(b0 + b1 * lg.values)))
    dd, yy = evaluate(ext, "risk_rec", "ML_ext_pooled_recal", store)
    store["recal_beta"] = [round(b0, 2), round(b1, 2)]
    # ---- DCA (外验池化) ----
    th = np.arange(0.05, 0.55, 0.05)
    dca_df = dca(yv, ext.loc[d.index, "risk_ml"].values, th)
    dca_df.to_csv(os.path.join(TAB, f"dca_{outcome}_ext.csv"), index=False)
    # ---- LOCO ----
    for drop in TRAIN:
        sub_tr = pop[(pop.cohort.isin([c for c in TRAIN if c != drop]))]
        pp2 = person_period(sub_tr.reset_index(drop=True))
        a1, a2 = fit_xgb(pp2, feats, seed=SEED + 1)
        tmp = ext.copy()
        tmp["risk_loco"] = cif5(a1, a2, tmp, feats)
        dd, yy = evaluate(tmp, "risk_loco", f"ML_ext_pooled_LOCO_drop{drop}", store)
    # ---- 公平性(外验池化) ----
    fair = {}
    ev_c = pd.DataFrame({"y": yv, "risk": ext.loc[d.index, "risk_ml"].values,
                         "sex": ext.loc[d.index, "sex"].values,
                         "age": ext.loc[d.index, "age"].values,
                         "edu": ext.loc[d.index, "edu"].values})
    from sklearn.metrics import roc_auc_score
    ev_c["ages"] = pd.cut(ev_c["age"], [59, 69, 79, 200], labels=["60-69", "70-79", "80+"])
    for gcol, groups in [("sex", {1: "men", 0: "women"}), ("ages", None), ("edu", {0: "low", 1: "mid", 2: "high"})]:
        for g, gg in ev_c.groupby(gcol, observed=True):
            if 0 < gg["y"].sum() < len(gg):
                fair[f"{gcol}_{g}"] = dict(n=int(len(gg)), events=int(gg["y"].sum()),
                                           auc=round(float(roc_auc_score(gg["y"], gg["risk"])), 3))
    store["fairness_ext"] = fair
    # ---- SHAP (训练池事件模型) ----
    try:
        import shap
        Xs = pp_tr[feats + ["t0", "t1"]].astype(float).sample(min(20000, len(pp_tr)), random_state=SEED)
        ex = shap.TreeExplainer(m1)
        sv = ex.shap_values(Xs)
        imp = pd.Series(np.abs(sv).mean(0), index=feats + ["t0", "t1"]).sort_values(ascending=False)
        store["shap_top"] = imp.head(12).round(4).to_dict()
        imp.to_csv(os.path.join(TAB, f"shap_importance_{outcome}.csv"), header=["mean_abs_shap"])
        np.savez_compressed(os.path.join(RES, f"shapvals_{outcome}.npz"),
                            sv=sv, X=Xs.values, cols=np.array(feats + ["t0", "t1"]))
    except Exception as e:
        print("SHAP failed:", e)
    # 保存预测
    pop[["id", "cohort", "risk_ml"]].to_pickle(os.path.join(RES, f"pred_{outcome}.pkl"))
    # 汇总表
    rows = []
    for k, v in store.items():
        if isinstance(v, dict) and "auc" in v:
            rows.append(dict(model=k, n=v["n"], events=v["events"], auc=v.get("auc"),
                             auprc=v.get("auprc"), brier=v.get("brier"),
                             calib_int=v.get("calib_intercept"), calib_slope=v.get("calib_slope"),
                             excl5=v.get("excluded_pre5y")))
    tdf = pd.DataFrame(rows)
    tdf.to_csv(os.path.join(TAB, f"main_{outcome}.csv"), index=False)
    json.dump(store, open(os.path.join(RES, f"metrics_{outcome}.json"), "w"), indent=1, default=str)
    print(tdf.to_string(index=False), flush=True)
    return store

if __name__ == "__main__":
    bl = load()
    for oc in ["A", "B", "C"]:
        run_outcome(bl, oc)
    # 版本冻结 (专家 P1-4): 种子/网格配置/各结局两模型实际树数/关键产物校验值
    import hashlib
    manifest = dict(seed=SEED, best_cfg=json.load(open(os.path.join(DATA, "best_params.json"))).get("best_cfg"),
                    fitlog=FITLOG,
                    sha256={f: hashlib.sha256(open(os.path.join(RES, f), "rb").read()).hexdigest()
                            for f in ["pred_A.pkl", "pred_B.pkl", "pred_C.pkl",
                                      "metrics_A.json", "metrics_B.json", "metrics_C.json"]
                            if os.path.exists(os.path.join(RES, f))})
    json.dump(manifest, open(os.path.join(RES, "FIT_MANIFEST.json"), "w"), indent=1, default=str)
    print("\nALL DONE (FIT_MANIFEST.json 已写入)")

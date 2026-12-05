# -*- coding: utf-8 -*-
"""HRS paired comparison (25% vs 0% sample weight) under predictor-definition variants, outcome A."""
import os
import sys
import json
import importlib.util
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = r"D:\课题资料\论文\cardio_diabetol\results"
DATA = r"D:\课题资料\论文\cardio_diabetol\data"

spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE, "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)
bl = m8.load()
FEATS = m8.FEATS
EXT = m8.EXT
TRAIN = m8.TRAIN
H = 5.0

# ---------- bmi_change 变体列 (镜像 46b) ----------
meas = {}
for coh in TRAIN + EXT:
    pw = pd.read_pickle(os.path.join(DATA, f"pw_{coh}.pkl"))
    pwu = pw.dropna(subset=["bmi"]).drop_duplicates(subset=["id", "wave"])
    key = set(zip(pwu["id"], pwu["wave"]))
    b = pd.read_pickle(os.path.join(DATA, f"bl_{coh}.pkl"))
    meas[coh] = pd.Series([(i, w) in key for i, w in zip(b["id"], b["wave0"])],
                          index=b.index)
    bl.loc[bl.cohort == coh, "bmi_meas_base"] = meas[coh].reindex(
        bl.index[bl.cohort == coh]).values.astype(float)

gap = bl["wyear0"] - bl["wyear_prevbmi"]
base_ok = bl["bmi_prev"].notna() & bl["bmi"].notna() & gap.notna()
bl["bmic_6y"] = np.where(base_ok & (gap <= 6), bl["bmi"] - bl["bmi_prev"], np.nan)
bl["bmic_base"] = np.where(base_ok & (gap <= 12) & (bl["bmi_meas_base"] == 1),
                           bl["bmi"] - bl["bmi_prev"], np.nan)
bl["bmic_ann"] = np.where(base_ok & (gap <= 12) & (bl["bmi_meas_base"] == 1) & (gap > 0),
                          (bl["bmi"] - bl["bmi_prev"]) / gap.replace(0, np.nan), np.nan)


def chrn_sub(d, cols, mc):
    return d[cols].sum(axis=1, min_count=mc)


CHR_COLS_A = (["hibp", "diab", "cancre", "lung"], 2)
VARIANTS = ["V1_chrn_excl", "V2_chrn_excl_lung", "V3_bmic_6y", "V4_bmic_base",
            "V5_bmic_ann"]


def apply_variant(v, pop):
    if v == "V1_chrn_excl":
        cols, mc = CHR_COLS_A
        pop["chrn"] = chrn_sub(pop, cols, mc)
    elif v == "V2_chrn_excl_lung":
        pop["chrn"] = chrn_sub(pop, ["hibp", "diab", "heart", "stroke", "cancre"], 3)
    elif v == "V3_bmic_6y":
        pop["bmi_change"] = pop["bmic_6y"]
    elif v == "V4_bmic_base":
        pop["bmi_change"] = pop["bmic_base"]
    elif v == "V5_bmic_ann":
        pop["bmi_change"] = pop["bmic_ann"]
    return pop


# ---------- 带权 fit 克隆 (修复版: 训练权重全长, eval 权重独立传) ----------
from xgboost import XGBClassifier


def fit_xgb_w(pp, feats, weight_col=None, seed=2026, tag=""):
    common = dict(n_estimators=400, max_depth=4, learning_rate=0.05,
                  subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                  eval_metric="logloss", n_jobs=8, random_state=seed, tree_method="hist")
    bp = os.path.join(DATA, "best_params.json")
    if os.path.exists(bp):
        cfg = json.load(open(bp)).get("best_cfg", {})
        if cfg:
            common.update(cfg)
            common["n_estimators"] = 2000
            common["early_stopping_rounds"] = 50
    X = pp[feats + ["t0", "t1"]].values.astype(float)
    w = pp[weight_col].values.astype(float) if weight_col else None
    if w is not None:
        assert len(w) == len(X), f"weight len {len(w)} != X {len(X)}"
    if common.get("early_stopping_rounds"):
        rs = np.random.default_rng(seed)
        uids = pp["pid"].unique()
        eval_ids = set(rs.choice(uids, size=int(round(0.10 * len(uids))), replace=False))
        m = pp["pid"].isin(eval_ids).values
        assert set(pp.loc[m, "pid"]).isdisjoint(set(pp.loc[~m, "pid"]))
        Xv, yv1, yv2 = X[m], pp.y_event.values[m], pp.y_death.values[m]
        kw = {"sample_weight": w} if weight_col else {}
        if weight_col:
            kw["sample_weight_eval_set"] = [w[m]]
        m1 = XGBClassifier(**common); m1.fit(X, pp.y_event, eval_set=[(Xv, yv1)], verbose=False, **kw)
        m2 = XGBClassifier(**common); m2.fit(X, pp.y_death, eval_set=[(Xv, yv2)], verbose=False, **kw)
        b1 = int(getattr(m1, "best_iteration", common["n_estimators"] - 1)) + 1
        b2 = int(getattr(m2, "best_iteration", common["n_estimators"] - 1)) + 1
        cf1 = {**common, "n_estimators": b1}; cf1.pop("early_stopping_rounds", None)
        cf2 = {**common, "n_estimators": b2}; cf2.pop("early_stopping_rounds", None)
        fkw = {"sample_weight": w} if weight_col else {}
        f1 = XGBClassifier(**cf1); f1.fit(X, pp.y_event, **fkw)
        f2 = XGBClassifier(**cf2); f2.fit(X, pp.y_death, **fkw)
        print(f"  [fit{tag}] es_rows={int(m.sum())} b1={b1} b2={b2}", flush=True)
        return f1, f2
    kw = {"sample_weight": w} if weight_col else {}
    m1 = XGBClassifier(**common); m1.fit(X, pp.y_event, **kw)
    m2 = XGBClassifier(**common); m2.fit(X, pp.y_death, **kw)
    return m1, m2


# ================= HRS 配对检查 (结局A, 0% vs 25%) =================
from sklearn.metrics import roc_auc_score

hr = []
rng = np.random.default_rng(2026)
for v in VARIANTS:
    pop = m8.model_pop(bl, "A").dropna(subset=["t_cens"]).copy()
    pop = apply_variant(v, pop)
    pop["event"] = pop["eA"]
    pop["t_ev"] = pop["t_A"]

    def train_and_risk(tr_sub, weight_col=None):
        pp = m8.person_period(tr_sub.reset_index(drop=True))
        if weight_col:
            hrs_pids = set(pop[pop.cohort == "HRS"].index)
            pp["sw"] = np.where(pp["pid"].isin(hrs_pids), 0.25, 1.0)
            m1, m2 = fit_xgb_w(pp, FEATS, weight_col="sw", tag=f"{v}-HRS")
        else:
            m1, m2 = fit_xgb_w(pp, FEATS, tag=f"{v}-HRS0")
        ext = pop[pop.cohort.isin(EXT)].reset_index(drop=True)
        ext["risk"] = m8.cif5(m1, m2, ext, FEATS)
        mk = ((ext["t_ev"].notna() & (ext["t_ev"] <= H)) |
              (ext["t_D"].notna() & (ext["t_D"] <= H)) |
              (ext["t_cens"] >= H))
        d = ext[mk].reset_index(drop=True)
        d["y"] = ((d["t_ev"] <= H) & (d["event"] == 1)).astype(float).values
        return d

    d0 = train_and_risk(pop[pop.cohort.isin(TRAIN) & (pop.cohort != "HRS")])
    d25 = train_and_risk(pop[pop.cohort.isin(TRAIN)], weight_col="sw")
    assert (d0["id"].values == d25["id"].values).all()
    y = d0["y"].values
    a0 = roc_auc_score(y, d0["risk"].values)
    a25 = roc_auc_score(y, d25["risk"].values)
    ids = d0["id"].values
    diffs = []
    for b in range(1000):
        idx = rng.choice(len(ids), size=len(ids), replace=True)
        yy = y[idx]
        if yy.sum() in (0, len(yy)):
            continue
        diffs.append(roc_auc_score(yy, d25["risk"].values[idx])
                     - roc_auc_score(yy, d0["risk"].values[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    hr.append(dict(variant=v, auc_0=round(a0, 4), auc_25=round(a25, 4),
                   diff=round(a25 - a0, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                   n_boot=len(diffs)))
    print(f"[{v}] CVD HRS 25vs0: {a25 - a0:+.4f} ({lo:+.4f},{hi:+.4f})", flush=True)

pd.DataFrame(hr).to_csv(os.path.join(RES, "tables", "hrs_paired_variants.csv"),
                        index=False, encoding="utf-8-sig")
print("saved hrs_paired_variants.csv", flush=True)
print("ALL DONE")

# -*- coding: utf-8 -*-
"""g-computation consistency-restricted sensitivity with frozen released predictions."""
import os
import sys
import importlib.util
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = r"D:\课题资料\论文\cardio_diabetol\results"

spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE, "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)
bl = m8.load()
EXT = m8.EXT
rows = []
for oc in ["A", "B"]:
    print(f"### Outcome {oc}", flush=True)
    pop = m8.model_pop(bl, oc).dropna(subset=["t_cens"])
    tr = pop[pop.cohort.isin(m8.TRAIN)].reset_index(drop=True)
    pp = m8.person_period(tr)
    m1, m2 = m8.fit_xgb(pp, m8.FEATS, tag=f"frozen-{oc}")
    # ---- 逐位复现断言 vs 发布预测 ----
    pred = pd.read_pickle(os.path.join(RES, f"pred_{oc}.pkl"))
    chk = pop[["id", "cohort"]].copy()
    chk["risk_new"] = m8.cif5(m1, m2, pop, m8.FEATS)
    mm = chk.merge(pred, on=["id", "cohort"], how="inner")
    diff = float(np.abs(mm["risk_new"] - mm["risk_ml"]).max())
    print(f"  bit-assert: n_merged={len(mm)}/{len(pred)} max|diff|={diff:.3e}", flush=True)
    assert diff < 1e-9, f"冻结复现失败: max diff {diff}"
    ext = pop[pop.cohort.isin(EXT)].reset_index(drop=True)
    base = m8.cif5(m1, m2, ext, m8.FEATS).mean()

    def sh_bmi_only(d):
        return d.assign(bmi=np.where(d["bmi"].between(18.5, 23.9), d["bmi"], 22.0))

    def sh_bmi_consist(d):
        d = d.assign(bmi=np.where(d["bmi"].between(18.5, 23.9), d["bmi"], 22.0))
        return d.assign(bmi_change=np.where(d["bmi"].between(18.5, 23.9), 0.0, d["bmi_change"]))

    def sh_all_naive(d):
        d = d.assign(bmi=np.where(d["bmi"].between(18.5, 23.9), d["bmi"], 22.0),
                     smoke3=np.minimum(d["smoke3"], 1.0), active_b=1.0, depress_b=0.0)
        return d

    def sh_bmi_consist_all(d):
        d = sh_bmi_consist(d)
        return d.assign(smoke3=np.minimum(d["smoke3"], 1.0), active_b=1.0, depress_b=0.0)

    rr = dict(outcome=oc, n=len(ext),
              base_CIF5=round(float(base), 4),
              red_bmi_only=round(float(1 - m8.cif5(m1, m2, sh_bmi_only(ext), m8.FEATS).mean() / base), 4),
              red_bmi_consist=round(float(1 - m8.cif5(m1, m2, sh_bmi_consist(ext), m8.FEATS).mean() / base), 4),
              red_all_naive=round(float(1 - m8.cif5(m1, m2, sh_all_naive(ext), m8.FEATS).mean() / base), 4),
              red_all_consist=round(float(1 - m8.cif5(m1, m2, sh_bmi_consist_all(ext), m8.FEATS).mean() / base), 4))
    rows.append(rr)
    print(rr, flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "tables", "gcomp_sensitivity_bmic_v2.csv"),
          index=False, encoding="utf-8-sig")
print("saved gcomp_sensitivity_bmic_v2.csv")

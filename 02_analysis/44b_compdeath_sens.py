# -*- coding: utf-8 -*-
"""Sensitivity analysis reclassifying competing deaths as censored (outcome A)."""
import os
import sys
import importlib.util
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = r"D:\课题资料\论文\cardio_diabetol\results"

spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE, "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)
bl = m8.load()
H = 5.0

rows = []
for oc in ["A", "B", "C"]:
    pred = pd.read_pickle(os.path.join(RES, f"pred_{oc}.pkl"))
    pop = m8.model_pop(bl, oc).dropna(subset=["t_cens"])
    pop = pop.loc[:, ~pop.columns.duplicated()]
    pop = pop.merge(pred[["id", "cohort", "risk_ml"]], on=["id", "cohort"], how="inner")
    pop = pop.dropna(subset=["risk_ml"])
    ev_c, tv_c = ("eA", "t_A") if oc in ("A", "C") else ("eB", "t_B")
    pop["event"] = pop[ev_c]
    pop["t_ev"] = pop[tv_c]
    ev = pop["t_ev"].notna() & (pop["t_ev"] <= H) & (pop["event"] == 1)
    die = pop["t_D"].notna() & (pop["t_D"] <= H)
    alive5 = pop["t_cens"] >= H

    mk_main = ev | die | alive5                       # 竞争死亡=对照
    mk_cens = ev | (alive5 & ~die)                    # 竞争死亡=删失(剔除)

    for label, mk in [("competing_as_controls", mk_main), ("deaths_censored", mk_cens)]:
        d = pop[mk].reset_index(drop=True)
        y = ev[mk].astype(int).values
        p = d.risk_ml.values.astype(float)
        for cohort in ["POOLED_EXT", "CHARLS", "MHAS", "KLoSA"]:
            m_ext = d.cohort.isin(["CHARLS", "MHAS", "KLoSA"]) if cohort == "POOLED_EXT" \
                else (d.cohort == cohort)
            dd = d[m_ext.values]
            yy = y[m_ext.values]
            auc = roc_auc_score(yy, dd.risk_ml.values.astype(float))
            rows.append(dict(outcome=oc, cohort=cohort, definition=label,
                             n=int(len(dd)), events=int(yy.sum()), auc=round(float(auc), 4)))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(RES, "tables", "compdeath_sensitivity.csv"), index=False)
piv = out.pivot_table(index=["outcome", "cohort"], columns="definition", values="auc")
piv["diff"] = (piv.deaths_censored - piv.competing_as_controls).round(4)
print(piv.to_string())
print("\nsaved", os.path.join(RES, "tables", "compdeath_sensitivity.csv"))

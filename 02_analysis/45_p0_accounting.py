# -*- coding: utf-8 -*-
"""Five-year evaluation accounting by outcome and cohort (denominators, events, competing deaths, inclusion flow)."""
import os
import sys
import importlib.util
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = r"D:\课题资料\论文\cardio_diabetol\results"
H = 5.0

spec = importlib.util.spec_from_file_location("m8", os.path.join(HERE, "08_main.py"))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)
bl = m8.load()

rows = []
for oc, ev_c, tv_c, free in [("A", "eA", "t_A", ["heart", "stroke"]),
                             ("B", "eB", "t_B", ["diab"]),
                             ("C", "eA", "t_A", ["diab"])]:
    pred = pd.read_pickle(os.path.join(RES, f"pred_{oc}.pkl"))
    for coh in ["HRS", "SHARE", "ELSA", "CHARLS", "MHAS", "KLoSA"]:
        b = bl[(bl.cohort == coh)]
        if oc == "C":
            b = b[(b["diab"] == 1) & (b["heart"] == 0) & (b["stroke"] == 0)]
        else:
            for f in free:
                b = b[b[f] == 0]
        p = pred[(pred.cohort == coh)]
        b = b.loc[:, ~b.columns.duplicated()]
        d = b.merge(p[["id", "cohort", "risk_ml"]], on=["id", "cohort"], how="inner")
        d = d.dropna(subset=["risk_ml"])
        d["event"] = d[ev_c]
        d["t_ev"] = d[tv_c]
        mk = ((d["t_ev"].notna() & (d["t_ev"] <= H)) |
              (d["t_D"].notna() & (d["t_D"] <= H)) |
              (d["t_cens"] >= H))
        d = d[mk]
        y5 = ((d["t_ev"] <= H) & (d["event"] == 1))
        ev5 = int(y5.sum())
        dth5 = int(((d["t_D"] <= H) & ~y5).sum())
        evany = int(b[ev_c].sum())
        dthany = int(b["t_D"].notna().sum())
        rows.append(dict(outcome=oc, cohort=coh,
                         baseline_eligible_N=len(b), informative5y_N=len(d),
                         excluded5y_N=len(b) - len(d),
                         events_5y=ev5, deaths_5y_nontarget=dth5,
                         events_anyFU=evany, deaths_anyFU=dthany))

df = pd.DataFrame(rows)
ok = True
for oc, (n_exp, e_exp) in {"A": (138273, 11713), "B": (146453, 7158), "C": (17712, 2025)}.items():
    s_inf = int(df[df.outcome == oc].informative5y_N.sum())
    s_ev = int(df[df.outcome == oc].events_5y.sum())
    if s_inf != n_exp or s_ev != e_exp:
        ok = False
        print(f"[ASSERT FAIL] {oc}: informative {s_inf} vs {n_exp}, events {s_ev} vs {e_exp}")
print("assert totals == manuscript:", "PASS" if ok else "FAIL")

df.to_csv(os.path.join(RES, "tables", "p0_population_accounting.csv"),
          index=False, encoding="utf-8-sig")
print(df.to_string(index=False))
print("DONE 45")

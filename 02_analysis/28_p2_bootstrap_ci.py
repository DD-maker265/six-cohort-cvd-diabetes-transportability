# -*- coding: utf-8 -*-
"""Participant-level bootstrap confidence intervals for external discrimination."""
import os, sys, json
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
RES = r"D:\课题资料\论文\cardio_diabetol\results"
H = 5.0
B = 1000

rows = []
for oc in ["A", "B", "C"]:
    pred = pd.read_pickle(os.path.join(RES, f"pred_{oc}.pkl"))
    m = json.load(open(os.path.join(RES, f"metrics_{oc}.json")))
    for coh in ["CHARLS", "MHAS", "KLoSA"]:
        k = f"ML_ext_{coh}"
        pt = m[k]
        # 需要逐人 (y, risk): 从 bl + pred 重建
        b = pd.read_pickle(rf"D:\课题资料\论文\cardio_diabetol\data\bl_{coh}.pkl")
        b["cohort"] = coh
        ev, tv = ("eA", "t_A") if oc in ("A", "C") else ("eB", "t_B")
        if oc == "C":
            base = b[(b["diab"] == 1) & (b["heart"] == 0) & (b["stroke"] == 0)]
        elif oc == "A":
            base = b[(b["heart"] == 0) & (b["stroke"] == 0)]
        else:
            base = b[b["diab"] == 0]
        base = base.loc[:, ~base.columns.duplicated()]
        ev, tv = ("eA", "t_A") if oc in ("A", "C") else ("eB", "t_B")
        base["event"] = base[ev]
        base["t_ev"] = base[tv]
        pop = base.merge(pred[pred.cohort == coh], on=["id", "cohort"], how="inner")
        pop = pop.dropna(subset=["t_cens", "risk_ml"])
        mm = ((pop["t_ev"].notna() & (pop["t_ev"] <= H)) |
              (pop["t_D"].notna() & (pop["t_D"] <= H)) |
              (pop["t_cens"] >= H))
        dd = pop[mm].copy()
        dd["y5"] = ((dd["t_ev"] <= H) & (dd["event"] == 1)).astype(float)
        dd["T"] = np.minimum(np.minimum(np.where(dd["event"] == 1, dd["t_ev"], np.inf),
                                        np.where(dd["t_D"].notna(), dd["t_D"], np.inf)), dd["t_cens"])
        rng = np.random.default_rng(2026)
        # 人级重抽样 (专家 P0-1): id_u = cohort|raw_id 复合键, 断言抽样单位=受试者
        ids = dd["id_u"].astype(str).unique()
        assert len(ids) == len(dd), f"bootstrap 单位异常: {len(ids)} 人 vs {len(dd)} 行"
        pos = {p: i for i, p in enumerate(dd["id_u"].astype(str))}
        arr_id = dd["id_u"].astype(str).to_numpy()
        arr_y = dd["y5"].to_numpy()
        arr_r = dd["risk_ml"].to_numpy()
        aucs, slopes = [], []
        for b_i in range(B):
            pick = rng.choice(ids, size=len(ids), replace=True)
            idx = np.concatenate([np.where(arr_id == p)[0] for p in pick])
            yy, rr = arr_y[idx], arr_r[idx]
            if 0 < yy.sum() < len(yy):
                aucs.append(roc_auc_score(yy, rr))
        aucs = np.array(aucs)
        rows.append(dict(outcome=oc, cohort=coh, n=pt.get("n"), auc_point=pt.get("auc"),
                         auc_lo=round(float(np.nanpercentile(aucs, 2.5)), 3),
                         auc_hi=round(float(np.nanpercentile(aucs, 97.5)), 3),
                         n_boot=int(len(aucs))))
        print(f"{oc} {coh}: AUC {pt.get('auc')} CI {aucs.min():.3f}-{aucs.max():.3f} "
              f"-> 2.5/97.5 {np.nanpercentile(aucs,2.5):.3f}/{np.nanpercentile(aucs,97.5):.3f}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "tables", "auc_boot.csv"), index=False, encoding="utf-8-sig")
print("DONE 28")

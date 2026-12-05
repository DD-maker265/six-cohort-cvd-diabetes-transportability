# -*- coding: utf-8 -*-
"""Resolve and standardise raw variable names across the six harmonised cohort extracts."""
import pyreadstat, os, sys, json
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
BASE = r"D:\课题资料\论文\global_aging\harmonized"
FILES = {
    "HRS": os.path.join(BASE, "HRS", "RAND", "randhrs1992_2022v1.dta"),
    "SHARE": os.path.join(BASE, "SHARE", "gh", "GH_SHARE_g_rel9-0-0_ALL_datasets_stata", "GH_SHARE_g.dta"),
    "ELSA": os.path.join(BASE, "ELSA", "data", "UKDA-5050-stata", "stata", "stata13_se", "gh_elsa_h.dta"),
    "CHARLS": os.path.join(BASE, "Charls", "H_CHARLS_D", "H_CHARLS_D_Data.dta"),
    "MHAS": os.path.join(BASE, "MHAS", "H_MHAS_d.dta"),
}
WAVES = {"HRS": 15, "SHARE": 9, "ELSA": 10, "CHARLS": 4, "MHAS": 6}
# 每个协变量: 按优先级排列的 wave-level 候选后缀 (r{i}+suffix)
CAND = {
    "age":      ["agey", "agem_b", "agem_e"],
    "diab":     ["diabe"],
    "heart":    ["hearte", "hrtatte"],
    "stroke":   ["stroke"],
    "hibp":     ["hibpe"],
    "bmi":      ["bmi", "mbmi"],
    "smokev":   ["smokev"],
    "smoken":   ["smoken"],
    "drink":    ["drink", "drinkn", "drinkr"],
    "activ":    ["vgactx", "vgacte", "actphys", "active", "pactx", "sport"],
    "cesd":     ["cesd10", "cesd8", "cesd", "eurod"],
    "sleep":    ["slphrs", "sleepr", "slptimr", "sleepx"],
    "srh":      ["shlt"],
    "adl":      ["adla", "adltot_e"],
    "iadl":     ["iadla", "iadltot_e"],
    "grip":     ["grip"],
    "livalo":   ["livalo"],
    "mstat":    ["mstat"],
}
# person-level 候选 (无 wave 前缀)
PERS_CAND = {
    "sex":     ["ragender", "rasex"],
    "edyrs":   ["raedyrs", "raeduc_c", "raeducl", "raeduc_m", "raeduc_k"],
    "byear":   ["rabyear"],
}

out = {}
for coh, fp in FILES.items():
    _, meta = pyreadstat.read_dta(fp, metadataonly=True)
    names = set(meta.column_names)
    res = {"person": {}, "wave": {}, "n_vars": len(names)}
    for k, cands in PERS_CAND.items():
        hit = next((c for c in cands if c in names), None)
        res["person"][k] = hit
    for k, cands in CAND.items():
        found = {}
        for i in range(1, WAVES[coh] + 1):
            hit = next((f"r{i}{c}" for c in cands if f"r{i}{c}" in names), None)
            if hit:
                found[i] = hit
        res["wave"][k] = found
    out[coh] = res
    print(f"[{coh}] person: {res['person']}")
    for k, v in res["wave"].items():
        ws = sorted(v)
        print(f"   {k:8s}: waves {ws if ws else 'NONE'} ({len(ws)}波)")

json.dump(out, open(r"D:\课题资料\论文\cardio_diabetol\data\name_map.json", "w"), indent=1)
print("\nsaved data/name_map.json")

# -*- coding: utf-8 -*-
"""Correct item coding labels identified during variable quality control."""
import os
import sys
import json
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
RES = r"D:\课题资料\论文\cardio_diabetol\results"
TAB = os.path.join(RES, "tables")
fp = os.path.join(TAB, "expert_qa_audit.csv")
df = pd.read_csv(fp)
man = json.load(open(os.path.join(RES, "FIT_MANIFEST.json")))
final = man["fitlog"][-3:]   # 08 的终版 A/B/C 三次拟合

qi = df.index[df["question"].astype(str).str.startswith("Q5")].tolist()
assert len(qi) == 3, "Q5 行数异常: %d" % len(qi)
# fitlog 共 12 条 = 每结局 1 主拟合 + 3 次 LOCO; 主拟合为各块首条 (索引 0/4/8),
# 以开发人数断言防错位 (A 125,290 / B 134,548 / C 15,332)
main_idx = [0, 4, 8]
expect_n = [125290, 134548, 15332]
final = [man["fitlog"][i] for i in main_idx]
for e, n_exp in zip(final, expect_n):
    assert e["n_person"] == n_exp, "主拟合定位错误: %s vs %s" % (e["n_person"], n_exp)
for j, idx in enumerate(qi):
    e = final[j]
    eval_persons = int(e["n_person"] - e["es_person"])
    df.loc[idx, "item"] = "两阶段: 参与者级早停集(10%)定各模型轮数 -> 全量固定树数重拟合"
    df.loc[idx, "value"] = ("开发参与者=%d, 早停集=%d 人 (10%%, %d 行, 事件 %d, 死亡 %d), "
                            "拟合侧=%d 人, 实际树数 事件/死亡=%d/%d" % (
                                e["n_person"], eval_persons, e["es_rows"],
                                e["es_events"], e["es_deaths"], e["es_person"],
                                e["best_iter_event"], e["best_iter_death"]))
    df.loc[idx, "note"] = ("最终模型 100% 开发参与者参与拟合; 两模型分别独立确定迭代数。"
                           "更正 (2026-10-22): 原行'早停人数'字段实为拟合侧 90% 人数 "
                           "(FITLOG 键名歧义), 已按 FIT_MANIFEST 原始记录更正; "
                           "树数触及 2000 轮上限者为容量上限而非早停收敛, 如实报告")
df.to_csv(fp, index=False, encoding="utf-8-sig")
for idx in qi:
    print(df.loc[idx, "value"])
print("saved", fp)

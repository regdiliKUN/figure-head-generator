# -*- coding: utf-8 -*-
"""模板法：真折皱统计（变形后相邻两面夹角 >90°，而模板上 <60°），按样本类别和区域。
用法：python 诊断脚本/模板法_折皱统计.py [随机样本数] [关掉的步骤,逗号分隔] [--hi]"""
import sys, os, collections, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import headgen_core as hc, headgen_template as ht, sweep
from judge_geom import region_of

n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
if len(sys.argv) > 2 and not sys.argv[2].startswith("--"): ht.OFF = set(sys.argv[2].split(","))
T = ht.load_template()
for lod in ("lo", "hi") if "--hi" in sys.argv else ("lo",):
    st = collections.defaultdict(list); reg = collections.Counter(); worst = []; t = time.time()
    for s in sweep.samples(n, seed=0):
        P = hc.clamp(s["P"]); V = ht.warp(T["V_" + lod], T["N_" + lod], P, T)
        bad = ht.folds(V, lod, T); st[s["类"]].append(len(bad))
        if len(bad): worst.append((len(bad), s["名"]))
        for f in bad[:3, 0]:
            reg[region_of(*T["V_" + lod][T["F_" + lod][f]].mean(0))] += 1
    print(f"[{lod}] {time.time()-t:.0f}s  区域 {reg.most_common(5)}  最多 {sorted(worst)[-5:]}")
    for c, v in st.items():
        v = np.array(v); print(f"  {c}：有折皱 {(v>0).sum()}/{len(v)}（{v.sum()} 处）")

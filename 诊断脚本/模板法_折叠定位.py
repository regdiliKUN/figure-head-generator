# -*- coding: utf-8 -*-
"""模板法：随机样本里哪些地方折叠（面法线和模板反向），按区域统计，并找和折叠多少最相关的参数。
用法：python 诊断脚本/模板法_折叠定位.py [样本数]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, collections
import headgen_core as hc, headgen_template as ht, sweep
from judge_geom import region_of

n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
T = ht.load_template(); F = T["F_lo"]; V0 = T["V_lo"]


def fn(V):
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)


N0 = fn(V0)
S = [s for s in sweep.samples(n, seed=0)]
reg = collections.Counter(); cnt = []; Ps = []
for s in S:
    P = hc.clamp(s["P"] if isinstance(s, dict) else s[1])
    V = ht.warp(V0, T["N_lo"], P, T)
    bad = (fn(V) * N0).sum(1) < 0
    cnt.append(bad.sum()); Ps.append(P)
    for c in V0[F[bad]].mean(1)[:: max(1, bad.sum() // 20)]:
        reg[region_of(*c)] += 1
cnt = np.array(cnt)
print("有折叠的样本", (cnt > 0).sum(), "/", len(cnt), " 折叠面数中位", np.median(cnt[cnt > 0]) if (cnt > 0).any() else 0)
print("区域（模板坐标）:", reg.most_common())
keys = list(hc.DEFAULTS)
X = np.array([[p[k] for k in keys] for p in Ps])
cor = [(np.corrcoef(X[:, i], np.log1p(cnt))[0, 1], k) for i, k in enumerate(keys) if X[:, i].std() > 0]
print("和 log(折叠数) 最相关:", [(k, round(c, 2)) for c, k in sorted(cor, key=lambda t: -abs(t[0]))[:8]])

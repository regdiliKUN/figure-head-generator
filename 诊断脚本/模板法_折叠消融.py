# -*- coding: utf-8 -*-
"""模板法：逐个关掉变形步骤，看折叠（面法线反向）是哪一步造成的。用法：python 诊断脚本/模板法_折叠消融.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import collections, numpy as np
import headgen_core as hc, headgen_template as ht, sweep
from judge_geom import region_of

T = ht.load_template(); F = T["F_lo"]; V0 = T["V_lo"]


def fn(V):
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)


N0 = fn(V0)
S = [hc.clamp(s["P"]) for s in sweep.samples(200, seed=0)]
ALL = {"face", "bump", "nosew", "fd", "vface"}
for off in [set(), {"face"}, {"bump"}, {"nosew"}, {"fd"}, {"vface"}, ALL]:
    ht.OFF = off; tot = ns = 0; reg = collections.Counter()
    for P in S:
        b = (fn(ht.warp(V0, T["N_lo"], P, T)) * N0).sum(1) < 0
        tot += b.sum(); ns += b.any()
        for c in V0[F[b]].mean(1)[:: max(1, b.sum() // 5)]:
            reg[region_of(*c)] += 1
    print("关" + ",".join(sorted(off)) if off else "全开", " 样本", ns, " 面", tot, reg.most_common(4))
ht.OFF = set()

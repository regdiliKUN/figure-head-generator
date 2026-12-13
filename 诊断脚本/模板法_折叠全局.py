# -*- coding: utf-8 -*-
"""模板法：只开整体比例变形，分别把 sz/rK/dF/rW 换成常数，看折叠来自哪条曲线。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import headgen_core as hc, headgen_template as ht, sweep

T = ht.load_template(); F = T["F_lo"]; V0 = T["V_lo"]


def fn(V):
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)


N0 = fn(V0)
S = [hc.clamp(s["P"]) for s in sweep.samples(200, seed=0)]
orig = ht._curves
ht.OFF = {"face", "bump", "nosew", "fd", "vface"}
for nm, fix in [("原样", None), ("sz=头深比", "sz"), ("rK=1", "rK"), ("dF=0", "dF"), ("rW=常数", "rW")]:
    def cur(P, fix=fix):
        C = orig(P)
        if fix == "sz": C["sz"] = np.full_like(C["sz"], P["depth"] / hc.DEFAULTS["depth"])
        if fix == "rK": C["rK"] = np.ones_like(C["rK"])
        if fix == "dF": C["dF"] = np.zeros_like(C["dF"])
        if fix == "rW": C["rW"] = np.full_like(C["rW"], P["width"] / hc.DEFAULTS["width"])
        return C
    ht._curves = cur
    tot = ns = 0
    for P in S:
        b = (fn(ht.warp(V0, T["N_lo"], P, T)) * N0).sum(1) < 0
        tot += b.sum(); ns += b.any()
    print(nm, " 样本", ns, " 面", tot)
ht._curves = orig; ht.OFF = set()

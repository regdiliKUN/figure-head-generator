# -*- coding: utf-8 -*-
"""打印模板法的变形曲线（高度映射斜率、宽度比、深度比、前缘偏移、龙骨比）。用法：python 诊断脚本/模板法_曲线.py 年龄 [样貌] [键=值 ...]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, headgen_core as hc, headgen_template as ht

args = sys.argv[1:]
age = args[0] if args and "=" not in args[0] else "少女（老师版）"
style = args[1] if len(args) > 1 and "=" not in args[1] else "标准"
P = hc.make_preset(age, style)
for a in args:
    if "=" in a:
        k, v = a.split("="); P[k] = float(v)
C = ht._curves(hc.clamp(P))
sl = np.gradient(C["Hm"], ht.DH)
for h in np.arange(0, 1.001, .02):
    i = int(round(h / ht.DH))
    print(f"h {h:.2f}  Hm {C['Hm'][i]:.3f}  斜率 {sl[i]:.3f}  rW {C['rW'][i]:.3f}  sz {C['sz'][i]:.3f}  dF {C['dF'][i]:+.4f}  rK {C['rK'][i]:.3f}")

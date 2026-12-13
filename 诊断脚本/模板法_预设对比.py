# -*- coding: utf-8 -*-
"""模板变形法：恒等检查 + 各年龄预设实测 vs 参数 + 出一张预设一览图（每行：新正/侧/3/4，旧正/侧/3/4）
用法：python 诊断脚本/模板法_预设对比.py [输出.png] [--old]"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import headgen_core as hc, headgen_template as ht
from headgen_render import render

out = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "模板法_预设一览.png"
with_old = "--old" in sys.argv
T = ht.load_template()
V = ht.warp(T["V_lo"], T["N_lo"], hc.DEFAULTS, T)
print("恒等检查（默认参数和老师的差）max =", np.abs(V - T["V_lo"]).max())

font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
rows = []
items = [(a, "标准") for a in hc.AGES] + [("少女（老师版）", s) for s in list(hc.STYLES)[1:]]
for a, s in items:
    P = hc.make_preset(a, s)
    t = time.time(); m = ht.generate(P); dt = time.time() - t
    r = hc.measure_head(m)
    print(f"{a}·{s}  {dt:.2f}s  鼻尖高 {P['nose_h']:.3f}/{r['鼻尖高度']:.3f}  头深 {P['depth']:.3f}/{r['头深/头高']:.3f}  "
          f"头宽 {P['width']:.3f}/{r['头宽/头高']:.3f}  下巴后缩 {P['chin_back']:.3f}/{r['下巴后缩']:.3f}  "
          f"下巴宽 {P['chin_w']:.3f}/{r['下巴宽(5%)']:.3f}  下颌宽 {P['jaw_w']:.3f}/{r['下颌宽(15%)']:.3f}  脸颊宽 {P['cheek_w']:.3f}/{r['脸颊宽(30%)']:.3f}")
    c = np.array([0, .5, 0.0]); sc = 1.25
    ims = [render(m, yy, pp, W=300, center=c, scale=sc) for yy, pp in ((0, 0), (90, 0), (35, 8))]
    if with_old:
        mo = hc.generate(P, vs=.006, smooth=6, method="field")
        ims += [render(mo, yy, pp, W=300, center=c, scale=sc) for yy, pp in ((0, 0), (90, 0), (35, 8))]
    row = Image.fromarray(np.concatenate(ims, 1))
    ImageDraw.Draw(row).text((8, 6), f"{a}·{s}" + ("   （左3新 右3旧）" if with_old else ""), fill=(40, 40, 40), font=font)
    rows.append(row)
Image.fromarray(np.concatenate([np.asarray(r) for r in rows], 0)).save(out)
print("已保存", out)

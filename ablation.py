# -*- coding: utf-8 -*-
"""消融扫描：同一批样本（60 随机 + 18 预设），每个改动单独开/关，看全体的横线、鼻侧凹陷、几何分。
用法：python ablation.py  （配置写在 CFGS 里）"""
import json, sys, numpy as np, headgen_core as hc, judge_geom as jg, judge_bands as jb, sweep
from concurrent.futures import ProcessPoolExecutor
CFGS = {
    "现版": {},
    "x>.03 渐变.04": {"_sk_mx": .03},
    "x>.02 渐变.04": {"_sk_mx": .02},
    "x>.01 渐变.04": {"_sk_mx": .01},
    "x>.03 渐变.02": {"_sk_mx": .03, "_sk_mw": .02},
    "x>.02 渐变.06": {"_sk_mx": .02, "_sk_mw": .06},
    "x>.03 渐变.08": {"_sk_mx": .03, "_sk_mw": .08},
}
def samples():
    S = [s for s in sweep.samples(60, seed=7) if s["类"] != "单参极端"]
    pres = [s for s in S if s["类"] == "预设" and s["名"].endswith("×1")]
    return pres + [s for s in S if s["类"] == "随机"]
def one(a):
    cfg, sm = a
    P = dict(sm["P"]); ex = dict(CFGS[cfg])
    if "_clip_ju" in ex: P["jaw_under"] = max(P["jaw_under"], ex.pop("_clip_ju"))
    if "_clip_depth" in ex: P["depth"] = max(P["depth"], ex.pop("_clip_depth"))
    P.update(ex)
    m = hc.generate(P, vs=.008, smooth=6)
    g = jg.analyze(m, P, jg.teacher_reference()); reg = jg.region_stats(m, g, 4); T = jg.teacher_regions()
    nd = reg.get("鼻子/人中", [0, 0])[1] / T["鼻子/人中"][1]
    return cfg, sm["名"], g["几何分"], jb.line_score(m)[0], nd
if __name__ == "__main__":
    S = samples(); jobs = [(c, s) for c in CFGS for s in S]
    res = {}
    with ProcessPoolExecutor(10) as ex:
        for c, n, g, l, nd in ex.map(one, jobs, chunksize=2):
            res.setdefault(c, []).append((g, l, nd))
    print(f"样本 {len(S)} 个（老师横线 {jb.teacher_line():.0f}）")
    print("配置".ljust(12), "几何分均值  横线中位  横线95%  鼻侧凹陷中位")
    for c in CFGS:
        a = np.array(res[c]); print(c.ljust(12), f"{a[:,0].mean():8.2f}  {np.median(a[:,1]):8.0f}  {np.percentile(a[:,1],95):7.0f}  {np.median(a[:,2]):10.2f}")

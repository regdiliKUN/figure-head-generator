# -*- coding: utf-8 -*-
"""验证：9h 当年为“横线长尾”收窄的范围（头深 ≥0.86、下颌底饱满 ≥−0.015）能不能放回去。
长尾后来查明是检测器假象（经验库 9k）。这里在同一批随机样本上：
  A = 头深/下颌底强制落在被收窄掉的区间（头深 0.80～0.86 或 下颌底 −0.05～−0.015）
  B = 同样的样本按收窄后的范围裁回
比结构问题、几何分、横线（新检测器）。范围用参数 RANGE_OVERRIDE 临时放开，不改正式表。
用法：python 诊断脚本/范围恢复验证.py [个数=80]"""
import os, sys, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import headgen_core as hc

WIDE = {"depth": (.80, 1.00), "jaw_under": (-.05, .06)}


def make(n, seed=11):
    rng = np.random.default_rng(seed)
    keys = list(hc.RANGES)
    rng_w = dict(hc.RANGES); rng_w.update(WIDE)
    out = []
    for i in range(n):
        P = {k: rng_w[k][0] + rng.random() * (rng_w[k][1] - rng_w[k][0]) for k in keys}
        mode = i % 3            # 0: 只头深小；1: 只下颌底负；2: 两个都在区间
        if mode in (0, 2): P["depth"] = .80 + rng.random() * .06
        if mode in (1, 2): P["jaw_under"] = -.05 + rng.random() * .035
        out.append((f"样本{i:03d}", P))
    return out


def one(a):
    name, P, wide = a
    import judge_geom as jg, judge_bands as jb, sweep
    # 工作进程会被复用，而且 generate() 里还会再 clamp 一次：每个样本开头按要求设好范围，整个样本期间不还原
    NARROW = {"depth": (.86, 1.00), "jaw_under": (-.015, .06)}
    hc.RANGES.update(WIDE if wide else NARROW)
    q = hc.clamp(P)
    m = hc.generate(q, vs=.008, smooth=6)
    g = jg.analyze(m, q, jg.teacher_reference())
    st = sweep.structural(m, q)
    reg = jg.region_stats(m, g, 4); T = jg.teacher_regions()
    return name, wide, g["几何分"], jb.line_score(m)[0], st, reg.get("下颌底/后颈", [0, 0])[0] / T["下颌底/后颈"][0], q["depth"], q["jaw_under"]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    S = make(n)
    jobs = [(nm, P, w) for nm, P in S for w in (True, False)]
    res = {}
    with ProcessPoolExecutor(10) as ex:
        for r in ex.map(one, jobs, chunksize=2):
            res[(r[0], r[1])] = r
    for w, lab in ((True, "放开范围"), (False, "现范围（裁回）")):
        R = [res[(nm, w)] for nm, _ in S]
        g = np.array([r[2] for r in R]); l = np.array([r[3] for r in R]); jb_ = np.array([r[5] for r in R])
        nst = sum(1 for r in R if r[4])
        print(f"{lab}: 几何分 {g.mean():.2f}（<8 {int((g < 8).sum())}，最低 {g.min():.2f}）横线 中位 {np.median(l):.0f} 95% {np.percentile(l, 95):.0f} 最大 {l.max():.0f}；"
              f"下颌底起伏/老师 中位 {np.median(jb_):.2f}；结构问题 {nst} 个")
        for r in R:
            if r[4]: print("   ", r[0], f"头深{r[6]:.3f} 下颌底{r[7]:+.3f}", r[4])
    d = [(res[(nm, True)][2] - res[(nm, False)][2], nm) for nm, _ in S]; d.sort()
    print("放开比裁回 几何分差：最差", [(nm, round(x, 2)) for x, nm in d[:6]])
    print("变差 >0.2 的个数", sum(1 for x, _ in d if x < -.2), "变好 >0.2", sum(1 for x, _ in d if x > .2))

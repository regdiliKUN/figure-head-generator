# -*- coding: utf-8 -*-
"""两次扫描对比：python compare_sweeps.py 旧名字 新名字 → 扫描结果\对比_旧_新.md"""
import os, sys, json
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    return {r["名"]: r for r in json.load(open(os.path.join(HERE, "扫描结果", name, "results.json"), encoding="utf8"))}


def stats(res):
    ok = [r for r in res.values() if "错误" not in r]
    st = Counter(); hot = Counter()
    for r in ok:
        for s in r["结构问题"]:
            st[s.split("（")[0].split(" 实测")[0]] += 1
        for h in r["热点"][:3]:
            hot[f"{h['区域']}·{h['类型']}"] += 1
    return ok, st, hot


def main(a, b):
    A, B = load(a), load(b)
    okA, stA, hotA = stats(A); okB, stB, hotB = stats(B)
    L = [f"# 扫描对比：{a} → {b}", ""]
    L += ["| 指标 | 修前 | 修后 |", "|---|---|---|"]
    for cls in [None, "预设", "单参极端", "随机"]:
        ga = np.array([r["几何分"] for r in okA if cls is None or r["类"] == cls])
        gb = np.array([r["几何分"] for r in okB if cls is None or r["类"] == cls])
        nm = cls or "全部"
        L.append(f"| {nm} 平均几何分 | {ga.mean():.2f} | {gb.mean():.2f} |")
        L.append(f"| {nm} <8 分个数 | {(ga < 8).sum()} / {len(ga)} | {(gb < 8).sum()} / {len(gb)} |")
    L.append(f"| 出错 | {len(A) - len(okA)} | {len(B) - len(okB)} |")
    la = [r["横线"][0] for r in okA if "横线" in r]; lb = [r["横线"][0] for r in okB if "横线" in r]
    if la and lb:
        import judge_bands as jb; t = jb.teacher_line()
        L.append(f"| 脸颊横线 中位/95%（老师 {t:.0f}）| {np.median(la):.0f} / {np.percentile(la, 95):.0f} | {np.median(lb):.0f} / {np.percentile(lb, 95):.0f} |")
    elif lb:
        import judge_bands as jb; t = jb.teacher_line()
        L.append(f"| 脸颊横线 中位/95%（老师 {t:.0f}）| — | {np.median(lb):.0f} / {np.percentile(lb, 95):.0f} |")
    L += ["", "## 结构问题（样本数）", "| 问题 | 修前 | 修后 |", "|---|---|---|"]
    for k in sorted(set(stA) | set(stB), key=lambda k: -stA.get(k, 0)):
        L.append(f"| {k} | {stA.get(k, 0)} | {stB.get(k, 0)} |")
    L += ["", "## 热点（每样本前 3，次数）", "| 热点 | 修前 | 修后 |", "|---|---|---|"]
    for k in sorted(set(hotA) | set(hotB), key=lambda k: -(hotA.get(k, 0) + hotB.get(k, 0)))[:14]:
        L.append(f"| {k} | {hotA.get(k, 0)} | {hotB.get(k, 0)} |")
    # 分区：起伏 / 凹陷 ÷ 老师同区（中位数，1 = 和老师一样顺）
    import judge_geom as jg
    T = jg.teacher_regions()
    L += ["", "## 分区：相对老师同区（各样本中位数，1=和老师一样；起伏 / 凹陷）", "| 区域 | 修前 | 修后 |", "|---|---|---|"]
    for nm in sorted(T, key=lambda k: -T[k][1]):
        def med(ok, j):
            v = [r["分区"][nm][j] / max(T[nm][j], 1e-6) for r in ok if nm in r.get("分区", {})]
            return np.median(v) if v else float("nan")
        L.append(f"| {nm} | {med(okA, 0):.2f} / {med(okA, 1):.2f} | {med(okB, 0):.2f} / {med(okB, 1):.2f} |")
    # 逐样本：变差最多的
    pair = [(B[n]["几何分"] - A[n]["几何分"], n) for n in A if n in B and "错误" not in A[n] and "错误" not in B[n]]
    pair.sort()
    L += ["", f"## 逐样本（{len(pair)} 对）", f"变好 {sum(1 for d, _ in pair if d > .2)}，持平 {sum(1 for d, _ in pair if abs(d) <= .2)}，变差 {sum(1 for d, _ in pair if d < -.2)}",
          "", "变差最多的："] + [f"- {n}：{A[n]['几何分']} → {B[n]['几何分']}  修后热点 {', '.join(h['区域'] + h['类型'] for h in B[n]['热点'][:3])}" for d, n in pair[:8] if d < -.2]
    out = os.path.join(HERE, "扫描结果", f"对比_{a}_{b}.md")
    open(out, "w", encoding="utf8").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

# -*- coding: utf-8 -*-
"""视觉裁判体检：
  1) 新旧算法盲比：每个预设用旧代码和新代码各生成一个，视觉裁判二选一（左右各一次）
  2) 最差样本会诊：对某次扫描的最差 N 个样本逐个打分，统计反复出现的问题
用法：python vlm_audit.py 旧代码.py 扫描名 [N=8]
"""
import os, sys, json, importlib.util, time
from collections import Counter
import numpy as np

import headgen_core as hc
import judge_vlm as jv

HERE = os.path.dirname(os.path.abspath(__file__))


def load_old(path):
    spec = importlib.util.spec_from_file_location("headgen_old", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def main(old_path, sweep, n=8):
    old = load_old(old_path)
    out = {"盲比": [], "会诊": []}
    print("== 新旧算法盲比（A=旧，B=新）==", flush=True)
    for age in hc.AGES:
        for style in ["标准", "圆脸可爱", "方脸硬朗"]:
            P = hc.make_preset(age, style)
            Pold = old.make_preset(age, style)
            mo = old.generate(Pold, vs=.006, smooth=8); mn = hc.generate(P, vs=.006, smooth=8)
            tgt = f"{age}·{style}"
            win, why = jv.compare(None, None, tgt, imA=jv.sheet(None, mesh=mo), imB=jv.sheet(None, mesh=mn))
            out["盲比"].append({"目标": tgt, "结果": win, "理由": [w.get("理由", "") for w in why]})
            print(f"  {tgt}: {'新' if win == 'B' else '旧' if win == 'A' else '平'}  | {why[0].get('理由', '')}", flush=True)
    c = Counter(r["结果"] for r in out["盲比"])
    print(f"  新胜 {c['B']}，旧胜 {c['A']}，平 {c['平']}", flush=True)

    print(f"== 最差 {n} 个会诊（{sweep}）==", flush=True)
    R = json.load(open(os.path.join(HERE, "扫描结果", sweep, "results.json"), encoding="utf8"))
    worst = sorted([r for r in R if "错误" not in r], key=lambda r: r["几何分"])[:n]
    probs = Counter(); surf = []
    for r in worst:
        cr = jv.critique(r["P"], "二次元手办头（随机参数）")
        for p in cr["问题"]:
            probs[f"{p['部位']}{p['问题']}"] += 1
        surf += cr.get("表面问题", [])
        out["会诊"].append({"名": r["名"], "几何分": r["几何分"], "总分": cr.get("总分"), "问题": cr["问题"], "表面问题": cr.get("表面问题", [])})
        print(f"  {r['名']} 几何分 {r['几何分']} 裁判总分 {cr.get('总分')}：{cr.get('一句话', '')}", flush=True)
    print("  反复出现的问题：", probs.most_common(10), flush=True)
    for s_ in surf: print("   表面：", s_, flush=True)
    json.dump(out, open(os.path.join(HERE, "扫描结果", sweep, "视觉体检.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)

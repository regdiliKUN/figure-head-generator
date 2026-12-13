# -*- coding: utf-8 -*-
r"""裁判修正循环：视觉裁判提意见 → 改参数 → 几何裁判把关 → 二选一确认 → 下一轮

用法：
  python judge_loop.py --age Q版/幼儿 --style 圆脸可爱 --rounds 4
  python judge_loop.py --params 某参数.json --target "成年女性·冷艳" --rounds 3
输出：裁判记录\<目标>_<时间>\  每轮图、裁判原话 log.json、前后对比图、修正后参数.json（界面里“读取参数”可直接用）
"""
import argparse, json, os, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import headgen_core as hc
import judge_geom as jg
import judge_vlm as jv

import sys
HERE = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))  # 打包后记录放 exe 旁边
MAX_DRIFT = .25        # 每个参数离起点最多偏移参数范围的 25%，防止“改着改着变成另一个角色”


def geom_score(P, ref):
    m = hc.generate(P, vs=.006, smooth=6)
    r = jg.analyze(m, P, ref)
    return r["几何分"], r, m


def limit_drift(P, P0):
    out = dict(P)
    for k, (lo, hi) in hc.RANGES.items():
        span = (hi - lo) * MAX_DRIFT
        out[k] = float(np.clip(out[k], P0[k] - span, P0[k] + span))
    return hc.clamp(out)


def run(P0, target, rounds=4, outdir=None, log=print):
    ref = jg.teacher_reference()
    outdir = outdir or os.path.join(HERE, "裁判记录", f"{target.replace('/', '-').replace('·', '_')}_{time.strftime('%m%d_%H%M%S')}")
    os.makedirs(outdir, exist_ok=True)
    P = dict(P0); g, gr, m = geom_score(P, ref)
    img = jv.sheet(P, mesh=m)
    img.save(os.path.join(outdir, "第0轮_起点.png"))
    history = [{"轮": 0, "几何分": g, "参数": P}]
    log(f"起点  几何分 {g}")
    for rd in range(1, rounds + 1):
        t = time.time()
        crit = jv.critique(P, target, img=jv.sheet(P, label=f"待评：{target}", mesh=m))
        log(f"第{rd}轮 裁判总分 {crit.get('总分')}  {crit.get('一句话', '')}")
        for p in crit["问题"]:
            log(f"    · {p['部位']}{p['问题']}（{p.get('程度', 1)}）—— {p.get('依据', '')}")
        for s in crit.get("表面问题", []):
            log(f"    · 表面：{s}")
        entry = {"轮": rd, "裁判": crit}
        if not crit["问题"]:
            log("    没有可映射到参数的问题，停止"); history.append(entry); break
        accepted = False
        for scale in (1.0, .5):
            cand, delta = jv.issues_to_delta(crit["问题"], P, scale)
            cand = limit_drift(cand, P0)
            moved = {k: round(cand[k] - P[k], 4) for k in cand if abs(cand[k] - P[k]) > 1e-6}
            if not moved:
                continue
            gc, gcr, mc = geom_score(cand, ref)
            log(f"    候选（步长×{scale}）改 {', '.join(f'{hc.LABELS[k]}{v:+.3f}' for k, v in moved.items())}  几何分 {gc}")
            if gc < g - .4:
                log("      几何裁判否决（表面变差）"); continue
            imgc = jv.sheet(cand, mesh=mc)
            win, why = jv.compare(P, cand, target, imA=jv.sheet(P, mesh=m), imB=imgc)
            log(f"      二选一：{'候选胜' if win == 'B' else '原来的好' if win == 'A' else '不一致/差不多'}  理由：{why[0].get('理由', '')} | {why[1].get('理由', '')}")
            entry.setdefault("候选", []).append({"步长": scale, "改动": moved, "几何分": gc, "结果": win, "理由": why})
            if win == "B":
                P, g, m = cand, gc, mc; accepted = True
                jv.sheet(P, mesh=m).save(os.path.join(outdir, f"第{rd}轮_采纳.png"))
                break
        entry.update({"采纳": accepted, "几何分": g, "参数": P, "用时": round(time.time() - t, 1)})
        history.append(entry)
        json.dump(history, open(os.path.join(outdir, "log.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
        if not accepted:
            log("    这一轮没有候选胜出，停止（已经是裁判认为的局部最好）"); break
    # 汇总
    json.dump({"格式": "手办头雕生成器参数 v1", "目标": target, "参数": P},
              open(os.path.join(outdir, "修正后参数.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
    before = jv.sheet(P0, label="修正前"); after = jv.sheet(P, label="修正后")
    w, h = before.size; c = Image.new("RGB", (w * 2 + 20, h), (255, 255, 255)); c.paste(before, (0, 0)); c.paste(after, (w + 20, 0))
    c.save(os.path.join(outdir, "前后对比.png"))
    changed = {hc.LABELS[k]: (round(P0[k], 3), round(P[k], 3)) for k in P if abs(P[k] - P0[k]) > 1e-6}
    log(f"完成。改动的参数：{changed}")
    log(f"记录在：{outdir}")
    return P, outdir, history


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--age", default="Q版/幼儿"); ap.add_argument("--style", default="圆脸可爱")
    ap.add_argument("--params"); ap.add_argument("--target"); ap.add_argument("--rounds", type=int, default=4)
    a = ap.parse_args()
    P0 = hc.make_preset(a.age, a.style)
    if a.params:
        d = json.load(open(a.params, encoding="utf8")); P0.update(d.get("参数", d)); P0 = hc.clamp(P0)
    run(P0, a.target or f"{a.age}·{a.style}", a.rounds)

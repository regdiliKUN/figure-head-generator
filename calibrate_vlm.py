# -*- coding: utf-8 -*-
"""视觉裁判校准：用“已知答案”的样本测看图模型能不能胜任检查。

已知答案从哪来（都不靠人眼）：
  嘴    旧上唇（σ.009、宽.09，经验库 9n 修前）= 有双线；现版 = 无
  鼻尖  按中线曲率：鼻尖下 .005～.02 有凹（二阶差 > 8）= 有腰；另加放大的台阶（_tip_step .010）
  下巴  下巴起伏 ÷ 老师：> 2.5 = 有棱，< 2.0 = 无，中间算模糊不计分（关抛光 / 旧抛光 / 现版）
  脸颊  人造横沟 _inj_line 0 / .0008 / .0015 / .003（0 = 无）
  老师的头每个部位都当“无”
每题：部位特写 + 老师参照，问两遍（温度 .2 / .5）；再用整头四视图问一遍做对照。
用法：python calibrate_vlm.py [模型名=qwen3.8:27b]   结果：裁判记录\\校准_<模型>\\
"""
import os, sys, json, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import headgen_core as hc

OLD_LIP = {"_up_sh": .009, "_up_w": .09}


def items():
    out = []
    for a in ["少女（老师版）", "成年男性", "成年女性", "少年"]:
        out.append(("嘴", a, "旧上唇", OLD_LIP)); out.append(("嘴", a, "现版", {}))
    for a in ["少女（老师版）", "成年女性", "儿童", "Q版/幼儿", "成年男性"]:
        out.append(("鼻尖", a, "硬台阶", {"_tip_sw": 0})); out.append(("鼻尖", a, "现版", {}))
    out.append(("鼻尖", "少女（老师版）", "放大台阶", {"_tip_sw": 0, "_tip_step": .010}))
    out.append(("鼻尖", "成年女性", "放大台阶", {"_tip_sw": 0, "_tip_step": .010}))
    for a in ["少女（老师版）", "成年男性", "成年女性", "Q版/幼儿"]:
        out.append(("下巴", a, "关抛光", {"_no_polish": 1}))
        out.append(("下巴", a, "旧抛光", {"_pol_h": .075, "_pol_sig": .014}))
        out.append(("下巴", a, "现版", {}))
    for a in ["少女（老师版）", "成年男性"]:
        for amp in (0, .0008, .0015, .003):
            out.append(("脸颊", a, f"横沟{amp}", {"_inj_line": amp} if amp else {}))
    for part in ["嘴", "鼻尖", "下巴", "脸颊"]:
        out.append((part, "老师", "老师", None))
    return out


def _tip_concave(m, P):
    import judge_bands as jb
    nt = P["nose_h"] + .014
    g, v = jb._section_profile(m, [0, 0, 0], [1, 0, 0], 1, (nt - .06, nt + .06), lambda Q: Q[:, 2] > .15)
    t = g[np.nanargmax(v)]; hs = np.arange(-.03, .006, .005)
    z = np.interp(t + hs, g, v); d2 = np.diff(z, 2) / .005 ** 2
    hh = hs[1:-1]; k = (hh >= -.02) & (hh <= -.005)
    return float(d2[k].max())


def build(it):
    import judge_parts as jp, judge_vlm as jv, judge_geom as jg, judge_bands as jb
    part, age, var, ex = it
    if ex is None:
        m = jp.teacher(); P = dict(jp.TEACHER_P)
    else:
        P = hc.make_preset(age); P.update(ex); m = hc.generate(P, vs=.003, smooth=12)
    # 已知答案
    if ex is None:
        truth, meas = False, None
    elif part == "嘴":
        truth, meas = (var == "旧上唇"), None
    elif part == "鼻尖":
        meas = _tip_concave(m, P); truth = meas > 8
    elif part == "下巴":
        g = jg.analyze(m, P); r = jg.region_stats(m, g, 2); meas = r["下巴"][0] / jg.teacher_regions()["下巴"][0]
        truth = True if meas > 2.5 else (False if meas < 2.0 else None)
    else:
        meas = jb.line_score(m)[0]; truth = bool(ex.get("_inj_line", 0) > 0)
    im = jp.part_image(part, m, P)
    sh = jv.sheet(P, mesh=m) if ex is not None else jv.teacher_sheet()
    return part, age, var, truth, meas, im, sh


def main(model):
    import judge_parts as jp, judge_vlm as jv
    out = os.path.join(HERE, "裁判记录", f"校准_{model.replace(':', '_')}")
    os.makedirs(out, exist_ok=True)
    jv._cfg = lambda: ("http://127.0.0.1:11434", model)
    its = items()
    t0 = time.time()
    with ProcessPoolExecutor(8) as ex:
        built = list(ex.map(build, its))
    print(f"生成 {len(built)} 个样本 {time.time() - t0:.0f} 秒", flush=True)
    res = []
    for i, (part, age, var, truth, meas, im, sh) in enumerate(built):
        tag = f"{i:02d}_{part}_{age[:4]}_{var}".replace("/", "")
        im.save(os.path.join(out, tag + "_特写.png")); sh.save(os.path.join(out, tag + "_整图.png"))
        row = {"部位": part, "预设": age, "版本": var, "答案": truth, "测量": meas}
        try:
            row["特写1"] = jp.ask_part(part, None, None, img=im, temperature=.2)
            row["特写2"] = jp.ask_part(part, None, None, img=im, temperature=.5)
            # 整头四视图对照：同一个问题，参照换成老师的整头四视图
            imgs = [jv._jpeg(jv.teacher_sheet()), jv._jpeg(sh)]
            user = ("第 1 张是参照（老师修过的头，四个视图）。第 2 张是待检查的头（正面、侧面、四分之三、仰视）。只回答第 2 张。\n"
                    f"问题：{jp.PARTS[part]['q']}\n只输出 JSON：{{\"有\": \"是\" 或 \"否\", \"把握\": 1-3, \"位置\": \"...\"}}")
            r = jv.ask(jp.SYSTEM, user, imgs, temperature=.2)
            row["整图"] = {"有": str(r.get("有", "")).startswith("是"), "把握": r.get("把握"), "位置": r.get("位置", "")}
        except Exception as e:
            row["错误"] = str(e)
        res.append(row)
        f = lambda k: ("是" if row[k]["有"] else "否") if k in row else "-"
        print(f"[{i + 1}/{len(built)}] {part} {age} {var} 答案={truth} 测量={meas if meas is None else round(meas, 2)} "
              f"特写={f('特写1')}/{f('特写2')} 整图={f('整图')}  {row.get('特写1', {}).get('位置', '')}", flush=True)
        json.dump(res, open(os.path.join(out, "结果.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
    summarize(res, out)


def summarize(res, out, modes=("特写1", "特写2", "整图")):
    L = ["# 视觉裁判校准结果", ""]
    for mode in modes:
        L.append(f"## {mode}"); L.append("| 部位 | 有缺陷→检出 | 无缺陷→误报 | 模糊样本 |"); L.append("|---|---|---|---|")
        for part in ["嘴", "鼻尖", "下巴", "脸颊", "全部"]:
            R = [r for r in res if mode in r and (part == "全部" or r["部位"] == part)]
            pos = [r for r in R if r["答案"] is True]; neg = [r for r in R if r["答案"] is False]; amb = [r for r in R if r["答案"] is None]
            L.append(f"| {part} | {sum(r[mode]['有'] for r in pos)}/{len(pos)} | {sum(r[mode]['有'] for r in neg)}/{len(neg)} | "
                     f"{sum(r[mode]['有'] for r in amb)}/{len(amb)} 说有 |")
        L.append("")
    R = [r for r in res if "特写1" in r and "特写2" in r]
    if R:
        L.append(f"特写两遍一致：{sum(r['特写1']['有'] == r['特写2']['有'] for r in R)}/{len(R)}")
    L += ["", "## 逐条", "| 部位 | 预设 | 版本 | 答案 | 测量 | " + " | ".join(modes) + " | 说的位置 |", "|---|---|---|---|---|" + "---|" * (len(modes) + 1)]
    yn = lambda r, k: ("是" if r[k]["有"] else "否") + str(r[k].get("把握", "")) if k in r else "-"
    for r in res:
        L.append(f"| {r['部位']} | {r['预设']} | {r['版本']} | {r['答案']} | {'' if r['测量'] is None else round(r['测量'], 2)} | "
                 + " | ".join(yn(r, k) for k in modes) + f" | {'；'.join(r[k].get('位置', '') for k in modes if k in r and r[k].get('位置'))} |")
    open(os.path.join(out, "汇总.md"), "w", encoding="utf8").write("\n".join(L))
    print("\n".join(L[:40]))


def main_modes(model, modes=("斑马纹", "曲率色"), parts=("嘴", "鼻尖", "下巴")):
    """斑马纹 / 曲率着色：把形状缺陷翻译成 2D 图案再问（经验库 16d 的下一步）"""
    import judge_parts as jp, judge_vlm as jv
    out = os.path.join(HERE, "裁判记录", f"校准图案_{model.replace(':', '_')}")
    os.makedirs(out, exist_ok=True)
    jv._cfg = lambda: ("http://127.0.0.1:11434", model)
    its = [it for it in items() if it[0] in parts]
    t0 = time.time()
    with ProcessPoolExecutor(8) as ex:
        built = list(ex.map(build_modes, [(it, modes) for it in its]))
    print(f"生成 {len(built)} 个样本 {time.time() - t0:.0f} 秒", flush=True)
    res = []
    for i, (part, age, var, truth, meas, ims) in enumerate(built):
        row = {"部位": part, "预设": age, "版本": var, "答案": truth, "测量": meas}
        for mode, im in ims.items():
            im.save(os.path.join(out, f"{i:02d}_{part}_{age[:4]}_{var}_{mode}.png".replace("/", "")))
            try:
                row[mode] = jp.ask_part(part, None, None, img=im, mode=mode, temperature=.2)
            except Exception as e:
                row[mode] = {"有": False, "把握": 0, "位置": f"错误：{e}"}
        res.append(row)
        print(f"[{i + 1}/{len(built)}] {part} {age} {var} 答案={truth} " + " ".join(f"{k}={'是' if row[k]['有'] else '否'}" for k in modes), flush=True)
        json.dump(res, open(os.path.join(out, "结果.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
    summarize(res, out, modes)


def build_modes(a):
    it, modes = a
    import judge_parts as jp
    part, age, var, truth, meas, _, _ = build(it)
    ex = it[3]
    if ex is None:
        m = jp.teacher(); P = dict(jp.TEACHER_P)
    else:
        P = hc.make_preset(age); P.update(ex); m = hc.generate(P, vs=.003, smooth=12)
    return part, age, var, truth, meas, {md: jp.part_image(part, m, P, mode=md) for md in modes}


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--modes":
        main_modes(sys.argv[2]); sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "--summary":
        d = sys.argv[2]; summarize(json.load(open(os.path.join(d, "结果.json"), encoding="utf8")), d)
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "qwen3.8:27b")

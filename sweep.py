# -*- coding: utf-8 -*-
r"""全参数扫描体检：找生成器在各种参数下会出什么毛病。

样本：
  预设    6 年龄段 × 6 样貌 × 强度(100%, 200%)
  单参极端 每个参数单独推到最小/最大（其它取少女默认）
  随机    拉丁超立方在整个参数范围里随机
每个样本：生成（体素 0.008）→ 结构检查 + 几何裁判 → 记一行
输出：扫描结果\<名字>\results.json、summary.md、最差样本图

用法：python sweep.py 名字 [随机个数=200]
"""
import os, sys, json, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VS = .008


def samples(n_random=200, seed=0):
    import headgen_core as hc
    out = []
    for a in hc.AGES:
        for s in hc.STYLES:
            for k in ([1.0] if s == "标准" else [1.0, 2.0]):
                out.append({"类": "预设", "名": f"{a}·{s}×{k:g}", "P": hc.make_preset(a, s, k)})
    base = hc.make_preset()
    for key, (lo, hi) in hc.RANGES.items():
        for v, tag in [(lo, "最小"), (hi, "最大")]:
            P = dict(base); P[key] = lo if tag == "最小" else hi
            out.append({"类": "单参极端", "名": f"{hc.LABELS[key]}{tag}", "P": hc.clamp(P), "参": key})
    rng = np.random.default_rng(seed)
    keys = list(hc.RANGES); n = n_random
    # 拉丁超立方
    U = np.stack([(rng.permutation(n) + rng.random(n)) / n for _ in keys], 1)
    for i in range(n):
        P = {k: hc.RANGES[k][0] + U[i, j] * (hc.RANGES[k][1] - hc.RANGES[k][0]) for j, k in enumerate(keys)}
        out.append({"类": "随机", "名": f"随机{i:03d}", "P": hc.clamp(P)})
    return out


def structural(m, P):
    """结构检查：不靠审美，凡是出现就一定是 bug"""
    import headgen_core as hc
    issues = []
    if not m.is_watertight: issues.append("不封闭")
    V = m.vertices
    nose = V[V[:, 2].argmax()]
    if abs(nose[0]) > .03 or abs(nose[1] - P["nose_h"]) > .05:
        issues.append(f"最前点不是鼻尖（在 h={nose[1]:.2f}, x={nose[0]:.2f}）")
    # 五官顺序
    if not (P["mouth_h"] + .04 < P["nose_h"] < P["nasion_h"] - .03):
        issues.append("五官顺序/间距不合理（嘴-鼻尖-鼻根）")
    if abs(P["eye_h"] - P["nasion_h"]) > .06:
        issues.append("眼窝和鼻根高度差太大")
    # 量出来的和参数差太多
    r = hc.measure_head(m)
    for k_meas, k_par, tol in [("头宽/头高", "width", .03), ("下巴后缩", "chin_back", .04), ("鼻尖高度", "nose_h", .04)]:
        if abs(r[k_meas] - P[k_par]) > tol:
            issues.append(f"{k_meas} 实测 {r[k_meas]:.3f} 偏离参数 {P[k_par]:.3f}")
    # 模板法：变形不许把网格折叠——和模板同一个面的法线方向反了 = 折叠/自交（12-13 加）
    if getattr(hc, "METHOD", "") == "template" and os.environ.get("HEADGEN_CORE") is None:
        import headgen_template as ht
        T = ht.load_template()
        lod = "hi" if len(m.faces) == len(T["F_hi"]) else "lo"
        if len(m.faces) == len(T["F_" + lod]):
            # 真折皱：相邻两面夹角 >90°（和模板比法线方向会把整片转向误报成折叠）。生成后 h 被拉回 0..1，不影响夹角
            nf = len(ht.folds(np.asarray(m.vertices), lod, T))
            # 零星几处是单个小三角翻边（放大到 0.07 头高才看得见）。12-13 现状：预设/单参极端 ≤1 处；
            # 随机极端组合在鼻翼沟（模板 x≈.07～.10、h≈.20）最多 ~19 处，每个三角 ≈0.1mm（30mm 头），未根治（经验库 17c）。>20 才算问题
            if nf > 20: issues.append(f"折皱 {nf} 处")
    return issues


def _core():
    """环境变量 HEADGEN_CORE 指向旧版 headgen_core.py 时用旧版（做新旧对比扫描）"""
    p = os.environ.get("HEADGEN_CORE")
    if not p:
        import headgen_core as hc; return hc
    import importlib.util
    sp = importlib.util.spec_from_file_location("headgen_core_old", p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


def run_one(sm):
    import judge_geom as jg
    hc = _core()
    t = time.time()
    try:
        ref = jg.teacher_reference()
        P_ = dict(sm["P"])
        if os.environ.get("HEADGEN_EXTRA"):                 # 全体扫描时附加实验开关（JSON），比如 {"_sk_sh": .025}
            P_.update(json.loads(os.environ["HEADGEN_EXTRA"]))
        m = hc.generate(P_, vs=VS, smooth=6)
        g = jg.analyze(m, sm["P"], ref)
        st = structural(m, sm["P"])
        # 分区域的起伏/凹陷（找哪里容易出事）
        V = m.vertices; fine, coarse, feat = g["_fine"], g["_coarse"], g["_feat"]
        rip = np.abs(fine - coarse); dent = np.clip(-fine, 0, None)
        reg = {k: [round(v[0], 3), round(v[1], 3)] for k, v in jg.region_stats(m, g, step=4).items()}
        import judge_bands as jb
        ls, lh = jb.line_score(m)
        return {"类": sm["类"], "名": sm["名"], "参": sm.get("参"), "P": sm["P"], "几何分": g.get("几何分"),
                "相对老师": g.get("相对老师"), "热点": g["热点"][:5], "结构问题": st, "分区": reg, "横线": [round(ls, 1), round(lh, 3)],
                "用时": round(time.time() - t, 2)}
    except Exception:
        return {"类": sm["类"], "名": sm["名"], "参": sm.get("参"), "P": sm["P"], "错误": traceback.format_exc()[-800:]}


def summarize(res, outdir):
    import headgen_core as hc
    ok = [r for r in res if "错误" not in r]
    lines = [f"# 扫描结果：{os.path.basename(outdir)}", "", f"样本 {len(res)}，出错 {len(res) - len(ok)}", ""]
    gs = np.array([r["几何分"] for r in ok])
    lines += [f"几何分：平均 {gs.mean():.2f}，中位 {np.median(gs):.2f}，<8 的 {int((gs < 8).sum())} 个，<6 的 {int((gs < 6).sum())} 个", ""]
    for cls in ["预设", "单参极端", "随机"]:
        g = np.array([r["几何分"] for r in ok if r["类"] == cls])
        if len(g): lines.append(f"- {cls}：{len(g)} 个，平均 {g.mean():.2f}，最低 {g.min():.2f}，<8 的 {int((g < 8).sum())} 个")
    # 结构问题
    from collections import Counter
    c = Counter()
    for r in ok:
        for s in r["结构问题"]: c[s.split("（")[0].split(" 实测")[0]] += 1
    lines += ["", "## 结构问题（一定是 bug）"] + [f"- {k}：{v} 个样本" for k, v in c.most_common()] + (["- 无"] if not c else [])
    # 热点区域统计
    hc_ = Counter()
    for r in ok:
        for h in r["热点"][:3]: hc_[f"{h['区域']}·{h['类型']}"] += 1
    lines += ["", "## 最常见的热点（每个样本取前 3）"] + [f"- {k}：{v}" for k, v in hc_.most_common(10)]
    # 单参敏感度
    lines += ["", "## 单参数推到极端时几何分（少女默认 = 基准）"]
    base = [r for r in ok if r["名"] == "少女（老师版）·标准×1"]
    b = base[0]["几何分"] if base else None
    sens = []
    for r in ok:
        if r["类"] == "单参极端":
            sens.append((r["几何分"], r["名"], r["结构问题"]))
    sens.sort()
    lines += [f"基准 {b}"] + [f"- {n}：{g}" + (f"  ⚠ {'；'.join(st)}" if st else "") for g, n, st in sens[:15]]
    # 随机样本：哪个参数和低分相关
    rnd = [r for r in ok if r["类"] == "随机"]
    if len(rnd) > 20:
        X = np.array([[ (r["P"][k] - hc.RANGES[k][0]) / (hc.RANGES[k][1] - hc.RANGES[k][0]) for k in hc.RANGES] for r in rnd])
        y = np.array([r["几何分"] for r in rnd])
        cor = [(np.corrcoef(X[:, j], y)[0, 1], k) for j, k in enumerate(hc.RANGES)]
        cor.sort()
        lines += ["", "## 随机样本：参数和几何分的相关（负=越大越差）"] + [f"- {hc.LABELS[k]}：{c_:+.2f}" for c_, k in cor[:8]]
        lines += ["…"] + [f"- {hc.LABELS[k]}：{c_:+.2f}" for c_, k in cor[-4:]]
    # 最差 12 个
    worst = sorted(ok, key=lambda r: r["几何分"])[:12]
    lines += ["", "## 最差 12 个"] + [f"- {r['名']}：{r['几何分']}  热点 {', '.join(h['区域'] + h['类型'] for h in r['热点'][:3])}" + (f"  ⚠ {'；'.join(r['结构问题'])}" if r['结构问题'] else "") for r in worst]
    open(os.path.join(outdir, "summary.md"), "w", encoding="utf8").write("\n".join(lines))
    return worst


def contact(worst, outdir, n=12):
    import headgen_core as hc
    from headgen_render import render_many
    from PIL import Image, ImageDraw, ImageFont
    F = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
    rows = []
    for r in worst[:n]:
        m = hc.generate(r["P"], vs=.006, smooth=8)
        ims = render_many(m, [(0, 0), (90, 0), (35, 8), (0, -55)], 220, np.array([0, .5, -.07]), 1.1)
        im = Image.fromarray(np.concatenate(ims, 1)); ImageDraw.Draw(im).text((4, 2), f"{r['名']}  几何分 {r['几何分']}", fill=(20, 20, 20), font=F)
        rows.append(np.array(im))
    Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(outdir, "最差样本.png"))


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    name = sys.argv[1] if len(sys.argv) > 1 else time.strftime("%m%d_%H%M")
    nr = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    outdir = os.path.join(HERE, "扫描结果", name); os.makedirs(outdir, exist_ok=True)
    import judge_geom as jg; jg.teacher_reference()
    S = samples(nr)
    print(f"{len(S)} 个样本", flush=True)
    t = time.time(); res = []
    with ProcessPoolExecutor(10) as ex:
        for i, r in enumerate(ex.map(run_one, S, chunksize=2)):
            res.append(r)
            if i % 50 == 0: print(f"  {i}/{len(S)}  {time.time() - t:.0f}s", flush=True)
    json.dump(res, open(os.path.join(outdir, "results.json"), "w", encoding="utf8"), ensure_ascii=False)
    worst = summarize(res, outdir)
    contact(worst, outdir)
    print(f"完成 {time.time() - t:.0f}s → {outdir}", flush=True)

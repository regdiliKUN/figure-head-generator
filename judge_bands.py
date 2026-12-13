# -*- coding: utf-8 -*-
"""横向条纹检测：放样（按高度一片片截面）特有的毛病——沿高度方向的细小起伏，看起来像打印层纹/刀痕。

做法：
  · 在前半张脸取多条竖直剖面 z(h)（固定 x），带通滤波（去掉 > 0.03H 的大形、去掉 < 0.003H 的网格噪声），
    剩下的就是“沿高度方向的细起伏”。
  · 同样取多条水平剖面 z(x)（固定 h）做对照。放样造成的问题只在竖直方向有，水平方向没有 → 竖/横比值高 = 条纹。
  · 和老师的头比：竖直起伏 ÷ 老师竖直起伏；并列出条纹最强的几个高度，方便对到是哪个参数/哪段曲线。
"""
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d

STEP = .002            # 采样间距（H）
SIG_FINE = .0035       # 去网格噪声
SIG_COARSE = .03       # 去大形
LEGACY_BINS = False    # True = 旧的“小格取顶点”剖面（只为和旧扫描对照用；它会在粗网格上取到后面的下颌底，见经验库 9k）


def _section_profile(m, origin, normal, axis, coord_range, keep):
    S = m.section(plane_origin=origin, plane_normal=normal)
    if S is None:
        return None, None
    grid = np.arange(coord_range[0], coord_range[1], STEP)
    vals = np.full(len(grid), np.nan)
    if LEGACY_BINS:
        P = np.vstack(S.discrete)
        P = P[keep(P)]
        if len(P) < 20:
            return None, None
        for i, g in enumerate(grid):
            k = np.abs(P[:, axis] - g) < STEP * .75
            if k.any():
                vals[i] = P[k, 2].max()          # 取最前面的 z（脸面）
        return grid, vals
    # 沿截线的每条线段插值求交，取最前面的 z（脸面）。
    # 旧做法“每个小格里取顶点的最大 z”：网格粗时脸面截线的顶点间距 > 小格，有的格子里没有脸面顶点，
    # 就取到了后面的下颌底/后颈（头深小、下颌底饱满为负时它们落在 z>−0.05 里）→ 剖面上出现 0.3→−0.03 的尖刺，
    # 带通后变成“横线 500～700”的假长尾（经验库 9k）。老师的网格极密，不会出现空格，所以只在生成的头上出现。
    A = np.vstack([p[:-1] for p in S.discrete]); Bq = np.vstack([p[1:] for p in S.discrete])
    a, b = A[:, axis], Bq[:, axis]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    for i, g in enumerate(grid):
        k = (lo <= g) & (hi >= g) & (hi - lo > 1e-12)
        if not k.any():
            continue
        t = (g - a[k]) / (b[k] - a[k])
        Q = A[k] + (Bq[k] - A[k]) * t[:, None]
        Q = Q[keep(Q)]
        if len(Q):
            vals[i] = Q[:, 2].max()
    if np.isfinite(vals).sum() < 20:
        return None, None
    return grid, vals


def _bandpass(v):
    ok = ~np.isnan(v)
    if ok.sum() < 30:
        return None
    idx = np.arange(len(v))
    v = np.interp(idx, idx[ok], v[ok])
    fine = gaussian_filter1d(v, SIG_FINE / STEP)
    coarse = gaussian_filter1d(v, SIG_COARSE / STEP)
    bp = fine - coarse
    bp[~ok] = 0
    return bp


def analyze(m, h_range=(.08, .55), xs=(-.2, -.15, -.1, -.06, -.03, .03, .06, .1, .15, .2), hs_h=None):
    """返回 竖直/水平带通能量、竖横比、条纹最强的高度"""
    V = m.vertices
    vert_bp, hs_grid = [], None
    for x0 in xs:
        g, v = _section_profile(m, [x0, 0, 0], [1, 0, 0], 1, h_range, lambda P: P[:, 2] > .05)
        if g is None:
            continue
        bp = _bandpass(v)
        if bp is not None:
            vert_bp.append(bp); hs_grid = g
    hs_h = hs_h or np.arange(h_range[0] + .02, h_range[1] - .02, .03)
    hor_e = []
    for h0 in hs_h:
        g, v = _section_profile(m, [0, h0, 0], [0, 1, 0], 0, (-.22, .22), lambda P: P[:, 2] > .05)
        if g is None:
            continue
        bp = _bandpass(v)
        if bp is not None:
            hor_e.append(np.sqrt(np.mean(bp ** 2)))
    VB = np.array(vert_bp)
    ev = float(np.sqrt(np.mean(VB ** 2)))
    eh = float(np.mean(hor_e)) if hor_e else float("nan")
    prof = np.sqrt(np.mean(VB ** 2, 0))                 # 每个高度的条纹强度（跨 x 平均）
    # 条纹最强的几个高度（局部峰）
    peaks = []
    for i in np.argsort(-prof):
        if len(peaks) >= 6:
            break
        if all(abs(hs_grid[i] - p[0]) > .012 for p in peaks):
            peaks.append((round(float(hs_grid[i]), 3), round(float(prof[i]) * 1e4, 2)))
    return {"竖直起伏": ev * 1e4, "水平起伏": eh * 1e4, "竖横比": ev / max(eh, 1e-9),
            "条纹高度": peaks, "_prof": prof, "_hs": hs_grid}


def cheek_lines(m, h_range=(.03, .6), xs=(.1, .115, .13, .145, .16), report=(.12, .5)):
    # 列只取到 x=.16：再往外就靠近轮廓线，表面几乎侧对着，形状一点点变化 z 就大跳，会把轮廓变化误判成横线（经验库 9f）
    """贯穿脸颊的横线：只看脸颊列（|x|≥0.1，这里本来没有五官），在同一高度、多条列都同号的起伏才算横线。
    返回 (最强横线强度, 所在高度, 每个高度的一致起伏曲线)。强度 = 各列带通值的平均（同号才不抵消）× 1e4"""
    cols, hs_grid = [], None
    for x0 in list(xs) + [-x for x in xs]:
        g, v = _section_profile(m, [x0, 0, 0], [1, 0, 0], 1, h_range, lambda P: P[:, 2] > -.05)
        if g is None:
            continue
        bp = _bandpass(v)
        if bp is not None:
            cols.append(bp); hs_grid = g
    C = np.array(cols)
    coh = np.abs(C.mean(0))                       # 同号一致的部分
    coh[(hs_grid < report[0]) | (hs_grid > report[1])] = 0   # 两端是滤波边界，不算（嘴唇以下另有五官）
    i = int(np.argmax(coh))
    peaks = []
    for j in np.argsort(-coh):
        if len(peaks) >= 4: break
        if all(abs(hs_grid[j] - p[0]) > .012 for p in peaks):
            peaks.append((round(float(hs_grid[j]), 3), round(float(coh[j]) * 1e4, 2)))
    return float(coh[i] * 1e4), float(hs_grid[i]), peaks


LINE_RANGE = (.2, .5)      # 嘴唇以上到额头：老师的头在这一段没有贯穿脸颊的横线（.15~.19 的是脸颊肉下缘，属自然起伏）


def line_score(m):
    """贯穿脸颊横线的强度（高度段 LINE_RANGE 内最强的一条），和老师同段比"""
    s, h, pk = cheek_lines(m, report=LINE_RANGE)
    return s, h


_TEACHER_LINE = None


def teacher_line():
    global _TEACHER_LINE
    if _TEACHER_LINE is None:
        T = trimesh.load(r"D:/Desktop/head_practice/老师改的头.obj", process=False)
        V = (T.vertices - [0, T.vertices[:, 1].min(), 0]) / np.ptp(T.vertices[:, 1])
        _TEACHER_LINE = line_score(trimesh.Trimesh(V, T.faces, process=False))[0]
    return _TEACHER_LINE


_TEACHER = None


def teacher():
    global _TEACHER
    if _TEACHER is None:
        T = trimesh.load(r"D:/Desktop/head_practice/老师改的头.obj", process=False)
        V = (T.vertices - [0, T.vertices[:, 1].min(), 0]) / np.ptp(T.vertices[:, 1])
        _TEACHER = analyze(trimesh.Trimesh(V, T.faces, process=False))
    return _TEACHER


if __name__ == "__main__" and len(sys.argv if 'sys' in dir() else []) > 99:
    pass

if __name__ == "__main__":
    import sys, headgen_core as hc
    t = teacher()
    print("老师：竖直 %.2f 水平 %.2f 竖横比 %.2f 条纹高度 %s" % (t["竖直起伏"], t["水平起伏"], t["竖横比"], t["条纹高度"]))
    for vs in [.004, .006, .008]:
        for age in ["少女（老师版）", "Q版/幼儿", "成年男性"]:
            m = hc.generate(hc.make_preset(age), vs=vs, smooth=10 if vs <= .004 else 8)
            r = analyze(m)
            print("体素 %.3f %-8s 竖直 %.2f（老师的 %.1f 倍）水平 %.2f 竖横比 %.2f 条纹高度 %s" % (
                vs, age, r["竖直起伏"], r["竖直起伏"] / t["竖直起伏"], r["水平起伏"], r["竖横比"], r["条纹高度"]))

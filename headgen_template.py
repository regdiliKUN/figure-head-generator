# -*- coding: utf-8 -*-
"""手办头雕生成器 · 模板变形法（2026-12-13 起默认）

旧方法（headgen_core.build_field）用横截面拼隐式场再 marching cubes，表面质量有上限：
鼻子像个洞、下巴疙瘩、没有眉眼结构。新方法直接拿老师雕好的头当模板，参数只驱动光滑变形：

  1. 局部五官（在模板坐标里做）
     · 眼窝：从正脸高度图里取出眼窝的起伏，搬到新位置、按大小缩放、按深度放大缩小
     · 嘴：取出嘴部起伏按嘴宽横向缩放、嘴角上下挪、嘴缝深度单独缩放
     · 鼻宽：鼻子附近横向缩放
     · 眉弓/颧骨/婴儿肥/下颌角：沿法线加减光滑鼓包（量 = 参数 − 老师的值）
     · 脸面圆度/下半脸 V 度：前半截面的后退量按参数改
  2. 整体比例（把模板搬到目标参数）
     · 高度：下巴 0、嘴缝、鼻尖、鼻根、头顶 1 这几个点对齐，中间单调光滑插值
     · 宽度：每个高度乘 W目标(h')/W老师(h)（W 用旧算法的正面外轮廓曲线，只取比值）
     · 前后：以脸面为锚点，头深按比例缩放；正中线突出部分（鼻、人中、唇）按龙骨高度比例缩放
  所有一维曲线都沿高度磨顺（经验库第 7 条：分段曲线的折点会变成横纹）。
  参数 = 老师默认值时，每一步都是恒等变换，输出就是老师的头。
"""
import os, sys
import numpy as np
from scipy.interpolate import PchipInterpolator as Pchip
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
import trimesh

import headgen_core as hc

NOSE_Z = hc.NOSE_Z
_T = None
OFF = set()          # 诊断用：关掉某些步骤 {"face","bump","nosew","fd","vface"}


def _base_dir():
    return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))


def load_template():
    """读模板（只读一次）。预先算好每个精度的顶点法线、高度图的各层起伏。"""
    global _T
    if _T is not None:
        return _T
    d = np.load(os.path.join(_base_dir(), "template_teacher.npz"))
    T = {k: d[k] for k in d.files}
    for lod in ("hi", "lo"):
        m = trimesh.Trimesh(T["V_" + lod].astype(np.float64), T["F_" + lod], process=False)
        # 鼓包沿法线推：减面后的顶点法线有噪声（细长三角形处能偏 30°），推 .014 就成了一个个小黑点（婴儿肥消融定位）。
        # 改用磨顺的法线：沿网格邻接平均若干次（只用来定方向，不改形状）
        import scipy.sparse as sp
        e = m.edges_unique; n = len(m.vertices)
        A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
        A = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        Nn = np.asarray(m.vertex_normals)
        for _ in range(12 if lod == "hi" else 6):
            Nn = .5 * Nn + .5 * (A @ Nn)
            Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
        T["N_" + lod] = Nn
        T["V_" + lod] = T["V_" + lod].astype(np.float64)
        T["A_" + lod] = A                                   # 邻接平均矩阵（折皱修复用）
        T["adj_" + lod] = m.face_adjacency
        fa = _face_normals(T["V_" + lod], T["F_" + lod]); aj = m.face_adjacency
        T["ok_" + lod] = (fa[aj[:, 0]] * fa[aj[:, 1]]).sum(1) > .5   # 模板上本来就尖的几处（<60°以外）不算
    step = float(T["gx"][1] - T["gx"][0]); T["step"] = step
    zg = T["zg"].astype(np.float64); T["zg"] = zg
    T["rel_eye"] = zg - gaussian_filter(zg, .06 / step, mode="nearest")     # 眼窝层（大尺度）
    T["rel_mouth"] = zg - gaussian_filter(zg, .02 / step, mode="nearest")   # 嘴部层（唇、嘴角）
    T["rel_slit"] = zg - gaussian_filter(zg, .006 / step, mode="nearest")   # 嘴缝层（细）
    zs = gaussian_filter(zg, .01 / step, mode="nearest")
    T["zg_s"] = zs
    gzx, gzh = np.gradient(zs, step)
    T["nz_g"] = 1 / np.sqrt(1 + gzx ** 2 + gzh ** 2)                      # 高度图朝前程度（编辑权重用）
    _T = T
    return T


# ---------------------------------------------------------------------------
# 一维工具
# ---------------------------------------------------------------------------
HH = np.linspace(0, 1, 2001)
DH = HH[1] - HH[0]


def _smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _odd_smooth(delta, sigma):
    """对两端为 0 的增量曲线做高斯磨顺，两端做奇延拓 → 磨完端点仍是 0、斜率连续。"""
    ext = np.r_[-delta[1:][::-1], delta, -delta[:-1][::-1]]
    sm = gaussian_filter1d(ext, sigma / DH, mode="nearest")
    n = len(delta)
    return sm[n - 1:2 * n - 1]


def _clamped_smooth(fn_vals, lo, hi, sigma):
    """h<lo、h>hi 的部分用端点值（比值在下巴尖/头顶 0/0 不稳定），再磨顺。"""
    v = fn_vals.copy()
    v[HH < lo] = v[np.searchsorted(HH, lo)]
    v[HH > hi] = v[np.searchsorted(HH, hi) - 1]
    return gaussian_filter1d(v, sigma / DH, mode="nearest")


def _interp(h, table):
    return np.interp(np.clip(h, 0, 1), HH, table)


# ---------------------------------------------------------------------------
# 由参数算出所有变形曲线
# ---------------------------------------------------------------------------
def _curves(P):
    P0 = hc.clamp(dict(hc.DEFAULTS))
    W0, Fs0, B0, KA0, KW0, kmax0, BACK0, MID0 = hc._profiles(P0)
    Wp, Fsp, Bp, KAp, KWp, kmaxp, BACKp, MIDp = hc._profiles(P)
    # 高度对齐：下巴 / 嘴缝 / 鼻尖 / 鼻根 / 头顶
    ks = np.array([0, P0["mouth_h"], P0["nose_h"], P0["nasion_h"], 1.0])
    kt = np.array([0, P["mouth_h"], P["nose_h"], P["nasion_h"], 1.0])
    # 竖直缩放比（映射斜率）变化太急 → 脸面倾斜度跟着急变 → 一道横折痕（成年男性“去鼻根高度”消融：
    # 鼻梁段被压到 .64、上面 1.0，σ .025 时眼睛下方横贯一道线）。磨开到 σ .05，再迭代修正让五官高度仍然对准
    kt_adj = kt.copy()
    for _ in range(6):
        # 分段线性再高斯磨顺（处处光滑，斜率不会超出各段斜率的范围）。PCHIP + 迭代修正在头顶端会冲过头，
        # 鼻根最大时头顶斜率只剩 .15 → 头顶被压扁出折皱 35 处
        raw = np.interp(HH, ks, kt_adj)
        Hm = HH + _odd_smooth(raw - HH, .05)
        kt_adj = kt_adj - (np.interp(ks, HH, Hm) - kt)
        kt_adj[0], kt_adj[-1] = 0, 1
    Hm = np.maximum.accumulate(Hm)                         # 保证单调
    Hm_inv = lambda h: np.interp(h, Hm, HH)
    hp = Hm
    # 宽度比
    # 头顶 W→0，比值在 .95 以上变化很急；原来截到 .985 → 鼻根最大时头顶 26 个面折皱。截到 .92、磨得更开
    rW = _clamped_smooth(Wp(hp) / np.maximum(W0(HH), 1e-6), .04, .92, .025)
    # 前后：以脸面（不含龙骨）为锚，深度按头深比例统一缩放。
    # 以前按每个高度的“前缘−后缘”比值缩放：下颌一带比值在 .91～1.05 之间来回，乘上后脑离脸 .9 的距离 → 后脑被剪切 45°，
    # 200 个随机样本里 120 个有面翻转（经验库 17c）。下巴底厚/下颌底饱满改成下颌底的局部鼓包（warp 里）
    sz = np.full_like(HH, P["depth"] / P0["depth"])
    dF = gaussian_filter1d(Fsp(hp) - Fs0(HH), .01 / DH, mode="nearest")
    # 正中线突出（龙骨 + 中线差）比例
    M0 = KA0(HH) + MID0(HH); Mp = KAp(hp) + MIDp(hp)
    # 鼻根附近老师的突出量≈0，比值 0/0 不稳：eps 取大、比值本身再磨开（eps .01/σ .01 时 rK 在 h .30→.34 从 .66 跳到 1.0，
    # 鼻根一道横折痕，“只改鼻根高度”消融定位）
    eps = .025
    rK = np.clip((np.maximum(Mp, 0) + eps) / (np.maximum(M0, 0) + eps), .3, 2.5)
    rK = gaussian_filter1d(rK, .025 / DH, mode="nearest")
    return dict(P0=P0, Hm=Hm, Hm_inv=Hm_inv, rW=rW, sz=sz, dF=dF, rK=rK,
                W0=W0(HH), Fs0=Fs0(HH))


# ---------------------------------------------------------------------------
# 局部五官
# ---------------------------------------------------------------------------
def _grid_sample(T, img, x, h):
    gx, gh, st = T["gx"], T["gh"], T["step"]
    return map_coordinates(img, [(x - gx[0]) / st, (h - gh[0]) / st], order=3, mode="nearest")


def _face_edits(T, P, C, Xg, Hg):
    """在正脸高度图的格点上算 Δz（模板坐标）。返回和 zg 同形状的数组。

    做法是“滑动”：每个格点 p 去取源位置 src(p) 的起伏，src 由一个光滑的位移场给出
    （高斯权重，没有窗口边）。横向位移场对 x 是奇函数 → 正中线上位移正好为 0，鼻梁不会被拉出折痕。
    第一版用“开窗剪下来贴到新位置”，窗口边在 Q 版眼睛下方留了一道横台阶（经验库 17a）。"""
    P0 = C["P0"]
    dz = np.zeros_like(Xg)
    G = lambda x, h, cx, ch, sx_, sh_: np.exp(-(((x - cx) / sx_) ** 2 + ((h - ch) / sh_) ** 2))
    # --- 眼窝：搬位置、缩放大小、改深度 ---
    ex0, eh0 = P0["eye_x"], P0["eye_h"]
    eht = float(C["Hm_inv"](P["eye_h"]))                   # 目标位置换算回模板坐标
    ext = P["eye_x"] / float(_interp(eht, C["rW"]))
    es = P["eye_size"] / P0["eye_size"]
    a = P["eye_d"] / P0["eye_d"]
    if abs(ext - ex0) > 1e-6 or abs(eht - eh0) > 1e-6 or abs(es - 1) > 1e-6 or abs(a - 1) > 1e-6:
        cx, ch = (ex0 + ext) / 2, (eh0 + eht) / 2            # 权重中心放在新旧位置中间，两头都≈1
        sgx, sgh = .085 * max(es, 1), .075 * max(es, 1)
        gR, gL = G(Xg, Hg, cx, ch, sgx, sgh), G(Xg, Hg, -cx, ch, sgx, sgh)
        # 右眼：src = c0 + (p − ct)/es，按权重和 p 混合
        sxR = ex0 + (Xg - ext) / es; sxL = -ex0 + (Xg + ext) / es
        sh_ = eh0 + (Hg - eht) / es
        sx = Xg + gR * (sxR - Xg) + gL * (sxL - Xg)
        sh = Hg + (gR + gL) * (sh_ - Hg)
        rel = T["rel_eye"]
        # 深度只缩放眼窝本身（比位移场窄的高斯，取在源位置）
        gd = G(np.abs(sx), sh, ex0, eh0, .065, .055)
        dz += _grid_sample(T, rel, sx, sh) * (1 + (a - 1) * gd) - rel
    # 嘴不在这里做：嘴缝里面的上下壁不在正脸高度图上，高度图编辑会把它们剪切成尖折（经验库 17c），改在 _mouth_warp 里直接搬几何
    return dz


def _mouth_warp(T, P, C, x, h, z):
    """嘴宽（嘴附近横向缩放）、嘴角上扬（嘴角附近上下挪）、嘴缝深（嘴缝附近沿深度缩放）。
    都是光滑的空间映射，连嘴缝里面的壁一起搬。"""
    P0 = C["P0"]; m0 = P0["mouth_h"]
    # 横向缩放倍数封顶：窄头 + 宽嘴时会到 1.74，嘴角被推进脸颊
    sm = float(np.clip(P["mouth_w"] / (P0["mouth_w"] * float(_interp(m0, C["rW"]))), .6, 1.5))
    dsm = P["smile"] - P0["smile"]
    dr = max(P["mouth_d"] / P0["mouth_d"], .35) if P0["mouth_d"] > 0 else 1.0
    if abs(sm - 1) < 1e-6 and abs(dsm) < 1e-7 and abs(dr - 1) < 1e-6:
        return x, h, z
    zf = _grid_sample(T, T["zg_s"], x, h)                   # 磨顺的脸面（嘴缝被填平的包络）
    front = _smoothstep((z - (zf - .14)) / .08)
    # 窗口大小固定（以前随嘴宽放大到 .148，等于把整个下半脸横向放大，再被 front 在脸侧截断 → 一道竖墙、下半脸成“盒子”，随机082）
    g = np.exp(-((x / .075) ** 2 + ((h - (m0 - .006)) / .032) ** 2)) * front
    if abs(dr - 1) > 1e-6:
        # 嘴缝深：比包络靠里的部分按比例往里/往外（软取正，包络外的唇不动）
        ws = np.exp(-((x / (.06 * sm)) ** 4 + ((h - m0) / .014) ** 2)) * front
        d = zf - z; dp = .003 * np.logaddexp(0, d / .003)
        z = z - (dr - 1) * dp * ws
    if abs(dsm) > 1e-7:
        h = h + dsm * np.minimum((x / (.06 * sm)) ** 2, 2.0) * g
    if abs(sm - 1) > 1e-6:
        x = x * (1 + (sm - 1) * g)
    return x, h, z


def _bump(V, cx, ch, cz, sx, sh, sz_):
    g = 0
    for sg in (1, -1):
        g = g + np.exp(-(((V[:, 0] - sg * cx) / sx) ** 2 + ((V[:, 1] - ch) / sh) ** 2 + ((V[:, 2] - cz) / sz_) ** 2))
    return g


def warp(V, N, P, T=None):
    """把模板顶点 V（法线 N）按参数 P 变形。返回新顶点。"""
    T = T or load_template()
    P = hc.clamp(P)
    C = _curves(P)
    P0 = C["P0"]
    V = V.copy()
    x, h, z = V[:, 0], V[:, 1], V[:, 2]
    # ---------- 1. 局部五官（模板坐标） ----------
    gx, gh = T["gx"], T["gh"]
    Xg, Hg = np.meshgrid(gx, gh, indexing="ij")
    dzg = _face_edits(T, P, C, Xg, Hg)
    # 注意：这里所有权重和推的方向都只用“空间位置”算，不用顶点法线。
    # 法线在嘴角、鼻翼、下巴底这些折处变化很急：沿法线推（凹处必自交）或按法线算权重都会折皱，
    # 200 随机样本 155 个有折皱；只用位置 → 整个变形是一个光滑的空间映射，梯度 <1 就不会折（经验库 17c）
    if np.abs(dzg).max() > 1e-7 and "face" not in OFF:
        zf = _grid_sample(T, T["zg"], x, h)
        nzf = _grid_sample(T, T["nz_g"], x, h)              # 正脸高度图本身的朝前程度（位置的函数）
        # z += f(x,h) 这种纯竖向剪切永远不会折叠；只要权重沿 z 不变就行。以前权重 exp(-((z−zf)/.03)²) 沿深度衰减很快，
        # 嘴角窝里前后几层被推得不一样 → 互相穿过（嘴角外折皱 569 处）。现在脸面往里 .05 内权重 = 1，再往里 .05 缓缓消失
        near = _smoothstep((z - (zf - .10)) / .05) * _smoothstep((nzf - .35) / .3)
        z = z + _grid_sample(T, dzg, x, h) * near
    if "mouth" not in OFF:
        x, h, z = _mouth_warp(T, P, C, x, h, z)
    # 鼓包：量 = 参数 − 老师的值（老师眉弓/颧骨为 0）；方向 = 从头的竖直中轴水平向外（大尺度上≈法线，且处处光滑）
    eht = float(C["Hm_inv"](P["eye_h"])); ext = P["eye_x"] / float(_interp(eht, C["rW"]))
    es = P["eye_size"]
    m0 = P0["mouth_h"]
    fz = _smoothstep((z - .10) / .14)
    Vc = np.c_[x, h, z]
    zc = NOSE_Z - .5 * P0["depth"]
    rad = np.c_[x, np.zeros_like(x), z - zc]
    rad /= np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-6)
    disp = np.zeros(len(V))
    if P["brow"] > 0:
        disp += P["brow"] * _bump(Vc, ext + .02, eht + .075 * es, .32, .11, .045, .15) * fz
    if P["cheekbone"] > 0:
        disp += P["cheekbone"] * _bump(Vc, ext + .085, eht - .07, .22, .05, .05, .08)
    if P["babyfat"] != P0["babyfat"]:
        disp += (P["babyfat"] - P0["babyfat"]) * _bump(Vc, .16, m0 + .055, .24, .095, .10, .11)
    if P["jaw_angle"] != P0["jaw_angle"]:
        disp -= (P["jaw_angle"] - P0["jaw_angle"]) * _bump(Vc, .26, .17, -.04, .09, .10, .14)
    if np.any(disp) and "bump" not in OFF:
        Vc = Vc + rad * disp[:, None]
    # 下颌底：下巴底厚、下颌底饱满，竖直往下推（旧算法里是后缘曲线 B 在下巴后 .035×cd、下颌底整体下坠 ju）。
    # 只推下颌以下（h 低）的部分：权重随高度往上消失
    cz0 = NOSE_Z - P0["chin_back"]
    dn = np.zeros(len(V))
    if P["chin_drop"] != P0["chin_drop"]:
        dn += .03 * (P["chin_drop"] - P0["chin_drop"]) * \
            np.exp(-((x / .07) ** 2 + ((h - .0) / .05) ** 2 + ((z - (cz0 - .1)) / .06) ** 2))   # 中心在下巴尖后面，尖本身基本不动
    if P["jaw_under"] != P0["jaw_under"]:
        dn += (P["jaw_under"] - P0["jaw_under"]) * \
            np.exp(-((x / .2) ** 2 + ((h - .05) / .08) ** 2 + ((z - (cz0 - .22)) / .16) ** 2))
    if np.any(dn) and "bump" not in OFF:
        Vc[:, 1] -= dn
    x, h, z = Vc[:, 0], Vc[:, 1], Vc[:, 2]
    # 鼻宽：鼻子附近横向缩放
    if abs(P["nose_w"] - P0["nose_w"]) > 1e-6 and "nosew" not in OFF:
        band = _smoothstep((h - (m0 + .03)) / .04) * _smoothstep((P0["nasion_h"] + .03 - h) / .04)
        Fs0h = _interp(h, C["Fs0"])
        front = _smoothstep((z - (Fs0h - .03)) / .03)
        x = x * (1 + (P["nose_w"] / P0["nose_w"] - 1) * np.exp(-(x / .045) ** 2) * band * front)
    # 前半截面：脸面圆度、下半脸 V 度（相对老师的值）
    W0h = _interp(h, C["W0"]); Fs0h = _interp(h, C["Fs0"])
    df0 = np.maximum(P0["face_depth"] * W0h, .02)
    e = z - Fs0h
    e_new = e
    # 脸面圆度：脸从中线往两侧往后转的快慢。只按横向位置 u=|x|/半宽 推前后：Δz = (1−k)·df0·ψ(u)，ψ=u²(1−u²/2)
    # （u=1 处斜率为 0，平顺接到侧面），再乘一个沿深度很缓的权重只作用在前半。
    # 教训（经验库 17c）：不能用“比设计前缘靠前/靠后”(e 的正负) 分段——e=0 那条线是设计曲线和真脸面随便的交线，
    # 任何在 e=0 处的折点都会把这条线刻出来（试过分段、tanh：人中两侧一圈水滴形竖墙，随机082）
    blend = _smoothstep((h - (P0["eye_h"] + .04)) / .32)
    wz = _smoothstep((e + 1.3 * df0) / df0) * _smoothstep(h / .1)      # 下巴尖附近半宽→0、u 不稳，淡出（下巴折皱 211 处）
    if abs(P["face_depth"] - P0["face_depth"]) > 1e-6 and "fd" not in OFF:
        k_fd = P["face_depth"] / P0["face_depth"]
        u = np.clip(np.abs(x) / np.maximum(W0h, 1e-3), 0, 1)
        e_new = e_new + (1 - k_fd) * (1 - blend) * df0 * u * u * (1 - .5 * u * u) * wz
    if abs(P["v_face"] - P0["v_face"]) > 1e-6 and "vface" not in OFF:
        # 下半脸 V 度：截面指数 p=2−v 的线性化。∂/∂p (1−u^p)^(1/p) 在 p=2 处 = −¼√w·ln w − u²·ln u /(2√w)，w=1−u²；
        # 再乘 (1−u²) 让它在侧面平顺归零（原式在 u→1 处斜率无穷大 → 刀刃棱）
        vprof = _smoothstep((.35 - h) / .2)
        u = np.clip(np.abs(x) / np.maximum(W0h, 1e-3), 0, .999)
        w = np.maximum(1 - u * u, 1e-6)
        dfdp = -.25 * np.sqrt(w) * np.log(w) - (u * u) * np.log(np.maximum(u, 1e-6)) / (2 * np.sqrt(w))
        e_new = e_new - (P["v_face"] - P0["v_face"]) * vprof * df0 * dfdp * w * wz
    # ---------- 2. 整体比例 ----------
    hn = _interp(h, C["Hm"])
    xn = x * _interp(h, C["rW"])
    sz = _interp(h, C["sz"]); rK = _interp(h, C["rK"]) if "keel" not in OFF else _interp(h, C["sz"])
    lat = np.exp(-(x / .08) ** 2)
    # 突出部分（脸面以前：鼻、人中、唇）按龙骨比例 rK，其余按 sz。以前在 e=0 两侧 .012 内切换斜率 →
    # e=0 的等值线成一道折线（随机082 人中周围一圈“水滴”轮廓）。改成双曲线光滑取正，过渡宽 .025
    kk = .025
    pos = .5 * (e_new + np.sqrt(e_new * e_new + kk * kk)) - .5 * kk
    # 前缘偏移 dF 只作用在前面，往后 .45 内逐渐消失；后脑只跟头深走。
    # 以前整个横截面一起平移：额头后缩 .05 时同高度的后脑也被拖 .05 → 头盖骨剪切成楔形（随机138/010/056）
    tF = _smoothstep(1 + e / .45)
    zn = Fs0h + _interp(h, C["dF"]) * tF + e_new * sz + (rK - sz) * lat * pos
    return np.c_[xn, hn, zn]


def _face_normals(V, F):
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-15)


def folds(V, lod, T=None):
    """真折皱：变形后相邻两面夹角 >90°（模板上 <60° 的边）。返回这些边对应的面对。"""
    T = T or load_template()
    n = _face_normals(V, T["F_" + lod]); aj = T["adj_" + lod]
    bad = ((n[aj[:, 0]] * n[aj[:, 1]]).sum(1) < 0) & T["ok_" + lod]
    return aj[bad]


# 试过“折皱修复”（折皱附近反复平均位移场）：在减面后的不规则网格上，平均位移 = 把顶点横着推向邻居重心，
# 细长三角形反而更容易翻，84 处 → 4051 处（经验库 17c）。已删除，改为从源头保证变形只依赖空间位置。


def generate(P, fine=False):
    """模板变形生成网格（单位 H，下巴尖在 h=0，鼻尖 z≈NOSE_Z）。fine=True 用 40 万面模板。"""
    T = load_template()
    lod = "hi" if fine else "lo"
    V = warp(T["V_" + lod], T["N_" + lod], P, T)
    lo, hi = V[:, 1].min(), V[:, 1].max()
    V[:, 1] = (V[:, 1] - lo) / (hi - lo)
    return trimesh.Trimesh(V, T["F_" + lod], process=False)

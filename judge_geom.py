# -*- coding: utf-8 -*-
"""几何裁判：用曲率找「拉扯感」——折痕、横向棱、凹坑、表面起伏。

思路：
  1. 每个顶点算有符号曲率（凸为正），再分两个尺度：
     细尺度 = 原始曲率，粗尺度 = 大范围平滑后的曲率。
     「细 − 粗」就是局部起伏：好的头雕只在五官处有，脸颊/额头/下颌应该是平顺的大曲面。
  2. 在不该有细节的区域（排除鼻子龙骨、嘴、眼窝中心）统计起伏和凹陷，
     并和老师的头（同分辨率重建）比较 → 得分。
  3. 列出最严重的几处，并给出区域名，方便映射到参数。
单位：网格按头高 H 归一（generate 的输出就是）。
"""
import os, json
import numpy as np
import scipy.sparse as sp
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
TEACHER_OBJ = r"D:/Desktop/head_practice/老师改的头.obj"
REF_CACHE = os.path.join(HERE, "judge_ref_teacher.json")


def _laplacian(m):
    n = len(m.vertices); e = m.edges_unique
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    return A, np.maximum(deg, 1)


def curvature(m, r_fine=.02, r_coarse=.08):
    """返回 (细尺度曲率, 粗尺度曲率)，单位约 1/H，凸为正。
    平滑范围按真实距离（头高的比例）换算迭代次数，和网格疏密无关。"""
    A, deg = _laplacian(m)
    V = m.vertices; N = m.vertex_normals
    L = (A @ V) / deg[:, None] - V
    el = m.edges_unique_length.mean()
    k = -(L * N).sum(1) * 4 / el ** 2          # 球面上 ≈ 2/R
    k = np.clip(k, -200, 200)
    it = lambda r: max(1, int(round(2 * (r / el) ** 2)))   # 半自半邻扩散：每次方差约 el²/2
    fine = k.copy()
    for _ in range(it(r_fine)):
        fine = (A @ fine) / deg * .5 + fine * .5
    coarse = fine.copy()
    for _ in range(it(r_coarse) - it(r_fine)):
        coarse = (A @ coarse) / deg * .5 + coarse * .5
    return fine, coarse


def region_of(x, h, z):
    """把位置翻成区域名（x 左右、h 高度、z 前后，单位 H）"""
    ax = abs(x)
    if z < -.05:
        return "后脑" if h > .3 else "下颌底/后颈"
    if h > .62: return "头顶/前额上部"
    if h > .45: return "额头"
    if h > .30: return "眼窝/鼻梁" if ax < .22 else "太阳穴/眼角外"
    if h > .16: return "脸颊" if ax > .07 else "鼻子/人中"
    if h > .06: return "下颌/嘴角外" if ax > .07 else "嘴/下唇"
    return "下巴"


def feature_mask(m, P=None):
    """有意的五官区域（这些地方允许有细节）"""
    V = m.vertices; x, h, z = V[:, 0], V[:, 1], V[:, 2]
    P = P or {}
    nas = P.get("nasion_h", .36); mouth = P.get("mouth_h", .133); eye_h = P.get("eye_h", .38); ex = P.get("eye_x", .13)
    front = z > .12
    keel = front & (np.abs(x) < .05) & (h < nas + .03)                   # 鼻子—人中—嘴—下巴中线
    mouth_zone = front & (np.abs(x) < P.get("mouth_w", .06) * 1.4) & (h > mouth - .05) & (h < mouth + .03)   # 含下唇、颏唇沟、嘴角窝
    eyes = front & (np.abs(np.abs(x) - ex) < .07) & (np.abs(h - eye_h) < .05)
    return keel | mouth_zone | eyes


def analyze(m, P=None, ref=None, top=6):
    fine, coarse = curvature(m)
    V = m.vertices; x, h, z = V[:, 0], V[:, 1], V[:, 2]
    feat = feature_mask(m, P)
    area = np.zeros(len(V)); np.add.at(area, m.faces.ravel(), np.repeat(m.area_faces / 3, 3))
    plain = ~feat & (h > .02) & (h < .98)
    ripple = np.abs(fine - coarse)                                         # 局部起伏
    dent = np.clip(-fine, 0, None)                                         # 凹陷（负曲率）
    W = area[plain].sum()
    res = {
        "起伏": float((ripple[plain] * area[plain]).sum() / W),
        "凹陷": float((dent[plain] * area[plain]).sum() / W),
        "凹陷面积比": float(area[plain & (fine < -1.0)].sum() / W),
        "最大起伏": float(np.percentile(ripple[plain], 99.5)),
    }
    # 正脸区（前半、眼睛以下）单独统计——拉扯感主要在这里
    face = plain & (z > .05) & (h < .5)
    Wf = area[face].sum()
    res["脸部起伏"] = float((ripple[face] * area[face]).sum() / Wf)
    res["脸部凹陷"] = float((dent[face] * area[face]).sum() / Wf)
    # 热点
    bad = ripple + dent * .7
    bad[~plain] = 0
    idx = np.argsort(-bad)
    hot, used = [], []
    for i in idx:
        if len(hot) >= top or bad[i] <= 0: break
        p = V[i]
        if any(np.linalg.norm(p - q) < .08 for q in used): continue
        used.append(p)
        hot.append({"区域": region_of(*p), "位置": [round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)],
                    "类型": "凹陷" if fine[i] < -1 else "棱/起伏", "强度": round(float(bad[i]), 2)})
    res["热点"] = hot
    if ref:
        # 和老师的头比：比值 1 = 和老师一样顺，越大越差
        res["相对老师"] = {k: round(res[k] / max(ref[k], 1e-6), 2) for k in ["起伏", "凹陷", "脸部起伏", "脸部凹陷"]}
        r = res["相对老师"]
        worst = max(r["脸部起伏"], r["脸部凹陷"] * .8, r["起伏"] * .6, r["凹陷"] * .5)
        res["几何分"] = round(float(np.clip(10 - 3.0 * max(0, worst - 1), 0, 10)), 2)
    res["_fine"] = fine; res["_coarse"] = coarse; res["_feat"] = feat
    return res


def region_stats(m, res, step=2):
    """每个区域（排除五官区）的平均起伏、平均凹陷"""
    V = m.vertices[::step]; fine = res["_fine"][::step]; coarse = res["_coarse"][::step]; feat = res["_feat"][::step]
    rip = np.abs(fine - coarse); dent = np.clip(-fine, 0, None)
    names = np.array([region_of(*p) for p in V])
    out = {}
    for nm in np.unique(names):
        k = (names == nm) & ~feat
        if k.sum() > 30:
            out[nm] = [float(rip[k].mean()), float(dent[k].mean())]
    return out


REGION_CACHE = os.path.join(HERE, "judge_ref_teacher_regions.json")


def teacher_regions():
    if os.path.exists(REGION_CACHE):
        return json.load(open(REGION_CACHE, encoding="utf8"))
    T = trimesh.load(TEACHER_OBJ, process=False)
    V = (T.vertices - [0, T.vertices[:, 1].min(), 0]) / np.ptp(T.vertices[:, 1])
    m = trimesh.Trimesh(V, T.faces, process=False)
    reg = region_stats(m, analyze(m), step=8)
    json.dump(reg, open(REGION_CACHE, "w", encoding="utf8"), ensure_ascii=False, indent=1)
    return reg


def teacher_reference(vs=.006, force=False):
    """老师的头按同样的体素分辨率重建，算参考统计（缓存）"""
    if os.path.exists(REF_CACHE) and not force:
        return json.load(open(REF_CACHE, encoding="utf8"))
    T = trimesh.load(TEACHER_OBJ, process=False)
    V = (T.vertices - [0, T.vertices[:, 1].min(), 0]) / np.ptp(T.vertices[:, 1])
    m = trimesh.Trimesh(V, T.faces, process=False)          # 直接用原网格（曲率按距离平滑，与密度无关）
    r = analyze(m)
    ref = {k: r[k] for k in ["起伏", "凹陷", "凹陷面积比", "最大起伏", "脸部起伏", "脸部凹陷"]}
    json.dump(ref, open(REF_CACHE, "w", encoding="utf8"), ensure_ascii=False, indent=1)
    return ref


def heat_render(m, res, views=((0, 0), (90, 0), (35, 8), (0, -55)), W=360):
    """把起伏/凹陷画成颜色：红=棱/起伏，蓝=凹陷，灰=正常，五官区淡绿"""
    from headgen_render import render
    fine, coarse, feat = res["_fine"], res["_coarse"], res["_feat"]
    rip = np.abs(fine - coarse); dent = np.clip(-fine, 0, None)
    c = np.full((len(fine), 3), [215., 205, 198])
    t1 = np.clip(rip / 6, 0, 1)[:, None]; t2 = np.clip(dent / 6, 0, 1)[:, None]
    c = c * (1 - t1) + np.array([230, 40, 30]) * t1
    c = c * (1 - t2) + np.array([40, 80, 230]) * t2
    c[feat] = c[feat] * .6 + np.array([150, 210, 150]) * .4
    out = []
    for yaw, pitch in views:
        out.append(_render_colored(m, c, yaw, pitch, W))
    return np.concatenate(out, 1)


def _render_colored(m, colors, yaw, pitch, W):
    from headgen_render import _rot
    V = m.vertices; F = m.faces
    center = np.array([0, .5, -.07]); scale = 1.1
    R = _rot(yaw, pitch); Vr = (V - center) @ R.T; N = m.vertex_normals @ R.T
    px = (Vr[:, 0] / scale + .5) * W; py = (.5 - Vr[:, 1] / scale) * W
    L = np.array([-.4, .5, .75]); L /= np.linalg.norm(L)
    ws = np.array([[1 / 3, 1 / 3, 1 / 3], [.6, .2, .2], [.2, .6, .2], [.2, .2, .6]])
    X = (px[F] @ ws.T).ravel().astype(int); Y = (py[F] @ ws.T).ravel().astype(int); Z = (Vr[F, 2] @ ws.T).ravel()
    Nn = np.einsum("tkc,sk->tsc", N[F], ws).reshape(-1, 3); C = np.einsum("tkc,sk->tsc", colors[F], ws).reshape(-1, 3)
    ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < W)
    idx = (Y * W + X)[ok]; o = np.argsort(Z[ok]); idx = idx[o]; Nn = Nn[ok][o]; C = C[ok][o]
    sh = np.clip((Nn / np.linalg.norm(Nn, axis=1, keepdims=True)) @ L, 0, 1) * .7 + .3
    img = np.full((W * W, 3), 240.); img[idx] = C * sh[:, None]
    return img.reshape(W, W, 3).astype(np.uint8)


if __name__ == "__main__":
    import sys, time
    import headgen_core as hc
    from PIL import Image
    ref = teacher_reference()
    print("老师参考：", ref)
    age = sys.argv[1] if len(sys.argv) > 1 else "Q版/幼儿"; style = sys.argv[2] if len(sys.argv) > 2 else "圆脸可爱"
    P = hc.make_preset(age, style)
    t = time.time(); m = hc.generate(P, vs=.006, smooth=6); r = analyze(m, P, ref)
    print(f"{age}·{style}  用时 {time.time()-t:.1f}s")
    print({k: v for k, v in r.items() if not k.startswith("_")})
    Image.fromarray(heat_render(m, r)).save(os.path.join(HERE, "_geom_heat.png"))

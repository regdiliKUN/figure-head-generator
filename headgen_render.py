# -*- coding: utf-8 -*-
"""纯 numpy 的软件渲染（z-buffer，按三角形大小自适应采样，不需要显卡/OpenGL）"""
import numpy as np


def _rot(yaw, pitch=0):
    a, b = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return Rx @ Ry


def render(m, yaw=0, pitch=0, W=600, center=None, scale=None, color=None,
           base=(220, 205, 195), bg=235):
    """m: trimesh；返回 HxWx3 uint8。center/scale 不给时自动取包围盒。"""
    V = np.asarray(m.vertices, float); F = np.asarray(m.faces)
    if center is None:
        center = (V.max(0) + V.min(0)) / 2
    if scale is None:
        scale = np.ptp(V, 0).max() * 1.08
    R = _rot(yaw, pitch)
    Vr = (V - center) @ R.T
    N = np.asarray(m.vertex_normals, float) @ R.T
    px = (Vr[:, 0] / scale + .5) * W
    py = (.5 - Vr[:, 1] / scale) * W
    L = np.array([-.4, .5, .75]); L /= np.linalg.norm(L)
    img = np.full((W * W, 3), float(bg))
    e = np.maximum.reduce([np.hypot(px[F[:, i]] - px[F[:, j]], py[F[:, i]] - py[F[:, j]])
                           for i, j in [(0, 1), (1, 2), (2, 0)]])
    ns = np.clip(np.ceil(e / .8), 1, 40).astype(int)
    XS, YS, ZS, NS = [], [], [], []
    for n in np.unique(ns):
        sel = F[ns == n]
        if n == 1:
            ws = np.array([[1 / 3, 1 / 3, 1 / 3]])
        else:
            ii, jj = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
            ok = ii + jj <= n
            a_ = ii[ok] / n; b_ = jj[ok] / n
            ws = np.stack([a_, b_, 1 - a_ - b_], 1)
        XS.append((px[sel] @ ws.T).ravel()); YS.append((py[sel] @ ws.T).ravel())
        ZS.append((Vr[sel, 2] @ ws.T).ravel())
        NS.append(np.einsum("tkc,sk->tsc", N[sel], ws).reshape(-1, 3))
    xi = np.concatenate(XS).astype(np.int32); yi = np.concatenate(YS).astype(np.int32)
    zz = np.concatenate(ZS); nn = np.concatenate(NS)
    ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < W)
    idx = (yi * W + xi)[ok]; zz = zz[ok]; nn = nn[ok]
    o = np.argsort(zz, kind="stable")          # 远→近，后写覆盖前写
    idx, nn = idx[o], nn[o]
    # 每个像素只保留最近的一个采样
    rev = idx[::-1]; _, first = np.unique(rev, return_index=True)
    keep = len(idx) - 1 - first
    idx, nn = idx[keep], nn[keep]
    nn = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
    sh = np.clip(nn @ L, 0, 1) * .72 + .28
    H_ = (L + [0, 0, 1]); H_ /= np.linalg.norm(H_)
    spec = np.clip(nn @ H_, 0, 1) ** 30 * 25
    img[idx] = np.clip(np.outer(sh, base) + spec[:, None], 0, 255)
    return img.reshape(W, W, 3).astype(np.uint8)


def render_many(m, views, W, center=None, scale=None):
    """多视角并行渲染（线程，numpy 大部分运算会释放 GIL）"""
    from concurrent.futures import ThreadPoolExecutor
    V = np.asarray(m.vertices)
    if center is None: center = (V.max(0) + V.min(0)) / 2
    if scale is None: scale = np.ptp(V, 0).max() * 1.08
    m.vertex_normals  # 先在主线程算好缓存
    with ThreadPoolExecutor(len(views)) as ex:
        return list(ex.map(lambda v: render(m, v[0], v[1], W, center, scale), views))


def render_sheet(m, W=420, views=((0, 0), (90, 0), (40, 8), (0, -60))):
    return np.concatenate(render_many(m, views, W), 1)

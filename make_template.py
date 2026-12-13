# -*- coding: utf-8 -*-
"""把老师改的头做成生成器的模板（一次性，结果 template_teacher.npz 跟程序一起打包）。

内容：
  V_hi/F_hi   导出用（约 40 万面）
  V_lo/F_lo   预览用（约 8 万面）
  zg          正脸高度图（每个 x,h 格子里脸最前面的 z），局部五官编辑用
  gx/gh       高度图的格点坐标
坐标：单位 H（下巴尖 h=0、头顶 h=1），x 左右居中，鼻尖 z = NOSE_Z。
用法：python make_template.py [老师的头.obj]
"""
import sys, time
import numpy as np
import trimesh
import fast_simplification
from scipy import ndimage
from scipy.interpolate import griddata

SRC = sys.argv[1] if len(sys.argv) > 1 else r"D:/Desktop/head_practice/老师改的头.obj"
NOSE_Z = 0.386


def normalize(V):
    bot, top = V[:, 1].min(), V[:, 1].max(); H = top - bot
    Vn = np.empty_like(V)
    Vn[:, 0] = (V[:, 0] - (V[:, 0].max() + V[:, 0].min()) / 2) / H
    Vn[:, 1] = (V[:, 1] - bot) / H
    Vn[:, 2] = (V[:, 2] - V[:, 2].max()) / H + NOSE_Z
    return Vn


def symmetrize(m):
    """左右镜像平均（老师的头本来就几乎对称；对称能让左右两边的五官编辑结果完全一致）"""
    V = m.vertices.copy()
    M = V * [-1, 1, 1]
    from scipy.spatial import cKDTree
    d, i = cKDTree(V).query(M)
    # 只平均精确的镜像点对：老师的头 99% 顶点拓扑对称，剩下 1% 的最近点不是对应点（差到 .0016），
    # 硬平均会把顶点横着拽，表面出一个个小坑（第一版预览图上的黑点）
    ok = d < 1e-5
    V2 = V.copy(); V2[ok] = (V[ok] + M[i[ok]]) / 2
    return V2, ok.mean()


def decimate(V, F, faces):
    red = 1 - faces / len(F)
    v, f = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_reduction=red, agg=3)
    m = trimesh.Trimesh(v, f, process=True)
    # 减面偶尔留下尖刺/折角（相邻面夹角 >25°，老师原件只有 2 处）：只把这些顶点和一圈邻居往邻居平均处拉，别处不动
    for _ in range(6):
        ang = np.degrees(m.face_adjacency_angles)
        bad_f = np.unique(m.face_adjacency[ang > 25])
        if len(bad_f) == 0:
            break
        bad_v = np.unique(m.faces[bad_f])
        ring = np.unique(np.concatenate([m.vertex_neighbors[i] for i in bad_v] + [bad_v]))
        Vn = m.vertices.copy()
        for i in ring:
            Vn[i] = .5 * Vn[i] + .5 * m.vertices[m.vertex_neighbors[i]].mean(0)
        m.vertices = Vn
    return m


def front_grid(V, N, step=.003):
    gx = np.arange(-.40, .40 + 1e-9, step)
    gh = np.arange(-.02, .90 + 1e-9, step)
    front = (N[:, 2] > .05) & (V[:, 2] > -.05)
    v = V[front]
    ix = np.round((v[:, 0] - gx[0]) / step).astype(int)
    ih = np.round((v[:, 1] - gh[0]) / step).astype(int)
    ok = (ix >= 0) & (ix < len(gx)) & (ih >= 0) & (ih < len(gh))
    zg = np.full((len(gx), len(gh)), -np.inf)
    np.maximum.at(zg, (ix[ok], ih[ok]), v[ok, 2])
    have = np.isfinite(zg)
    X, Hh = np.meshgrid(gx, gh, indexing="ij")
    # 分格取最大值有 ±.002 的格子噪声（第一版：嘴缝层里一圈圈波纹，放大后成了表面黑点）。
    # 改成：只留“最前面那层”的顶点（比所在格最大值靠后不超过 .006，去掉鼻底、下巴底这些被挡住的点），
    # 直接对顶点做三角剖分线性插值 = 网格表面本身
    keep = v[ok, 2] > zg[ix[ok], ih[ok]] - .006
    vv = v[ok][keep & (N[front][ok][:, 2] > .2)]
    zf = griddata((vv[:, 0], vv[:, 1]), vv[:, 2], (X, Hh), method="linear")
    zn = griddata((X[have], Hh[have]), zg[have], (X, Hh), method="nearest")
    zf = np.where(np.isfinite(zf), zf, zn)        # 轮廓外面补出来的值不会被用到：编辑权重在那里是 0
    return gx, gh, zf.astype(np.float32), have


if __name__ == "__main__":
    t = time.time()
    m = trimesh.load(SRC, process=False)
    print("读入", m.vertices.shape, "封闭", m.is_watertight, f"{time.time()-t:.1f}s")
    m.vertices = normalize(m.vertices)
    V2, frac = symmetrize(m); m.vertices = V2
    print(f"对称化：{frac:.1%} 顶点找到镜像点")
    hi = decimate(m.vertices, m.faces, 400_000)
    lo = decimate(m.vertices, m.faces, 80_000)
    for nm, mm in (("导出", hi), ("预览", lo)):
        print(nm, len(mm.faces), "面 封闭", mm.is_watertight, "体积", round(mm.volume, 4))
    gx, gh, zg, have = front_grid(m.vertices, m.vertex_normals)
    np.savez_compressed("template_teacher.npz",
                        V_hi=hi.vertices.astype(np.float32), F_hi=hi.faces.astype(np.int32),
                        V_lo=lo.vertices.astype(np.float32), F_lo=lo.faces.astype(np.int32),
                        gx=gx.astype(np.float32), gh=gh.astype(np.float32), zg=zg)
    print("已保存 template_teacher.npz", f"{time.time()-t:.1f}s")

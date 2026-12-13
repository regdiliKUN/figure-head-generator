# -*- coding: utf-8 -*-
"""生成程序图标 icon.ico（16～256 多尺寸）+ 预览 PNG。
设计：深色圆角方块 + 背后一圈柔光 + 陶土质感的二次元头雕四分之三侧面（主光 + 冷色轮廓光）。
16/32 像素单独构图：头放大、去掉柔光，保证任务栏上能认出侧脸轮廓。
用法：python make_icon.py [输出目录=当前目录]"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import headgen_core as hc
from headgen_render import _rot

HERE = os.path.dirname(os.path.abspath(__file__))


def shade(m, yaw, pitch, W, center, scale):
    """返回 RGBA（头雕本体，背景透明）"""
    V = np.asarray(m.vertices, float); F = np.asarray(m.faces)
    R = _rot(yaw, pitch); Vr = (V - center) @ R.T; N = np.asarray(m.vertex_normals, float) @ R.T
    px = (Vr[:, 0] / scale + .5) * W; py = (.5 - Vr[:, 1] / scale) * W
    e = np.maximum.reduce([np.hypot(px[F[:, i]] - px[F[:, j]], py[F[:, i]] - py[F[:, j]]) for i, j in [(0, 1), (1, 2), (2, 0)]])
    ns = np.clip(np.ceil(e / .7), 1, 40).astype(int)
    XS, YS, ZS, NS = [], [], [], []
    for n in np.unique(ns):
        sel = F[ns == n]
        if n == 1:
            ws = np.array([[1 / 3, 1 / 3, 1 / 3]])
        else:
            ii, jj = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij"); ok = ii + jj <= n
            ws = np.stack([ii[ok] / n, jj[ok] / n, 1 - ii[ok] / n - jj[ok] / n], 1)
        XS.append((px[sel] @ ws.T).ravel()); YS.append((py[sel] @ ws.T).ravel()); ZS.append((Vr[sel, 2] @ ws.T).ravel())
        NS.append(np.einsum("tkc,sk->tsc", N[sel], ws).reshape(-1, 3))
    xi = np.concatenate(XS).astype(np.int32); yi = np.concatenate(YS).astype(np.int32)
    zz = np.concatenate(ZS); nn = np.concatenate(NS)
    ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < W)
    idx = (yi * W + xi)[ok]; zz = zz[ok]; nn = nn[ok]
    o = np.argsort(zz, kind="stable"); idx, nn = idx[o], nn[o]
    rev = idx[::-1]; _, first = np.unique(rev, return_index=True); keep = len(idx) - 1 - first
    idx, nn = idx[keep], nn[keep]
    nn = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
    key = np.array([-.55, .6, .6]); key /= np.linalg.norm(key)
    rim = np.array([.85, .25, -.45]); rim /= np.linalg.norm(rim)
    fill = np.array([.5, -.3, .8]); fill /= np.linalg.norm(fill)
    clay = np.array([238, 226, 212.])
    d = np.clip(nn @ key, 0, 1)
    wrap = np.clip((nn @ key + .35) / 1.35, 0, 1)                          # 包裹光：暗面不死黑
    col = clay * (.30 + .55 * wrap ** 1.3 + .12 * np.clip(nn @ fill, 0, 1))[:, None]
    col = col * np.array([1.0, .97, .95]) + np.array([-6, -2, 10]) * (1 - wrap)[:, None]   # 暗面偏冷
    fres = (1 - np.clip(nn[:, 2], 0, 1)) ** 2.5
    col += np.array([120, 200, 255.]) * (np.clip(nn @ rim, 0, 1) ** 1.5 * .55 + fres * .18)[:, None]   # 冷色轮廓光
    Hh = key + [0, 0, 1]; Hh /= np.linalg.norm(Hh)
    col += (np.clip(nn @ Hh, 0, 1) ** 40 * 40)[:, None]
    img = np.zeros((W * W, 4)); img[idx, :3] = np.clip(col, 0, 255); img[idx, 3] = 255
    return Image.fromarray(img.reshape(W, W, 4).astype(np.uint8))


def background(S, glow=True):
    """深色圆角方块，左上 → 右下渐变；背后一圈柔光"""
    y, x = np.mgrid[0:S, 0:S] / S
    t = np.clip((x + y) / 2, 0, 1)[..., None]
    c0, c1 = np.array([38, 52, 92.]), np.array([22, 26, 48.])
    img = c0 * (1 - t) + c1 * t
    if glow:
        r = np.hypot(x - .56, y - .46)
        g = np.exp(-(r / .30) ** 2)[..., None]
        img = img + np.array([90, 150, 210.]) * g * .55
    rgba = np.concatenate([np.clip(img, 0, 255), np.full((S, S, 1), 255.)], -1).astype(np.uint8)
    im = Image.fromarray(rgba)
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=int(S * .22), fill=255)
    im.putalpha(mask)
    return im


def profile_curve(alpha, big, P, center, scale, off, dy=0.0):
    """沿脸部侧面轮廓（遮罩最左边）往外偏一点，得到参数曲线和控制点（纯侧面 yaw=-90 时）"""
    A = np.array(alpha) > 128
    row_of = lambda h: int(round((.5 - (h - center[1]) / scale) * big + dy))   # dy：头像整体下移的像素
    pts = []
    for h in np.linspace(.01, .70, 140):
        y = row_of(h)
        if 0 <= y < big and A[y].any():
            pts.append((np.argmax(A[y]) - off, y))
    pts = np.array(pts, float)
    from scipy.ndimage import gaussian_filter1d
    pts[:, 0] = gaussian_filter1d(pts[:, 0], 2.5, mode="nearest")
    ctrl = []
    for h in [.02, P["mouth_h"], P["nose_h"] + .014, P["nasion_h"], .56]:
        y = row_of(h); i = np.argmin(np.abs(pts[:, 1] - y)); ctrl.append(tuple(pts[i]))
    return pts, ctrl


def compose(head_mesh, S, head_frac, yaw=-90, pitch=0, glow=True, ss=2, P=None, shift=(.07, .03), curve=True, dots=True, line_px=0):
    big = S * ss
    V = head_mesh.vertices; center = (V.max(0) + V.min(0)) / 2 + [0, -.01, 0]
    head = shade(head_mesh, yaw, pitch, big, center, 1.0 / head_frac)
    head = head.transform((big, big), Image.AFFINE, (1, 0, -big * shift[0], 0, 1, -big * shift[1]))
    bg = background(big, glow)
    # 投影：头的遮罩往右下挪一点、模糊
    a = head.split()[3]
    sh = Image.new("RGBA", (big, big), (0, 0, 0, 0)); sh.putalpha(a.point(lambda v: int(v * .45)))
    sh = sh.transform((big, big), Image.AFFINE, (1, 0, -big * .02, 0, 1, -big * .035)).filter(ImageFilter.GaussianBlur(big * .025))
    out = Image.alpha_composite(bg, sh)
    out = Image.alpha_composite(out, head)
    if curve and P is not None:
        pts, ctrl = profile_curve(head.split()[3], big, P, center, 1.0 / head_frac, big * .028, dy=big * shift[1])
        lay = Image.new("RGBA", (big, big), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
        lw = max(1, int(big * .012), int(line_px * ss))       # line_px：小尺寸按最终像素给线宽，否则缩小后看不见
        glowl = Image.new("RGBA", (big, big), (0, 0, 0, 0))
        ImageDraw.Draw(glowl).line([tuple(p) for p in pts], fill=(90, 200, 255, 160), width=lw * 3, joint="curve")
        glowl = glowl.filter(ImageFilter.GaussianBlur(lw * 1.5))
        d.line([tuple(p) for p in pts], fill=(140, 225, 255, 255), width=lw, joint="curve")
        if dots:
            r = big * .021
            for x, y in ctrl:
                d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 196, 92, 255), outline=(30, 34, 60, 255), width=max(1, int(r * .35)))
        out = Image.alpha_composite(Image.alpha_composite(out, glowl), lay)
    # 头不能盖出圆角方块：用背景遮罩裁一下
    out.putalpha(Image.fromarray(np.minimum(np.array(out.split()[3]), np.array(bg.split()[3]))))
    return out.resize((S, S), Image.LANCZOS)


def main(outdir):
    P = hc.make_preset()
    m = hc.generate(P, vs=.003, smooth=12)
    m.vertex_normals
    master = compose(m, 256, .64, P=P, ss=4)
    small = {16: compose(m, 16, .86, glow=False, ss=16, P=P, dots=False, shift=(.03, .01), line_px=1.4),
             32: compose(m, 32, .80, glow=False, ss=8, P=P, dots=False, shift=(.04, .015), line_px=2),
             48: compose(m, 48, .76, ss=6, P=P, shift=(.05, .02), line_px=2)}
    sizes = [16, 32, 48, 64, 128, 256]
    frames = [small.get(s) or master.resize((s, s), Image.LANCZOS) for s in sizes]
    big = compose(m, 1024, .64, P=P)
    big.save(os.path.join(outdir, "icon_预览.png"))
    frames[-1].save(os.path.join(outdir, "icon.ico"), format="ICO", sizes=[(s, s) for s in sizes], append_images=frames[:-1])
    # 各尺寸并排预览（深/浅两种任务栏背景）
    row = []
    for bgc in [(32, 32, 32, 255), (243, 243, 243, 255)]:
        canvas = Image.new("RGBA", (sum(sizes) + 20 * len(sizes) + 20, 300), bgc); x = 20
        for f in frames:
            canvas.alpha_composite(f, (x, 150 - f.size[1] // 2)); x += f.size[0] + 20
        row.append(canvas)
    sheet = Image.new("RGBA", (row[0].size[0], 600)); sheet.paste(row[0], (0, 0)); sheet.paste(row[1], (0, 300))
    sheet.save(os.path.join(outdir, "icon_各尺寸.png"))
    print("ok")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE)

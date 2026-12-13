# -*- coding: utf-8 -*-
"""部位特写是非题视觉裁判：一次只看一个部位、只问一个具体问题，附老师同部位特写当参照。

为什么不用整头四视图（judge_vlm.py）：整头一张图约 360 像素宽，嘴、鼻尖只占几十像素，
这几轮修的毛病（嘴上方多一条线、鼻尖下的腰、下巴转角棱）在这个尺寸下看不出来；
打总分、二选一又会被位置偏好和“必须挑出问题”的提示词带偏（经验库 16、16b）。

校准结论（qwen3.8:27b，经验库 16d/16e）——每个部位该用哪种图：
  脸颊横纹  掠射光（默认 views）     6/6 检出、0 误报，比横线检测器还灵敏 → 可以当检查员
  下巴转角棱 mode="曲率色"            5/7 检出、0 误报（普通明暗图只有 1/7）→ 可以用，漏检的是边界样本
  鼻尖的腰  mode="斑马纹"            约 3/4 检出，但成年女性等鼻底本来就有转折的预设会误报 → 只做提示，不做判决
  嘴的双线  所有方式都认不出（0/4）  → 不要用它查嘴，靠残差剖面和特写
用法（程序里）：
    import judge_parts as jp
    r = jp.ask_part("嘴", mesh, P)          → {"有": True/False, "把握": 1-3, "位置": "..."}
    jp.part_image("嘴", mesh, P)            → 特写图（PIL）
"""
import io, json, time
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

import headgen_core as hc
import headgen_render as hr
import judge_vlm as jv

FONT = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
W = 320

_TEACHER = None


def teacher():
    """老师的头，对齐到生成器的坐标（鼻尖 z = NOSE_Z，下巴 h=0，头高 1）"""
    global _TEACHER
    if _TEACHER is None:
        T = trimesh.load(r"D:/Desktop/head_practice/老师改的头.obj", process=False)
        V = (T.vertices - [0, T.vertices[:, 1].min(), 0]) / np.ptp(T.vertices[:, 1])
        V[:, 2] += hc.NOSE_Z - V[:, 2].max()
        _TEACHER = trimesh.Trimesh(V, T.faces, process=False)
    return _TEACHER


TEACHER_P = dict(hc.DEFAULTS)


def _graze(m, yaw, center, scale):
    """掠射光：光从上方斜照，横向起伏被放大成明暗条（诊断脚本/掠射光特写.py 同款）"""
    V = m.vertices; F_ = m.faces; R = hr._rot(yaw, 0); Vr = (V - center) @ R.T; N = m.vertex_normals @ R.T
    px = (Vr[:, 0] / scale + .5) * W; py = (.5 - Vr[:, 1] / scale) * W
    L = np.array([0, .95, .3]); L /= np.linalg.norm(L)
    ws = np.array([[1 / 3, 1 / 3, 1 / 3], [.6, .2, .2], [.2, .6, .2], [.2, .2, .6]])
    X = (px[F_] @ ws.T).ravel().astype(int); Y = (py[F_] @ ws.T).ravel().astype(int); Z = (Vr[F_, 2] @ ws.T).ravel()
    Nn = np.einsum("tkc,sk->tsc", N[F_], ws).reshape(-1, 3); ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < W)
    idx = (Y * W + X)[ok]; o = np.argsort(Z[ok]); idx = idx[o]; Nn = Nn[ok][o]
    sh = np.clip((Nn / np.linalg.norm(Nn, axis=1, keepdims=True)) @ L, 0, 1) ** 1.5
    img = np.full(W * W, 40.); img[idx] = 30 + 225 * sh
    return np.stack([img.reshape(W, W)] * 3, -1).astype(np.uint8)


def _raster(m, yaw, pitch, center, scale, scalar=None):
    """软件光栅化：返回 (像素下标, 像素法向(相机坐标), 像素标量)，每个像素只留最近的采样（同 headgen_render 的自适应采样）"""
    V = np.asarray(m.vertices, float); F = np.asarray(m.faces)
    R = hr._rot(yaw, pitch); Vr = (V - center) @ R.T; N = np.asarray(m.vertex_normals, float) @ R.T
    S = np.zeros(len(V)) if scalar is None else np.asarray(scalar, float)
    px = (Vr[:, 0] / scale + .5) * W; py = (.5 - Vr[:, 1] / scale) * W
    e = np.maximum.reduce([np.hypot(px[F[:, i]] - px[F[:, j]], py[F[:, i]] - py[F[:, j]]) for i, j in [(0, 1), (1, 2), (2, 0)]])
    ns = np.clip(np.ceil(e / .8), 1, 40).astype(int)
    XS, YS, ZS, NS, SS = [], [], [], [], []
    for n in np.unique(ns):
        sel = F[ns == n]
        if n == 1:
            ws = np.array([[1 / 3, 1 / 3, 1 / 3]])
        else:
            ii, jj = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij"); ok = ii + jj <= n
            ws = np.stack([ii[ok] / n, jj[ok] / n, 1 - ii[ok] / n - jj[ok] / n], 1)
        XS.append((px[sel] @ ws.T).ravel()); YS.append((py[sel] @ ws.T).ravel()); ZS.append((Vr[sel, 2] @ ws.T).ravel())
        NS.append(np.einsum("tkc,sk->tsc", N[sel], ws).reshape(-1, 3)); SS.append((S[sel] @ ws.T).ravel())
    xi = np.concatenate(XS).astype(np.int32); yi = np.concatenate(YS).astype(np.int32)
    zz = np.concatenate(ZS); nn = np.concatenate(NS); ss = np.concatenate(SS)
    ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < W)
    idx = (yi * W + xi)[ok]; zz, nn, ss = zz[ok], nn[ok], ss[ok]
    o = np.argsort(zz, kind="stable"); idx, nn, ss = idx[o], nn[o], ss[o]
    rev = idx[::-1]; _, first = np.unique(rev, return_index=True); keep = len(idx) - 1 - first
    nn = nn[keep]; nn = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
    return idx[keep], nn, ss[keep]


def zebra(m, yaw, pitch, center, scale, vertical=True, k=8):
    """斑马纹：一排平行灯条的反射。曲面曲率不连续（折点、台阶、刻痕）处条纹会折断/急拐。
    vertical=True：竖条纹（看横向的线、棱）；False：横条纹（看沿高度方向的轮廓变化）"""
    idx, nn, _ = _raster(m, yaw, pitch, center, scale)
    v = np.array([0, 0, 1.]); r = 2 * (nn @ v)[:, None] * nn - v              # 反射方向
    a = np.arctan2(r[:, 0] if vertical else r[:, 1], r[:, 2])
    band = (np.sin(a * k) > 0).astype(float)
    # 条纹边缘稍微抗锯齿：用 sin 值做窄的过渡
    band = np.clip(np.sin(a * k) * 4 + .5, 0, 1)
    img = np.full(W * W, 95.); img[idx] = 25 + 220 * band
    return np.stack([img.reshape(W, W)] * 3, -1).astype(np.uint8)


_CURV_CACHE = {}


def curvature_color(m, yaw, pitch, center, scale, lim=40., r=.02):
    """曲率着色：凸=蓝、凹=红、平=白。r=平滑尺度：.02 和几何裁判一致；嘴、鼻尖的细节比它还窄，用 .008"""
    key = (id(m), r)
    if key not in _CURV_CACHE:
        import judge_geom as jg
        _CURV_CACHE.clear(); _CURV_CACHE[key] = jg.curvature(m, r_fine=r, r_coarse=max(.08, 2 * r))[0]
    k = _CURV_CACHE[key]
    idx, nn, ss = _raster(m, yaw, pitch, center, scale, scalar=k)
    t = np.clip(ss / lim, -1, 1)
    white = np.array([245, 245, 245.]); red = np.array([215, 40, 40.]); blue = np.array([40, 90, 215.])
    col = np.where(t[:, None] < 0, white + (red - white) * (-t)[:, None], white + (blue - white) * t[:, None])
    light = (.55 + .45 * np.clip(nn @ np.array([-.3, .4, .87]), 0, 1))[:, None]   # 留一点明暗，保留形体感
    img = np.full((W * W, 3), 70.); img[idx] = col * light
    return img.reshape(W, W, 3).astype(np.uint8)


# 每个部位“拍哪里”：(名字, yaw, pitch, center, scale)
FRAMES = {
    "嘴": lambda P: [("正面", 0, 0, np.array([0, P["mouth_h"], .25]), .16), ("四分之三", 35, 0, np.array([0, P["mouth_h"], .25]), .16)],
    "鼻尖": lambda P: [("仰视", 0, -40, np.array([0, P["nose_h"], .34]), .13), ("侧面", 90, 0, np.array([0, P["nose_h"], .34]), .13)],
    "下巴": lambda P: [("正面偏下", 0, -30, np.array([0, .06, .18]), .3), ("侧下方", 50, -30, np.array([0, .06, .18]), .3)],
}
# 斑马纹条纹方向：嘴、下巴看横向的线 → 竖条纹；鼻尖看侧面轮廓 → 横条纹
ZEBRA_VERTICAL = {"嘴": True, "下巴": True, "鼻尖": False}
CURV_R = {"嘴": .008, "鼻尖": .008, "下巴": .02}       # 曲率平滑尺度：上唇 σ≈.009、鼻尖的腰宽≈.01，.02 会把它们抹掉


def mode_views(part, P, mode):
    fr = FRAMES[part](P)
    if mode == "斑马纹":
        return [(f"{n}·斑马纹", (lambda m, y=y, p=p, c=c, s=s: zebra(m, y, p, c, s, ZEBRA_VERTICAL[part]))) for n, y, p, c, s in fr]
    if mode == "曲率色":
        r = CURV_R.get(part, .02); lim = 40. * (.02 / r) ** .5
        return [(f"{n}·曲率色", (lambda m, y=y, p=p, c=c, s=s: curvature_color(m, y, p, c, s, lim, r))) for n, y, p, c, s in fr]
    raise ValueError(mode)


MODE_NOTE = {
    "斑马纹": "图是“斑马纹”检查图（汽车曲面检查用的反射条纹）：表面光顺时条纹是平滑连续的曲线；"
              "表面有折痕、台阶、刻痕或曲率突变时，条纹会在那里折断、急拐、变窄挤在一起或错位。",
    "曲率色": "图是“曲率着色”检查图：蓝色=凸起，红色=凹陷，白色=平。颜色越深曲率越大。"
              "窄而长的红线表示一道凹沟，窄而长的深蓝线表示一道棱。",
}
# 各模式下的问题（把“看形状”翻译成“看图案”）
MODE_Q = {
    ("嘴", "斑马纹"): "嘴缝本身会让条纹折断一次。除了嘴缝那一处之外，嘴的上方还有没有另一处条纹横向一起折断/急拐的地方（形成第二条横线）？",
    ("嘴", "曲率色"): "嘴缝本身是一条红线，上唇是它上面的一条蓝带。在上唇蓝带的上方，还有没有另一条清楚的横向红线（第二道凹沟），或者上唇蓝带本身弯弯曲曲像波浪？",
    ("鼻尖", "斑马纹"): "仰视图里鼻尖正下方，条纹有没有围成一个明显的闭合小圈（像一个小环或小眼睛），说明鼻尖和下面之间有一道收窄的腰？只有一个很小的点不算。",
    ("鼻尖", "曲率色"): "仰视图里鼻尖是一块深蓝色，下面的鼻底也是蓝色。鼻尖的深蓝和下面的蓝色之间，有没有一道颜色明显变浅（变白或变红）的横向窄带把它们隔开，让鼻尖像一个单独的小球？",
    ("下巴", "斑马纹"): "下巴底部两侧转角处，条纹是平滑地绕过去，还是在转角处急拐/折断/挤在一起（说明那里有硬棱）？有急拐折断就答“是”。",
    ("下巴", "曲率色"): "下巴底部两侧转角处，有没有一条窄而长、颜色很深的蓝线（一道硬棱），而不是大片均匀渐变的浅蓝？",
}


# 每个部位：怎么拍、问什么。问题只描述“看到什么”，不暗示答案
PARTS = {
    "嘴": {
        "views": lambda P: [("正面", lambda m: hr.render(m, 0, 0, W, np.array([0, P["mouth_h"], .25]), .16)),
                            ("四分之三", lambda m: hr.render(m, 35, 0, W, np.array([0, P["mouth_h"], .25]), .16))],
        "q": "除了嘴缝本身那一条线之外，嘴的上方还有没有另外一条横向的暗线或棱线，让嘴看起来像两条平行线？",
    },
    "鼻尖": {
        "views": lambda P: [("仰视", lambda m: hr.render(m, 0, -40, W, np.array([0, P["nose_h"], .34]), .13)),
                            ("侧面", lambda m: hr.render(m, 90, 0, W, np.array([0, P["nose_h"], .34]), .13))],
        "q": "鼻尖是不是像一个单独的小圆球，和下面的鼻底/鼻梁之间有一道收窄的“腰”或凹痕（而不是一条连续的曲线）？",
    },
    "下巴": {
        "views": lambda P: [("正面偏下", lambda m: hr.render(m, 0, -30, W, np.array([0, .06, .18]), .3)),
                            ("侧下方", lambda m: hr.render(m, 50, -30, W, np.array([0, .06, .18]), .3))],
        "q": "下巴底部两侧的转角处，有没有一道明显的硬棱或折痕（面与面之间不是圆滑过渡，而是有一条线）？",
    },
    "脸颊": {
        "views": lambda P: [("掠射光正面", lambda m: _graze(m, 0, np.array([0, .24, .2]), .5)),
                            ("掠射光侧前", lambda m: _graze(m, 30, np.array([0, .24, .2]), .5))],
        "q": "两边脸颊上有没有一条横向贯穿的线状起伏（一条水平的亮带或暗带，像被刀划过或者打印层纹）？嘴、鼻子、眼窝本身的形状不算。",
    },
}


def part_image(part, m, P, label=None, mode=None):
    ims = []
    for nm, fn in (mode_views(part, P, mode) if mode else PARTS[part]["views"](P)):
        im = Image.fromarray(fn(m)); ImageDraw.Draw(im).text((6, 4), nm, fill=(220, 40, 40), font=FONT); ims.append(np.array(im))
    im = Image.fromarray(np.concatenate(ims, 1))
    if label:
        ImageDraw.Draw(im).text((6, W - 26), label, fill=(220, 40, 40), font=FONT)
    return im


_TCACHE = {}


def teacher_image(part, mode=None):
    if (part, mode) not in _TCACHE:
        _TCACHE[(part, mode)] = part_image(part, teacher(), TEACHER_P, "参照", mode=mode)
    return _TCACHE[(part, mode)]


SYSTEM = """你是资深的手办原型师，检查 3D 打印用头雕灰模的一个局部。
只回答被问的那一个问题，根据图里实际看到的东西回答。看不清或不确定时，回答“否”并把把握写成 1。
不要为了显得严格而硬找问题；没有就是没有。"""


def ask_part(part, m, P, with_ref=True, temperature=.2, img=None, mode=None):
    im = img or part_image(part, m, P, mode=mode)
    imgs = [jv._jpeg(im)]
    ref = ""
    if with_ref:
        imgs.insert(0, jv._jpeg(teacher_image(part, mode)))
        ref = "第 1 张是参照（老师修过的头，同一部位，这个部位是合格的）。第 2 张是待检查的头。只回答第 2 张。\n"
    q = MODE_Q[(part, mode)] if mode else PARTS[part]["q"]
    note = (MODE_NOTE[mode] + "\n") if mode else ""
    user = f"""{note}{ref}问题：{q}
只输出 JSON：{{"有": "是" 或 "否", "把握": 1-3, "位置": "如果有，一句话说在哪个视图哪个位置；没有就写空字符串"}}"""
    t = time.time()
    r = jv.ask(SYSTEM, user, imgs, temperature=temperature)
    yes = str(r.get("有", "")).strip().startswith("是")
    return {"有": yes, "把握": int(r.get("把握", 1) or 1), "位置": r.get("位置", ""), "_用时": round(time.time() - t, 1)}

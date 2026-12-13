# -*- coding: utf-8 -*-
"""手办头雕生成器 · 核心算法

坐标与单位（全部按「头高 H」归一化，H = 下巴尖到头顶）：
  x 左右（右为正），h 上下（下巴尖 h=0，头顶 h=1），z 前后（脸朝 +z）
流程（对应 ZBrush 手工做法）：
  1. 大形：每个高度一张横截面（左右半宽 W(h)、前缘 F(h)、后缘 B(h)、截面指数 p），
     合成一个光滑隐式场 → 相当于搭底形 + DynaMesh
  2. 雕刻：在距离场上加减高斯形状（眼窝、眉弓、颧骨、婴儿肥、下颌角）、
     沿正中线拉出「龙骨」（下巴→唇→人中→鼻尖→鼻梁→鼻根）、刻嘴缝 → 相当于 Inflate / Standard / Dam
  3. 出网格：marching cubes + Taubin 光顺 → 相当于 Smooth / Polish
"""
import numpy as np
from scipy.interpolate import PchipInterpolator as Pchip
from scipy import ndimage
from skimage import measure
import trimesh

NOSE_Z = 0.386   # 鼻尖的前后位置，只是坐标原点的选择，不是可调参数

# ---------------------------------------------------------------------------
# 参数表：键, 中文名, 默认(=老师改的头), 最小, 最大, 分组, 说明
# ---------------------------------------------------------------------------
PARAMS = [
    # 整体
    ("width",        "头宽/头高",     0.72,  0.60, 0.86, "整体", "整颗头最宽处 ÷ 头高。越大越圆、越幼"),
    ("depth",        "头深/头高",     0.91,  0.86, 1.00, "整体", "鼻尖到后脑 ÷ 头高。二次元头后脑很大"),
    ("widest_h",     "最宽处高度",    0.66,  0.55, 0.76, "整体", "头最宽的位置（太阳穴），从下巴量"),
    ("forehead_full","前额饱满",      2.20,  2.00, 2.60, "整体", "前额上部的饱满程度（侧面超椭圆指数）"),
    ("forehead_back","额头后缩",      0.024, 0.02, 0.08, "整体", "额头最前点比鼻尖靠后多少"),
    # 脸型
    ("chin_w",       "下巴宽",        0.35,  0.18, 0.52, "脸型", "离下巴 5% 处脸宽 ÷ 头宽。小=尖下巴"),
    ("jaw_w",        "下颌宽",        0.645, 0.50, 0.80, "脸型", "离下巴 15% 处脸宽 ÷ 头宽"),
    ("cheek_w",      "脸颊宽",        0.83,  0.70, 0.95, "脸型", "离下巴 30% 处脸宽 ÷ 头宽"),
    ("chin_back",    "下巴后缩",      0.19,  0.10, 0.28, "脸型", "下巴尖比鼻尖靠后多少"),
    ("chin_drop",    "下巴底厚",      1.00,  0.60, 1.60, "脸型", "下巴尖底下的厚度（下巴从侧面看的圆钝程度）"),
    ("jaw_under",    "下颌底饱满",    0.00, -0.015,0.06, "脸型", "下颌底线整体往下坠的量。正=更饱满"),
    ("v_face",       "下半脸V度",     0.22,  0.00, 0.50, "脸型", "俯视截面在下半脸收尖的程度"),
    ("babyfat",      "婴儿肥",        0.008, 0.00, 0.035,"脸型", "嘴角外侧、脸颊下缘的肉"),
    ("jaw_angle",    "下颌角收",      0.015,-0.025,0.035,"脸型", "下颌角往里收。负数=往外扩（方脸）"),
    ("face_depth",   "脸面圆度",      0.90,  0.50, 1.10, "脸型", "脸正面从中线往两侧转过去的快慢（前半截面深度÷半宽）。小=脸更平"),
    ("cheekbone",    "颧骨",          0.00,  0.00, 0.018,"脸型", "颧骨外侧凸起，成年/冷感角色用"),
    # 五官位置
    ("eye_h",        "眼窝高度",      0.38,  0.30, 0.46, "五官位置", "眼窝中心高度。越低越幼"),
    ("nasion_h",     "鼻根高度",      0.36,  0.28, 0.44, "五官位置", "鼻梁最凹点高度"),
    ("nose_h",       "鼻尖高度",      0.25,  0.19, 0.32, "五官位置", "鼻尖高度"),
    ("mouth_h",      "嘴缝高度",      0.133, 0.10, 0.18, "五官位置", "嘴缝高度"),
    ("eye_x",        "眼距",          0.130, 0.10, 0.20, "五官位置", "眼窝中心离中线距离"),
    # 五官形状
    ("eye_d",        "眼窝深",        0.037, 0.010,0.050,"五官形状", "眼窝凹进去的深度"),
    ("eye_size",     "眼窝大小",      1.00,  0.70, 1.40, "五官形状", "眼窝范围缩放"),
    ("brow",         "眉弓",          0.00,  0.00, 0.016,"五官形状", "眼窝上方骨头凸起，男性/成年用"),
    ("nose_p",       "鼻子前突",      0.089, 0.03, 0.13, "五官形状", "鼻尖比鼻根往前多少"),
    ("nose_up",      "鼻梁凹翘",      1.00,  0.00, 1.80, "五官形状", "鼻梁往里凹、鼻尖上翘的程度。0=直鼻梁"),
    ("nose_round",   "鼻头圆润",      0.40,  0.00, 1.00, "五官形状", "鼻尖的圆钝程度。0=尖楔形，1=圆鼻头"),
    ("nose_w",       "鼻宽",          1.00,  0.60, 1.60, "五官形状", "鼻梁/鼻尖宽度缩放"),
    ("philtrum",     "人中前突",      0.058, 0.02, 0.08, "五官形状", "人中（鼻下到上唇）往前的量"),
    ("lip",          "唇前突",        0.026, 0.005,0.045,"五官形状", "下唇往前的量"),
    ("mouth_w",      "嘴宽",          0.048, 0.030,0.080,"五官形状", "嘴缝半宽"),
    ("mouth_d",      "嘴缝深",        0.012, 0.000,0.020,"五官形状", "嘴缝刻进去的深度"),
    ("smile",        "嘴角上扬",      -0.008,-0.016,0.010,"五官形状", "嘴角比嘴中间高多少"),
]
DEFAULTS = {k: d for k, _, d, *_ in PARAMS}
RANGES = {k: (lo, hi) for k, _, _, lo, hi, *_ in PARAMS}
LABELS = {k: lab for k, lab, *_ in PARAMS}

# ---------------------------------------------------------------------------
# 预设：年龄段（绝对值覆盖）+ 样貌（在年龄段基础上加减）
# ---------------------------------------------------------------------------
AGES = {
    "Q版/幼儿": dict(width=.80, depth=.92, widest_h=.62, forehead_full=2.35, forehead_back=.035,
                    eye_h=.33, nasion_h=.315, nose_h=.215, mouth_h=.115, eye_x=.175,
                    chin_w=.46, jaw_w=.75, cheek_w=.90, chin_back=.14, chin_drop=1.15, v_face=.08,
                    babyfat=.022, jaw_angle=.004, nose_p=.045, nose_up=1.2, nose_w=1.1,
                    philtrum=.040, lip=.018, mouth_w=.048, eye_d=.028, eye_size=1.15),
    "儿童": dict(width=.76, depth=.915, widest_h=.64, forehead_full=2.3, forehead_back=.03,
               eye_h=.355, nasion_h=.34, nose_h=.232, mouth_h=.124, eye_x=.17,
               chin_w=.41, jaw_w=.70, cheek_w=.87, chin_back=.165, chin_drop=1.08, v_face=.14,
               babyfat=.015, jaw_angle=.008, nose_p=.068, nose_up=1.15, philtrum=.05, lip=.022,
               mouth_w=.054, eye_d=.032, eye_size=1.08),
    "少女（老师版）": {},
    "少年": dict(width=.71, eye_h=.385, nasion_h=.365, nose_h=.255, mouth_h=.136,
               chin_w=.37, jaw_w=.68, cheek_w=.83, chin_back=.18, v_face=.18,
               babyfat=.003, jaw_angle=.006, nose_p=.096, nose_up=.85, eye_d=.040, brow=.004),
    "成年女性": dict(width=.68, depth=.90, widest_h=.68, forehead_full=2.12, forehead_back=.03,
                  eye_h=.41, nasion_h=.39, nose_h=.28, mouth_h=.152, eye_x=.16,
                  chin_w=.30, jaw_w=.61, cheek_w=.80, chin_back=.175, chin_drop=.95, v_face=.28,
                  babyfat=0, jaw_angle=.018, cheekbone=.006, nose_p=.104, nose_up=.7,
                  philtrum=.055, lip=.027, eye_d=.038, eye_size=.95),
    "成年男性": dict(width=.70, depth=.93, widest_h=.68, forehead_full=2.06, forehead_back=.045,
                  eye_h=.42, nasion_h=.40, nose_h=.29, mouth_h=.162, eye_x=.16,
                  chin_w=.45, jaw_w=.75, cheek_w=.84, chin_back=.15, chin_drop=1.25, jaw_under=.02,
                  v_face=.04, babyfat=0, jaw_angle=-.012, cheekbone=.009,
                  nose_p=.125, nose_up=.2, nose_w=1.3, philtrum=.050, lip=.022, mouth_w=.064,
                  eye_d=.042, eye_size=.95, brow=.011, smile=0),
}
STYLES = {
    "标准": {},
    "圆脸可爱": dict(cheek_w=+.04, jaw_w=+.05, chin_w=+.05, babyfat=+.008, v_face=-.10,
                 chin_back=-.02, eye_h=-.01, nose_p=-.01, smile=+.003),
    "瓜子脸冷艳": dict(chin_w=-.06, jaw_w=-.05, cheek_w=-.02, v_face=+.12, chin_back=+.01,
                  babyfat=-.006, cheekbone=+.004, eye_d=+.005, smile=-.004),
    "方脸硬朗": dict(jaw_w=+.07, chin_w=+.08, jaw_angle=-.015, v_face=-.15, brow=+.006,
                 chin_drop=+.2, jaw_under=+.015),
    "长脸成熟": dict(eye_h=+.02, nasion_h=+.02, nose_h=+.02, mouth_h=+.012, width=-.03,
                 chin_back=-.01),
    "高鼻立体": dict(nose_p=+.025, nose_up=-.4, eye_d=+.01, brow=+.005, nose_w=-.1),
}

# 嘴缝→鼻尖最小 .065（12-13 由 .045 提高）：模板法要把老师的人中段（.117）压到这么短，压到 .38 倍时高度映射斜率只剩 .13，
# 人中/脸颊被压扁出折皱（随机138/156）。.065 ≈ 老师的 .55 倍；所有预设都 ≥ .10，不受影响
GAP_MOUTH_NOSE, GAP_NOSE_NASION = .065, .06


def clamp(p, notes=None):
    """裁到范围 + 参数之间的约束（五官顺序和最小间距、眼窝跟鼻根）。
    约束不满足时会自动挪动相关参数；notes 给了列表的话，把挪动写进去（界面提示用）。
    扫描体检发现：参数互相独立时，随机组合里 1/7 会出现嘴在鼻子上方之类，生成出竖直鳍片、网格不封闭。"""
    q = {k: float(np.clip(p.get(k, DEFAULTS[k]), *RANGES[k])) for k in DEFAULTS}
    for k_ in ("_chin_cap", "_lip_arc", "_v_from", "_skirt_w", "_skirt_a", "_hcap", "_hk", "_dl", "_mid_old", "_no_wph", "_sk_sig", "_no_cap", "_sk_cap", "_no_mouth", "_no_polish", "_no_wv", "_dp", "_hard_p", "_cheek_pol", "_dbmin", "_df_sig", "_no_keel", "_no_mid", "_no_soft", "_relief", "_rel_sx", "_rel_sh", "_sk_soft", "_nas_sep", "_sk_sep", "_sk_sx", "_sk_sh", "_sk_mx", "_sk_mw", "_sk_env", "_rel_env", "_mid_map", "_vfc", "_vfc_h", "_pol_h", "_pol_sig", "_dfr", "_dfr_h", "_wround", "_wq_lo", "_pol_x0", "_pol_mouth", "_up_dh", "_up_sh", "_up_a", "_up_w", "_tip_sw", "_room_k", "_tip_step", "_inj_line", "_inj_h"):           # 对照实验开关，原样透传
        if k_ in p: q[k_] = p[k_]
    def fix(k, v, why):
        v = float(np.clip(v, *RANGES[k]))
        if abs(v - q[k]) > 1e-9:
            if notes is not None:
                notes.append(f"{LABELS[k]} {q[k]:.3f}→{v:.3f}（{why}）")
            q[k] = v
    fix("nose_h", max(q["nose_h"], q["mouth_h"] + GAP_MOUTH_NOSE), "鼻尖要高过嘴缝")
    fix("nasion_h", max(q["nasion_h"], q["nose_h"] + GAP_NOSE_NASION), "鼻根要高过鼻尖")
    fix("nose_h", min(q["nose_h"], q["nasion_h"] - GAP_NOSE_NASION), "鼻根到顶了，鼻尖往下让")
    fix("mouth_h", min(q["mouth_h"], q["nose_h"] - GAP_MOUTH_NOSE), "鼻尖往下让，嘴缝跟着让")
    fix("eye_h", float(np.clip(q["eye_h"], q["nasion_h"] - .02, q["nasion_h"] + .06)), "眼窝跟着鼻根")
    # 鼻子前突 ≤ 1.5 × 鼻长（鼻根到鼻尖）：短鼻子配大前突 → 鼻子又短又尖，裙边在鼻尖高度拉成一条横棱（扫描：随机186）
    fix("nose_p", min(q["nose_p"], 1.5 * (q["nasion_h"] - q["nose_h"])), "鼻子太短，前突跟着减")
    return q

def make_preset(age="少女（老师版）", style="标准", strength=1.0):
    p = dict(DEFAULTS); p.update(AGES.get(age, {}))
    for k, dv in STYLES.get(style, {}).items():
        p[k] += dv * strength
    return clamp(p)

# ---------------------------------------------------------------------------
# 生成
# ---------------------------------------------------------------------------
def _smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _c2(fn, sigma=.015, end=.05):
    """把 PCHIP 曲线磨成曲率连续：PCHIP 只有一阶连续，每个控制点处曲率跳变，
    放样后会变成一圈圈横向棱（几何裁判测出来的“拉扯感”）。两端（下巴尖/头顶）保持原样。"""
    from scipy.ndimage import gaussian_filter1d
    hh = np.linspace(0, 1, 1001)
    v = fn(hh)
    sm = gaussian_filter1d(v, sigma / .001, mode="nearest")
    wgt = _smoothstep(np.minimum(hh, 1 - hh) / end)
    out = v * (1 - wgt) + sm * wgt
    return lambda h: np.interp(np.clip(h, 0, 1), hh, out)


def _profiles(P):
    WMAX = P["width"] / 2; WIDEST = P["widest_h"]
    m, n, s = P["mouth_h"], P["nose_h"], P["nasion_h"]
    nt = n + .014                                              # 鼻尖最前点会落在龙骨峰值下方，校准（只移鼻尖段）
    # 正面外轮廓：0 → 下巴宽(.05) → 下颌宽(.15) → 脸颊宽(.30) → … → 1(最宽处) → 头顶椭圆
    c = P["cheek_w"]
    up = np.linspace(0, 1, 9)[1:]                       # 最宽处以上：椭圆采样，一起插值保证光滑
    wh = np.r_[0, .05, .15, .30, .45, WIDEST - .06, WIDEST, WIDEST + (1 - WIDEST) * up]
    wv = np.r_[0, P["chin_w"] - .035,   # -.035：光顺会把下巴尖磨圆变宽，校准
                P["jaw_w"], c, c + (1 - c) * .68, .993, 1.0, np.sqrt(np.clip(1 - up ** 2, 0, 1))]
    o = np.argsort(wh); wl = Pchip(wh[o], wv[o])
    _hb = P.get("_wround", 0.0)      # 试过：下巴起伏反而 2.33→2.53（外轮廓圆了，前后缘仍收成一点 → 底部成平板），默认关（经验库 9m）
    if _hb > 0:
        # 下巴底的正视外轮廓改成圆底：h<hb 段用 W(hb)·(h/hb)^q，q 取衔接点斜率使一阶连续（老师实测 q≈0.6）。
        # 推测：原来 PCHIP 从 0 直线收尖（V 底），磨圆/抛光把尖啃掉一块，在 x≈.1、h≈.04 留下膝盖。改圆底后反而更差，推测未证实（经验库 9m）
        _wl0 = wl
        wb_ = float(_wl0(_hb)); sl_ = float(_wl0.derivative()(_hb))
        q_ = float(np.clip(sl_ * _hb / max(wb_, 1e-6), P.get("_wq_lo", .45), .9))
        def wl(h, _wl0=_wl0, wb_=wb_, q_=q_):
            h = np.asarray(h, float)
            return np.where(h < _hb, wb_ * np.clip(h / _hb, 0, 1) ** q_, _wl0(h))
    wl = _c2(lambda h: np.clip(wl(h), 0, None))
    def W(h):
        return WMAX * wl(h)
    CZ = NOSE_Z - P["chin_back"]
    FORE = NOSE_Z - P["forehead_back"]
    BACK = NOSE_Z - P["depth"]
    HC = 0.62
    zc, rz = (FORE + BACK) / 2, (FORE - BACK) / 2
    SQ = P["forehead_full"]
    def skull(h, side):
        q = SQ if side > 0 else 2.0
        return zc + side * rz * np.clip(1 - np.abs((h - HC) / (1 - HC)) ** q, 0, 1) ** (1 / q)
    top_h = np.array([HC, .70, .78, .86, .92, .96, .985, 1.0])   # 头盖骨段采样，和下面整条一起插值 → 处处光滑
    # 正中线「底脸」前缘（不含龙骨）。下半脸控制点按鼻根高度等比放置
    nas_z = NOSE_Z - P["nose_p"]
    lo_t = np.array([0, .139, .278, .417, .556, .694, .833])
    # 下半脸底形：在下巴尖和鼻根之间插值，形状取自老师的头（相对比例），保证和鼻根连续、不出横向折痕
    lo_z = CZ + (nas_z - CZ) * np.array([0, .356, .653, .931, 1.089, 1.129, 1.069])
    up_h = s + (HC - s) * np.array([.23, .54])
    up_z = nas_z + (FORE - nas_z) * np.array([.215, .75])
    Fl = Pchip(np.r_[lo_t * s, s, up_h, top_h], np.r_[lo_z, nas_z, up_z, skull(top_h, 1)])
    # 后缘 / 下颌底线
    cd = P["chin_drop"]; ju = P["jaw_under"]
    # 下颌底/后颈这些点原来是固定数（按老师的头深 0.91 定的），头深一小就会跑到后脑后面、顶出网格 → 不封闭
    #（扫描：19 个不封闭样本，头深是最相关的参数）。改成按头深等比。
    ds = P["depth"] / .91
    bz = lambda v: NOSE_Z - (NOSE_Z - v) * ds
    Bl = Pchip(np.r_[[0, .02, .06, .107, .15, .20, .25, .28, .31, .35, .42, .50], top_h],
               np.r_[[CZ, CZ - .035 * cd, CZ - .095 * cd, bz(0 - ju * .6), bz(-.06 - ju), bz(-.13 - ju), bz(-.24 - ju * .8),
                      bz(-.33 - ju * .5), bz(-.40 - ju * .3), bz(-.45), bz(-.49), bz(-.51)], skull(top_h, -1)])
    def _below_tip(fn, gap):
        if P.get("_no_cap"): return fn
        # 底脸不许跑到鼻尖前面（扫描：鼻子小、下巴后缩大时，口部前突 + 人中比鼻尖还靠前，8 个样本最前点不是鼻尖）
        lim = NOSE_Z - gap; k = .012
        def g(h):
            v = fn(h); return lim - (np.logaddexp(0, (lim - v) / k) * k)        # 软取小：v 远小于 lim 时不变
        return g
    Fl = _below_tip(Fl, .035)
    F = _c2(Fl)                       # 正中线前缘（含鼻根凹、口部前突）
    B = _c2(Bl)
    # 横截面用的前缘：不带鼻根凹和口部前突（单调、平顺）。
    # 正中线多出来的部分 M = F − Fs 只在中线附近加，避免把凹/凸拉成一整圈横向沟和台阶。
    sec_shape = np.array([0, .356, .653, .88, .95, .985, 1.0])
    Fs_raw = Pchip(np.r_[lo_t * s, s + (HC - s) * .54, top_h],
                   np.r_[CZ + (nas_z - CZ) * sec_shape, nas_z + (FORE - nas_z) * .75, skull(top_h, 1)])
    Fs = _c2(_below_tip(Fs_raw, .035))
    # 下巴底端收口：原来所有曲线在 h=0 直接收成一个点，下巴一宽就被迫在很短距离里收完 → 下巴底一道硬棱、
    # 仰视像平板（扫描里第二常见的热点，和下巴宽相关 −0.42）。改成椭圆收口：收口高度随下巴宽变大。
    w0h = float(W(np.array(.06)))
    h0 = float(np.clip(.45 * w0h, .035, .09))
    def _cap(fn, mode):
        def g(h):
            h = np.asarray(h, float)
            v = fn(h)
            if mode == "w":
                v0 = fn(np.array(h0)); lo = v0 * np.sqrt(np.clip(1 - (1 - h / h0) ** 2, 0, 1))
            else:
                f0, b0 = Fs0(np.array(h0)), B0(np.array(h0)); zc0 = f0 - .4 * (f0 - b0)
                v0 = fn(np.array(h0)); lo = zc0 + (v0 - zc0) * np.sqrt(np.clip(1 - (1 - h / h0) ** 2, 0, 1))
            k = _smoothstep((h - .6 * h0) / (.8 * h0))      # 收口段和原曲线平滑衔接
            return np.where(h < 1.4 * h0, lo * (1 - k) + v * k, v)
        return g
    B0, Fs0 = B, Fs
    if P.get("_chin_cap"):                       # 实验过：椭圆收口会在下巴底长出一个“扣子”，默认关，留作记录
        W = _cap(W, "w"); F = _cap(F, "z"); B = _cap(B0, "z"); Fs = _cap(Fs, "z")
    # 正中线龙骨（相对底脸的前突量），高度跟着五官走
    tip = NOSE_Z - float(F(nt))
    lin = lambda t: tip * (1 - t)
    nu = P["nose_up"]
    KH = [0, m * .38, m - .033, m + .017, (m + n) / 2 + .008, nt - .015, nt, nt + .02, (nt + s) / 2, s, s + .04]
    ph = min(P["philtrum"], .8 * tip)          # 人中不能比鼻尖还突（扫描：鼻子小时最前点跑到人中/嘴）
    cbk = min(1.0, P["chin_back"] / .19)
    lp = min(P["lip"], .6 * ph)
    KA = [0, .012 * cbk, lp * cbk, (lp + .02) * cbk, ph * cbk, ph * cbk + (tip - ph * cbk) * .78, tip,
          lin(.02 / (s - nt)) * (1 - .2 * nu), lin(.5) * (1 - .42 * nu), 0, 0]
    nw = P["nose_w"] * max(1.0, tip / .076) ** .6      # 鼻子越大鼻梁越宽，否则大鼻子会变尖刺（扫描：鼻子前突与低分相关 −0.40）
    nr = P["nose_round"]
    mw = max(P["mouth_w"], .04) / .06
    tsc = max(1.0, tip / .076) ** .6          # 人中宽度也随鼻子大小：大鼻子下方的人中太窄会变成陡墙（成年男性鼻下凹陷）
    KW = [.06 * mw, .06 * mw, .055 * mw, .05 * mw * tsc, .04 * mw * tsc, (.026 + .006 * nr) * nw, (.017 + .012 * nr) * nw,
          (.015 + .006 * nr) * nw, .016 * nw, .022 * nw, .03]
    o = np.argsort(KH)
    KH, KA, KW = np.array(KH)[o], np.array(KA)[o], np.array(KW)[o]
    ka_, kw_ = Pchip(KH, KA), Pchip(KH, KW)
    from scipy.ndimage import gaussian_filter1d
    hh = np.linspace(0, KH[-1], 600)
    ka_s = gaussian_filter1d(ka_(hh), (.004 + .006 * nr) / (hh[1] - hh[0]), mode="nearest")   # 鼻头圆润：鼻尖峰值磨圆
    kw_s = gaussian_filter1d(kw_(hh), .006 / (hh[1] - hh[0]), mode="nearest")
    # 磨圆会把鼻尖峰值磨低，鼻尖就不再是最前点（扫描：40 个样本额头比鼻尖靠前）→ 在鼻尖附近补回
    i_t = np.argmin(np.abs(hh - nt)); lack = tip - ka_s[max(0, i_t - 15):i_t + 15].max()
    ka_s = ka_s + max(lack, 0) * np.exp(-((hh - nt) / (.012 + .01 * nr)) ** 2)
    # 鼻尖下方必须往回收：鼻子小时人中 + 底脸会和鼻尖齐平成一个“平台”，鼻尖没了（回归测试：随机样本最前点跑到嘴上方）。
    # 老师的头：鼻尖到上唇每降 1 往回收约 0.35。超过这条斜线的部分从龙骨里扣掉。
    _sw = P.get("_tip_sw", .03)      # 中线曲率：鼻尖下 .010～.015 的凹 +27/+13 → +1/+3；全体扫描中性、变差 0（经验库 9o）
    if _sw > 0:
        # 额外后退 .004 用平滑过渡：硬台阶在鼻尖下 .01 处刻出一道“腰”，鼻尖仰视像单独的小圆头（经验库 9o）
        lim = NOSE_Z - .33 * np.clip(nt - hh, 0, None) - P.get("_tip_step", .004) * _smoothstep((nt - .01 - hh) / _sw + .5)
    else:
        lim = NOSE_Z - .33 * np.clip(nt - hh, 0, None) - P.get("_tip_step", .004) * (hh < nt - .01)
    room = np.maximum(lim - F(hh), 0)
    _rk = P.get("_room_k", 0.0)      # 试过：对鼻底剩下的那点凹无效，默认关（经验库 9o）
    if _rk > 0:
        # 软取小（硬 min 在开始被限制的高度留折点，经验库 7b / 9o）；只在“会被限制”的一侧起作用，远离时不变
        _cl = room - _rk * np.logaddexp(0, (room - ka_s) / _rk)
        ka_s = np.where(hh < nt, _cl, ka_s)
    else:
        ka_s = np.where(hh < nt, np.minimum(ka_s, room), ka_s)
    ka_s = gaussian_filter1d(ka_s, .003 / (hh[1] - hh[0]), mode="nearest")
    kmax = KH[-1]
    KAf = lambda h: np.where((h < 0) | (h > kmax), 0.0, np.interp(h, hh, ka_s))   # 范围外一律 0（以前会沿用最后一个值 → 竖直鳍片）
    return (W, Fs, B, KAf, lambda h: np.interp(h, hh, kw_s), kmax, BACK, lambda h: F(h) - Fs(h))


def build_field(P, vs=0.004):
    """返回 (sdf, 网格原点, 体素大小)。sdf 外正内负，单位 H。"""
    P = clamp(P)
    W, F, B, KA, KW, kmax, BACK, MID = _profiles(P)
    if P.get("_no_keel"): KA = lambda h: 0 * np.asarray(h, float)        # 对照实验：关龙骨
    if P.get("_no_mid"): MID = lambda h: 0 * np.asarray(h, float)        # 对照实验：关中线差
    WMAX = P["width"] / 2
    xs = np.arange(-WMAX - .05, WMAX + .05 + 1e-9, vs, dtype=np.float32)
    hs = np.arange(-.05, 1.05 + 1e-9, vs, dtype=np.float32)
    zmin = min(BACK, float(B(np.linspace(0, 1, 201)).min()))      # 网格后边界按实际最靠后的点
    zs = np.arange(zmin - .06, NOSE_Z + .11 + 1e-9, vs, dtype=np.float32)   # 前边界留足：大鼻子 + 磨圆会顶出 .07（扫描：2 个不封闭）
    X, Hh, Z = np.meshgrid(xs, hs, zs, indexing="ij")
    hc = np.clip(hs, 0, 1)
    w = W(hc)[None, :, None] + 1e-4
    f = F(hc)[None, :, None]; b = B(hc)[None, :, None]
    b = np.minimum(b, f - .01)                   # 前后缘不能交叉（会出 NaN、网格破洞）
    # 截面分前后两半：前半（脸）深度跟脸宽走（老师头实测 ≈ 0.78×半宽），不再受下颌底位置影响；
    # 后半接到后缘。两半在最宽处相切，不出棱。眼睛以上逐渐过渡回整颗头的椭圆（头盖骨要圆）。
    hcol = hc[None, :, None]
    d_full = (f - b) / 2
    # 软取小：硬 min 在两条曲线交叉的高度留下折点，放样后变成脸颊上一条横线（特写里 Q 版、成年男性嘴高度那条）
    _a, _b, _k = P["face_depth"] * w, P.get("_dfr", .6) * (f - b), .02      # _dfr 提高到 .65～.75 下巴起伏反而略增，默认 .6（经验库 9m）
    # 软取小改成 p 范数形式 (A⁻ᵖ+B⁻ᵖ)^(-1/p)：软度随数值大小自动缩放。
    # 固定软度 0.02 时两条曲线以很小的夹角相交，过渡段仍然很短 → 脸颊上一条横线（随脸面圆度移动，经验库 9f）
    _p = P.get("_dp", 0.0)      # 默认旧的固定软度：p 范数在全体样本上横线中位 62→72（经验库 9h）
    if _p == -1:     # 饱和式：A·(1−e^(−B/A))，没有“交叉点”，处处光滑
        d_face = _a * (1 - np.exp(-_b / np.maximum(_a, 1e-4)))
    elif _p == 0:    # 对照：旧的固定软度
        d_face = -_k * np.logaddexp(-_a / _k, -_b / _k)
    else:
        d_face = (np.maximum(_a, 1e-4) ** -_p + np.maximum(_b, 1e-4) ** -_p) ** (-1 / _p)
    blend = _smoothstep((hcol - (P["eye_h"] + .04)) / .32)
    df = np.maximum(d_face * (1 - blend) + d_full * blend, .004)
    if P.get("_df_sig", 0) > 0:      # 前半截面深度只是高度的函数：沿高度磨顺（候选修法，见经验库 9i）
        from scipy.ndimage import gaussian_filter1d as _g1d
        df = _g1d(df, P["_df_sig"] / (hs[1] - hs[0]), axis=1, mode="nearest")
    c = f - df                                   # 前后分界（最宽处）
    # 后半截面最小深度（软取大，p 范数）：头深小 + 下颌底饱满为负时，下颌底贴到脸后面，后半截面极扁，
    # 和脸面交界处曲率半径极小 → 一道硬棱沿 h≈.2 横穿脸颊（全体扫描横线长尾 500～700，老师 41；经验库 9h）
    _dbmin = P.get("_dbmin", 0.0) * w      # 试过：对横线长尾几乎无效，默认关
    db = (np.maximum(c - b, .004) ** 4 + _dbmin ** 4) ** .25
    vf = P["v_face"]
    # 前半截面指数：下半脸按 V 度收尖；眉眼一带（h≈.46）额面两侧往后转（老师头实测）
    _vfc = P.get("_vfc", 0.0)      # 试过：下巴起伏 2.33→2.25，效果小，默认关（经验库 9m）
    def _vprof(h):
        # 下半脸 V 度随高度的分布。_vfc>0：到下巴底逐渐收回圆形（下巴两侧往后收，转角不再集中成棱）
        return _smoothstep((.35 - h) / .2) * (1 - _vfc * _smoothstep((P.get("_vfc_h", .12) - h) / .08))
    brow_round = .2 * np.exp(-((Hh - (P["eye_h"] + .1)) / .07) ** 2)
    front = Z > c
    # 前后指数渐变（以前在前后分界处硬切换 → 场在分界两侧斜率突变，五官往外推的量两边不一样 → 脸侧一道竖缝，掠射光下可见）
    tz = _smoothstep((Z - c) / (.35 * np.minimum(df, db)) + .5) if P.get("_hard_p", 1) == 0 else front.astype(np.float32)   # 默认硬切换：渐变在全体样本上无影响
    p = 2.0 + (-vf * _vprof(Hh) - brow_round) * tz
    # 前后深度在分界附近渐变（硬切换会在侧面留下一条斜棱）
    tb = _smoothstep((Z - c) / (.5 * np.minimum(df, db)) + .5)
    d = db + (df - db) * tb
    r = (np.abs(X) / w) ** p + (np.abs(Z - c) / d) ** p
    fld = np.clip(r ** (1 / p) - 1, -1, 2).astype(np.float32)
    # 超出头顶/下巴的部分：直接按离端点的距离算
    fld = np.maximum(fld, ((Hh - 1) / .05).clip(min=-1)).astype(np.float32)
    fld = np.maximum(fld, ((-Hh) / .05).clip(min=-1)).astype(np.float32)
    # 归一化成近似距离：f / |∇f|
    gx, gy, gz = np.gradient(fld, vs)
    sdf = fld / np.maximum(np.sqrt(gx * gx + gy * gy + gz * gz), 1e-3)
    del gx, gy, gz, r, fld, p
    sdf = np.clip(sdf, -.3, .3)
    # 脸前方的距离校正：f/|∇f| 离表面越远越低估（离脸 .24 处只算出 .13），
    # 后面往外“推”鼻子、嘴的量一大就推过头（扫描：大鼻子比参数长、顶出网格不封闭）。
    # 前半张脸用“到脸面的竖直距离 × 法向余弦”当真距离；贴着表面两者一致，所以平滑混合不留缝。
    u = np.clip(np.abs(X) / w, 0, .999)
    pf = 2 - vf * _vprof(Hh) - brow_round
    zf = c + df * (1 - u ** pf) ** (1 / pf)                      # 前脸表面（每个 x,h 一个 z）
    dzx, dzh = np.gradient(zf[:, :, :1], vs, vs, axis=(0, 1))
    nz = 1 / np.sqrt(1 + dzx ** 2 + dzh ** 2)
    sdf_v = (Z - zf) * nz
    wv = (_smoothstep((sdf - .008) / .02) * _smoothstep((.85 - u) / .12) * (Z > c)).astype(np.float32)
    if P.get("_no_wv"): wv = wv * 0
    sdf = np.clip(sdf * (1 - wv) + sdf_v * wv, -.3, .3).astype(np.float32)
    del u, pf, zf, sdf_v, wv

    def gauss(cx, ch, cz, sx, sh, sz):
        return np.exp(-(((X - cx) / sx) ** 2 + ((Hh - ch) / sh) ** 2 + ((Z - cz) / sz) ** 2))
    def both(fn):
        return fn(1) + fn(-1)
    fz = _smoothstep((Z - .10) / .14)

    eh, ex, es = P["eye_h"], P["eye_x"], P["eye_size"]
    # 眼窝：上缘缓、下缘陡（下眼眶更利落）
    def eye(sg):
        dh = Hh - eh
        sh = es * (.075 + .01 * np.tanh(dh / .015))          # 上缘缓、下缘陡，但连续过渡
        return np.exp(-(((X - sg * ex) / (.07 * es)) ** 2 + (dh / sh) ** 2 + ((Z - .3) / .2) ** 2))
    _sf = 0.0 if P.get("_no_soft") else 1.0                          # 对照实验：关掉眼窝/眉弓/颧骨/婴儿肥
    # “软”形体（眼窝、眉弓、颧骨、婴儿肥、中线差、裙边）先累加到 soft，最后合并成一张起伏图统一磨顺再加上去（经验库 9i）
    soft = np.zeros_like(sdf)
    soft += _sf * .9 * P["eye_d"] * both(eye) * fz
    # 眉弓
    if P["brow"] > 0:
        soft -= _sf * P["brow"] * both(lambda sg: gauss(sg * (ex + .02), eh + .075 * es, .32, .11, .045, .15)) * fz
    # 颧骨
    if P["cheekbone"] > 0:
        soft -= _sf * P["cheekbone"] * both(lambda sg: gauss(sg * (ex + .085), eh - .07, .22, .05, .05, .08))
    # 婴儿肥
    if P["babyfat"] > 0:
        soft -= _sf * P["babyfat"] * both(lambda sg: gauss(sg * .16, P["mouth_h"] + .055, .24, .095, .10, .11))
    # 下颌角
    sdf += P["jaw_angle"] * both(lambda sg: gauss(sg * .26, .17, -.04, .09, .10, .14))
    # 正中线底形差（口部前突为正、鼻根凹为负），只在中线附近：宽度随高度变（口部宽、鼻根窄）
    mid = MID(hc)[None, :, None]
    # 宽度：口部前突属于整个下半脸，要宽（0.12）；鼻根凹在两眼之间，要窄（0.05）。
    # 以前口部也只有 0.075 宽，钟形的脚落在 x≈0.065 → 成年男性鼻下两侧一道深沟（对照实验定位）
    if P.get("_mid_old"):
        mw_ = (.075 - .03 * _smoothstep((hs - P["mouth_h"]) / max(P["nasion_h"] - P["mouth_h"], .05)))[None, :, None]
    else:
        mw_ = np.interp(hs, [P["nose_h"], P["nasion_h"]], [.12, .05])[None, :, None]
    soft2 = np.zeros_like(sdf)                                      # 第二张起伏图：裙边（和鼻根凹），单独轻磨
    _midf = mid * np.exp(-(X / mw_) ** 2) * fz
    if P.get("_nas_sep", 1):
        # 鼻根凹（中线差为负的部分）进第二张图：它窄，磨重了鼻梁发糊
        # 口部前突（中线差正值）放哪：1=第一张图（重磨 σ.045）、2=第二张图（轻磨 σ.025，默认）、0=不进图直接加。
        # 它是两条已经磨成 C2 的曲线之差，沿高度本来就顺；放进第一张图重磨会把它在鼻底附近削平，
        # 鼻脊脚下（x≈.05～.07）的沟露出来：全体 332 样本鼻侧凹陷 1.66×→1.33×，几何分 9.29→9.28、变差 0（经验库 9l）
        _mm = P.get("_mid_map", 2)
        _pos = np.maximum(_midf, 0)
        if _mm == 1: soft -= _pos
        elif _mm == 2: soft2 -= _pos
        else: sdf -= _pos
        soft2 -= np.minimum(_midf, 0)
    else:
        soft -= _midf
    # 正中线龙骨
    hk = np.clip(hs, 0, kmax)
    ka = KA(hs)[None, :, None]
    kw = KW(hk)[None, :, None]
    # 截面形状（都按老师的头实测）：
    #  · 鼻尖及以下：窄楔形/钟形 + 宽而低的裙边（裙边消掉根部凹沟）
    #  · 鼻尖以上（鼻梁）：宽三角形，两侧是直的斜面一直铺到脸上，斜率从鼻尖的 1.3 → 0.45 → 鼻根 0.35。
    #    以前这一段是“窄脊立在低底座上”，在中线外 0.025 处有一级台阶 = 鼻侧凹陷（是老师同区的 3 倍）。
    n_, s_ = P["nose_h"], P["nasion_h"]
    nt_ = n_ + .014
    wn = (_smoothstep((hs - (n_ - .035)) / .025) * _smoothstep((s_ + .02 - hs) / .03))[None, :, None]
    e = .004 + .008 * P["nose_round"]
    # 有效宽度 = 软取大(给定宽度, 高度 ÷ 1.1)：脊越高越宽，脚才不会又陡又深（成年男性鼻下凹陷，对照实验定位到龙骨）
    # 只在人中段（鼻尖下 0.03 以下）加宽；鼻尖本来就该又高又窄（全段加宽会把鼻尖变钝：鼻尖截面宽 0.020→0.045）
    # 只在鼻底以下（鼻尖下 0.04 以下）加宽，加宽封顶 0.06；
    # 上一版加宽一直延伸到鼻尖附近、且裙边也用了加宽后的宽度 → 大鼻子变成宽扁“猪鼻”、鼻翼两侧一道横棱（看特写才发现，指标只显示成凹陷）
    kw0 = kw
    wph = _smoothstep(((n_ + .014 - .04) - hs) / .05)[None, :, None]
    extra = np.minimum(KA(hs)[None, :, None] / 1.1, .06)
    if P.get("_no_wph"): wph = 0 * wph
    kw = np.sqrt(kw * kw + wph * extra ** 2)
    u = np.sqrt(X * X + e * e) / (1.7 * kw)
    wedge = _smoothstep(1 - u) / _smoothstep(1 - e / (1.7 * kw))
    bell = np.exp(-(X / kw) ** 2)
    sk_w, sk_a = P.get("_skirt_w", 4.0), P.get("_skirt_a", .35)   # 宽度 4×、占比 35%：几组对比里鼻侧凹陷最少且鼻梁不糊
    skirt = np.exp(-(X / (sk_w * kw0)) ** 2)                 # 裙边用原宽度
    low = wedge * wn + bell * (1 - wn)
    # 从嘴唇上方到鼻根，整条中线脊都用“圆顶 V 形”截面（老师的头：人中、鼻尖、鼻梁都是从中线起斜率基本不变的 V）。
    # 钟形截面 = 平顶 + 陡侧 + 凹脚，凹脚就是鼻侧/人中两侧那道沟。只有嘴唇和下巴保留原来的形状。
    m_ = P["mouth_h"]
    hk_ = [m_ + .015, nt_ - .02, nt_, nt_ + .3 * (s_ - nt_), s_, s_ + .1]
    # 斜率表是分段线性的，节点处斜率有折点 → 鼻梁中段一道横向折痕（视觉裁判 4 次指出）。沿高度方向磨顺（经验库第 7 条又一次）
    from scipy.ndimage import gaussian_filter1d as _g1
    _sg = .015 / (hs[1] - hs[0])
    slope = _g1(np.interp(hs, hk_, [.9, .95, 1.3, .45, .35, .35]), _sg, mode="nearest") / P["nose_w"]
    e_h = _g1(np.interp(hs, [m_, nt_ - .015, nt_, nt_ + .02], [.012, .012, e, e]), _sg, mode="nearest")   # 人中顶部更圆
    # 半宽 = 高度 ÷ 斜率，软封顶（大鼻子变高不变宽）。封顶不能太硬太窄：0.055/软度 0.01 时，
    # 大鼻子的 V 脚正好落在 x≈0.055，扫描里 51 个样本变差（经验库 9b）。
    hcap = P.get("_hcap", .075) * P["nose_w"]; kc = P.get("_hk", .02); raw = KA(hs) / slope
    hw = (-kc * np.logaddexp(-raw / kc, -hcap / kc) + e_h)[None, :, None] + 1e-4
    # 钟形→V 形切换：宽度也要连续。以前在 0.016 的高度里从窄钟形跳到宽 V，大鼻子宽度翻倍 → 鼻底高度一条横线（成年男性脸颊折点 10→34）
    wsw = _smoothstep((hs - (nt_ - .01)) / .06)[None, :, None]
    hw = (1.7 * kw) * (1 - wsw) + hw * wsw
    eh_ = e_h[None, :, None]
    t = 1 - np.sqrt(X * X + eh_ * eh_) / hw
    dl = P.get("_dl", .3)                                                             # 和脸交接处的圆角
    tri = .5 * (t + np.sqrt(t * t + dl * dl))
    t0 = 1 - eh_ / hw
    tri = tri / (.5 * (t0 + np.sqrt(t0 * t0 + dl * dl)))
    wb = _smoothstep((hs - (m_ + .01)) / .02)[None, :, None]                         # 嘴唇以上用 V 形
    if P.get("_v_from", "tip") == "tip":   # 默认：只在鼻尖以上用 V 形。人中也用 V 会更糟（V 的脚落在 x≈.06，凹沟更深），见经验库
        wb = _smoothstep((hs - (nt_ - .01)) / .05)[None, :, None]            # 形状切换也拉长到 0.05
    # 裙边沿整条脊连续存在，只有“芯”在钟形/V 形之间切换（裙边只在下段的话，切换处会冒出新凹沟）
    # 裙边的高度沿竖直方向再磨开：否则短而高的鼻子会让裙边在鼻尖高度变成一条贯穿两颊的横带
    from scipy.ndimage import gaussian_filter1d as _g1b
    ka_sk = _g1b(KA(hs), P.get("_sk_sig", .02) / (hs[1] - hs[0]), mode="nearest")[None, :, None]
    skc = P.get("_sk_cap", 9.0) / max(sk_a, 1e-6)   # 默认不封顶：全体消融显示封顶让鼻侧凹陷 0.64→1.42（经验库 9h）                # 裙边高度封顶（软取小）：它只负责填脚下的沟，不该把整个下半脸鼓起来
    ka_sk = (np.maximum(ka_sk, 1e-5) ** -3 + skc ** -3) ** (-1 / 3)    # p 范数软取小（固定软度 0.004 太硬，Q 版在 h≈.14 脸颊上一道横线）
    # 中线总高度必须 = ka：裙边封顶后少掉的高度要还给“芯”，否则鼻尖变矮、额头变成最前点（回归测试：高鼻立体×2）
    sk_amt = np.minimum(ka_sk * sk_a, ka)
    sdf -= (ka - sk_amt) * (low * (1 - wb) + tri * wb) * fz          # 脊的“芯”：硬形体，直接加
    if P.get("_sk_soft", 1):
        # 默认裙边进起伏图：全体扫描 332 样本——几何分 9.36 vs 9.17、变差 0 vs 1、脸颊凹陷 0.26 vs 0.91；
        # 代价是鼻侧凹陷指标 1.35×→2.56×（裙边被沿高度磨开，填沟变弱）。后续可给裙边单独一张磨得轻的图（经验库 9i）
        if P.get("_sk_sep", 1):
            soft2 -= sk_amt * skirt * fz                              # 裙边单独一张图，磨得轻（经验库 9j）
        else:
            soft -= sk_amt * skirt * fz
    else:
        sdf -= sk_amt * skirt * fz                                    # 对照：裙边按硬形体直接加

    # ---- 合并成连续的面部起伏图 ----
    # 以前每个软形体各自加到场上，尾巴在 x≈.12～.16 叠出小波动 → 脸颊横线（全体消融：关掉软形体横线中位 53→41）。
    # 现在：在脸面上取一张 (x, h) 起伏图，沿高度方向磨得比横向更开（横线 = 沿高度的快速变化），再统一加回去。
    # 硬形体（鼻脊芯、嘴缝、嘴唇）不进这张图，保持锐利。
    if P.get("_relief", 1):
        from scipy.ndimage import gaussian_filter as _gf
        w1, c1, df1 = w[0, :, 0], c[0, :, 0], df[0, :, 0]
        u2 = np.clip(np.abs(xs[:, None]) / w1[None, :], 0, .999)
        pf1 = (2 - vf * _vprof(hs) - .2 * np.exp(-((hs - (P["eye_h"] + .1)) / .07) ** 2))[None, :]
        zf2 = c1[None, :] + df1[None, :] * (1 - u2 ** pf1) ** (1 / pf1)                  # 脸面（每个 x,h 一个 z）
        # 沿 z 线性插值取值（取最近体素会随脸面跨体素边界出台阶噪声：消融里“合并不磨”几何分 8.87→8.09）
        kf = np.clip((zf2 - zs[0]) / vs, 0, len(zs) - 1.001)
        k0 = np.floor(kf).astype(int); t_ = kf - k0
        ii, jj = np.meshgrid(np.arange(len(xs)), np.arange(len(hs)), indexing="ij")
        R0 = soft[ii, jj, k0] * (1 - t_) + soft[ii, jj, k0 + 1] * t_                       # 脸面上的软起伏（含前脸权重）
        Rr = _gf(R0, (P.get("_rel_sx", .006) / vs, P.get("_rel_sh", .045) / vs), mode="nearest")
        S0 = soft2[ii, jj, k0] * (1 - t_) + soft2[ii, jj, k0 + 1] * t_
        Sr = _gf(S0, (max(P.get("_sk_sx", .004), 1e-4) / vs, max(P.get("_sk_sh", .025), 1e-4) / vs), mode="nearest")
        _mx = P.get("_sk_mx", 0.0)      # 试过：96 样本鼻侧 0.70→0.33，全体 332 样本反而 1.66→1.92，默认关（经验库 9l）
        if _mx > 0:
            # 裙边图的磨顺修正只在离开中线后生效：横线在脸颊（x≥.1）上，鼻侧的沟在 x<.06，那里要保留没磨过的裙边去填沟
            wx = _smoothstep((np.abs(xs)[:, None] - _mx) / P.get("_sk_mw", .04))
            Sr = S0 + (Sr - S0) * wx
        def _fill_only(sm, raw, eps):
            # 磨顺只许“填”不许“削”：取磨后和磨前里更往外（更负）的那个，用光滑的软取小（两者相等时正好等于原值，不引入偏移）
            d = .5 * (sm - raw)
            return .5 * (sm + raw) - (np.sqrt(d * d + eps * eps) - eps)
        # 试过：全体扫描变差 42（只裙边图）/182（两张图）个样本，软取小在脸颊上造出新起伏，默认关（经验库 9l）
        if P.get("_sk_env", 0) > 0:
            Sr = _fill_only(Sr, S0, P["_sk_env"])
        if P.get("_rel_env", 0) > 0:
            Rr = _fill_only(Rr, R0, P["_rel_env"])
        R0 = R0 + S0; Rr = Rr + Sr; soft = soft + soft2
        # 原来的软形体照旧加；只把“磨后 − 磨前”作为修正，加在每一列的脸面附近。
        # 不磨时修正 = 0，和旧版逐体素一致（以前整张图沿 z 均匀加回 + 除以前脸权重，消融“合并不磨”几何分掉到 8.1）
        near = np.exp(-((Z - zf2[:, :, None]) / .06) ** 2)
        sdf += soft + (Rr - R0)[:, :, None] * near
    else:
        sdf += soft + soft2
    del soft, soft2
    # 嘴（全部按老师的头实测，宽度都跟嘴宽参数等比，老师 = 0.048）：
    #  · 嘴缝：中间最深，±0.035 内快速变浅，再拖一条淡尾巴到 ±0.08；嘴角比中间低一点（嘟嘴感）
    #  · 上唇：一条宽而低的横脊，在嘴缝上方 0.015，两侧抬高到 0.028（弧形）
    #  · 下唇：窄（半宽 ≈0.042），在嘴缝下方 0.021
    #  · 下唇下面一道浅沟
    m = P["mouth_h"]; sc = P["mouth_w"] / .048
    _mz = 0.0 if P.get("_no_mouth") else 1.0                      # 对照实验：关掉嘴
    ax_ = np.abs(X) / sc
    line = m + P["smile"] * np.clip(ax_ / .06, 0, 1.4) ** 2
    prof = .7 * np.exp(-(ax_ / .034) ** 2) + .3 * np.exp(-(ax_ / .075) ** 2)
    sdf += _mz * P["mouth_d"] * np.exp(-((Hh - line) / .0042) ** 2) * prof * fz
    hu = line + P.get("_up_dh", .015) + P.get("_lip_arc", .013) * _smoothstep((ax_ - .035) / .03)
    # 上唇改成宽而缓的鼓包（高度 σ .009→.016，老师实测上唇从嘴缝上方 .010 到 .030 都差不多高）、横向收窄 .09→.06：
    # 窄的上唇上沿陡降，在嘴上方多出一条暗线 = “直双线”（成年男性嘴宽 ×1.33 后最明显）。横向不收窄的话上唇两侧（随唇弧抬高）
    # 伸进鼻侧 x .05～.07 带，全体扫描鼻侧凹陷均值 1.63→1.78；收到 .07 时 1.61→1.66，收到 .06 时逐样本中性、变差 0（经验库 9n）
    up = np.exp(-((Hh - hu) / P.get("_up_sh", .016)) ** 2) * _smoothstep((Hh - line) / .006)
    sdf -= _mz * P.get("_up_a", .0042) * up * np.exp(-(ax_ / P.get("_up_w", .06)) ** 4) * fz
    sdf -= _mz * .005 * np.exp(-((Hh - (m - .021)) / .0075) ** 2) * np.clip(1 - (ax_ / .042) ** 2, 0, None) * fz
    sdf += _mz * .0025 * np.exp(-((Hh - (m - .043)) / .008) ** 2) * np.exp(-(ax_ / .04) ** 2) * fz
    # 下巴底和下颌底局部抛光：这里是放样截面最扁、最容易出棱的地方（裁判每轮都提“下颌底硬棱”）
    pol = (_smoothstep((.22 - Hh) / .12) * _smoothstep((c - .02 - Z) / .06)).astype(np.float32)
    # 下巴底（正面看的下巴下缘两角）：宽下巴时这里是一圈硬角（扫描热点“下巴·棱”182 次，和下巴宽相关）
    # 下巴角抛光拉高到 h<.12、半径 .014→.025（经验库 9m）：热点在 x≈.10～.15、h≈.04～.06，原来 .075 的抛光过渡带正好落在热点上。
    # 全体 332 样本：几何分 9.28→9.40、<8 分 22→8、变好 77 变差 0；下巴起伏均值 2.25→2.03×老师
    _ph = P.get("_pol_h", .12)
    _corner = _smoothstep((_ph - Hh) / (.6 * _ph)) * _smoothstep((np.abs(X) - P.get("_pol_x0", .03)) / .04)
    if P.get("_pol_mouth", 0):
        # 嘴区（嘴唇、嘴角、人中两侧）不磨：抛光拉高后会把下唇和上唇两侧磨软（全体扫描：嘴/下唇起伏 1.19→1.30、鼻侧凹陷 1.33→1.46）
        _mz_ = np.exp(-((np.abs(X) / (1.6 * P["mouth_w"] + .02)) ** 4 + ((Hh - P["mouth_h"] - .005) / .035) ** 4))
        _corner = _corner * (1 - _mz_)
    pol = np.maximum(pol, _corner.astype(np.float32))
    # 大面抛光（脸颊、太阳穴、额头）：几个高斯形体（中线差、裙边、婴儿肥、眼窝）的尾巴在 x≈.12～.16 叠加，
    # 斜率来回小波动，掠射光下像横纹（经验库 9g）。像 ZBrush 里对大面 Polish 一下；五官区（中线附近、眼窝、嘴）不磨。
    cp = P.get("_cheek_pol", 0.0)     # 试过：对斜率波动和横线几乎没影响（经验库 9g），默认关
    if cp > 0:
        away_mid = _smoothstep((np.abs(X) - .07) / .05)                                   # 离开中线
        away_eye = 1 - np.exp(-(((np.abs(X) - P["eye_x"]) / .07) ** 2 + ((Hh - P["eye_h"]) / .055) ** 2))
        band = _smoothstep((Hh - (P["mouth_h"] + .02)) / .05) * _smoothstep((.75 - Hh) / .1)
        cheek = (cp * .8 * away_mid * away_eye * band * _smoothstep((Z - c + .02) / .05)).astype(np.float32)
        pol = np.maximum(pol, cheek)
        pol_sig = np.where(cheek > 0, 1.0, 1.0)
    if P.get("_inj_line", 0) > 0:
        # 只给视觉裁判校准用的人造缺陷（默认关）：脸颊上一道横向浅沟，深度 _inj_line、高度 _inj_h
        sdf += P["_inj_line"] * np.exp(-((Hh - P.get("_inj_h", .24)) / .006) ** 2) * _smoothstep((np.abs(X) - .06) / .03) * fz
    if P.get("_no_polish"): pol = pol * 0
    sdf = sdf * (1 - pol) + ndimage.gaussian_filter(sdf, P.get("_pol_sig", .025) / vs) * pol
    sdf = ndimage.gaussian_filter(sdf, 0.8 * 0.004 / vs if vs < .004 else 0.8)
    return sdf, (xs[0], hs[0], zs[0]), vs


METHOD = "template"      # "template"=老师模板变形（12-13 起默认，headgen_template.py）；"field"=旧的隐式场


def generate(P, vs=0.004, smooth=10, method=None):
    """生成网格（单位 H，下巴尖在 h=0）。
    模板法：vs ≤ .0045（导出）用 40 万面模板，否则用 8 万面预览模板；smooth 不用。"""
    if (method or METHOD) == "template":
        import headgen_template as ht
        return ht.generate(P, fine=vs <= .0045)
    sdf, org, vs = build_field(P, vs)
    v, f, _, _ = measure.marching_cubes(sdf, 0.0, spacing=(vs, vs, vs))
    v += np.array(org)
    m = trimesh.Trimesh(v, f[:, ::-1], process=True)
    parts = m.split(only_watertight=False)
    if len(parts) > 1:
        m = max(parts, key=lambda s: len(s.faces))
    if m.volume < 0:
        m.invert()
    if smooth:
        trimesh.smoothing.filter_taubin(m, iterations=smooth)
    # 光顺会把头顶和下巴尖各磨掉约 0.5%：上下拉回，保证头高正好 = 1（导出时 = 设定的 mm）
    v = m.vertices.copy(); lo, hi = v[:, 1].min(), v[:, 1].max()
    v[:, 1] = (v[:, 1] - lo) / (hi - lo); m.vertices = v
    return m


def to_units(m, head_size=1.0):
    """把单位 H 的网格缩放到指定头高（mm 或任意单位），下巴尖在 y=0，x 居中。"""
    m = m.copy()
    m.vertices = m.vertices * head_size
    return m


def measure_head(m):
    """对生成/外部的头做和参数卡一致的测量（输入单位任意，按头高归一）。"""
    V = m.vertices
    bot, top = V[:, 1].min(), V[:, 1].max(); H = top - bot
    Vn = (V - [0, bot, 0]) / H
    W = np.ptp(Vn[:, 0]); D = np.ptp(Vn[:, 2])
    nose = Vn[Vn[:, 2].argmax()]; chin = Vn[Vn[:, 1].argmin()]
    def width(h):
        k = Vn[np.abs(Vn[:, 1] - h) < .004]
        return np.ptp(k[:, 0]) / W if len(k) else np.nan
    return {"头宽/头高": W, "头深/头高": D, "鼻尖高度": nose[1], "下巴后缩": nose[2] - chin[2],
            "下巴宽(5%)": width(.05), "下颌宽(15%)": width(.15), "脸颊宽(30%)": width(.30)}

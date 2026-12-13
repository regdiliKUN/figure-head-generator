# -*- coding: utf-8 -*-
"""视觉裁判：本地 Ollama 看图模型（默认 qwen3.8:27b）评头雕渲染图。

两种用法：
  critique(P, ...)  → 打分 + 问题清单（固定词表：部位 + 问题），每条问题直接映射到参数和方向
  compare(PA, PB)   → 二选一（左右各评一次抵消位置偏好，不一致算平）
只评“形体”：没有头发、没有眼睛涂装，是灰模。
"""
import base64, io, json, os, re, time
import numpy as np
import urllib.request, urllib.error
from PIL import Image, ImageDraw, ImageFont

import headgen_core as hc
from headgen_render import render_many

HERE = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = r"I:/claude code/aesthetic_judge/config.json"     # 复用审美裁判的引擎设置（只读）
VIEWS = [(0, 0), (90, 0), (35, 8), (0, -50)]
VIEW_NAMES = ["正面", "侧面", "四分之三", "仰视"]
FONT = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)

# --------------------------------------------------------------------------
# 问题词表 → 参数调整（方向 × 每级步长占参数范围的比例）
# --------------------------------------------------------------------------
ISSUES = {
    "下巴": {"太宽": {"chin_w": -1}, "太尖": {"chin_w": +1}, "太突出": {"chin_back": +1},
             "太缩": {"chin_back": -1}, "太长": {"mouth_h": -1, "nose_h": -.6}, "太短": {"mouth_h": +1, "nose_h": +.6},
             "底下太厚": {"chin_drop": -1}, "底下太薄": {"chin_drop": +1}},
    "脸颊": {"太鼓": {"babyfat": -1, "cheek_w": -.5}, "太瘪": {"babyfat": +1, "cheek_w": +.5},
             "太宽": {"cheek_w": -1}, "太窄": {"cheek_w": +1}},
    "下颌": {"太方": {"jaw_w": -1, "jaw_angle": +1}, "太窄": {"jaw_w": +1}, "太宽": {"jaw_w": -1},
             "下颌底太空": {"jaw_under": +1}, "下颌底太坠": {"jaw_under": -1}},
    "脸面": {"太平": {"face_depth": +1}, "太尖": {"face_depth": -1, "v_face": -.6},
             "下半脸太圆": {"v_face": +1}, "下半脸太尖": {"v_face": -1}},
    "额头": {"面积太大": {"eye_h": +.6, "nasion_h": +.6, "nose_h": +.4, "mouth_h": +.3},
             "面积太小": {"eye_h": -.6, "nasion_h": -.6, "nose_h": -.4, "mouth_h": -.3},
             "太突": {"forehead_back": +1, "forehead_full": -.6}, "太平": {"forehead_full": +1, "forehead_back": -.5}},
    "头型": {"太宽": {"width": -1}, "太窄": {"width": +1}, "后脑太大": {"depth": -1}, "后脑太小": {"depth": +1},
             "最宽处太低": {"widest_h": +1}, "最宽处太高": {"widest_h": -1}},
    "眼窝": {"太深": {"eye_d": -1}, "太浅": {"eye_d": +1}, "位置太高": {"eye_h": -1}, "位置太低": {"eye_h": +1},
             "间距太宽": {"eye_x": -1}, "间距太窄": {"eye_x": +1}, "太大": {"eye_size": -1}, "太小": {"eye_size": +1},
             "眉弓太重": {"brow": -1}},
    "鼻子": {"太大": {"nose_p": -1, "nose_w": -.6}, "太小": {"nose_p": +1}, "太挺太突出": {"nose_p": -1, "nose_up": +.4},
             "位置太高": {"nose_h": -1}, "位置太低": {"nose_h": +1},
             "太翘": {"nose_up": -1}, "太塌": {"nose_up": +.6, "nose_p": +.5}, "太宽": {"nose_w": -1}, "太尖细": {"nose_w": +1}},
    "嘴": {"太宽": {"mouth_w": -1}, "太窄": {"mouth_w": +1}, "位置太高": {"mouth_h": -1}, "位置太低": {"mouth_h": +1},
           "太突": {"lip": -1, "philtrum": -.6}, "太瘪": {"lip": +1, "philtrum": +.6}, "嘴缝太深": {"mouth_d": -1},
           "嘴缝太浅": {"mouth_d": +1}},
}
STEP = .06            # 每级调整 = 参数范围的 6%


def issues_to_delta(problems, P, scale=1.0):
    """把问题清单换成参数增量（同一参数多条问题会累加）"""
    delta = {}
    for pr in problems:
        part, iss = pr.get("部位"), pr.get("问题")
        lvl = float(np.clip(pr.get("程度", 1), 1, 3))
        for k, sgn in ISSUES.get(part, {}).get(iss, {}).items():
            lo, hi = hc.RANGES[k]
            delta[k] = delta.get(k, 0) + sgn * lvl * STEP * (hi - lo) * scale
    newP = dict(P)
    for k, dv in delta.items():
        newP[k] = P[k] + dv
    return hc.clamp(newP), delta


# --------------------------------------------------------------------------
# 渲染
# --------------------------------------------------------------------------
def sheet(P, size=360, label=None, mesh=None):
    m = mesh if mesh is not None else hc.generate(P, vs=.006, smooth=8)
    ims = render_many(m, VIEWS, size, np.array([0, .5, -.07]), 1.1)
    img = np.concatenate([np.concatenate(ims[:2], 1), np.concatenate(ims[2:], 1)], 0)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    for i, n in enumerate(VIEW_NAMES):
        d.text(((i % 2) * size + 8, (i // 2) * size + 4), n, fill=(90, 90, 90), font=FONT)
    if label:
        d.text((8, size * 2 - 34), label, fill=(20, 20, 20), font=ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 28))
    return im


def teacher_sheet(size=360):
    path = os.path.join(HERE, "judge_ref_teacher.png")
    if os.path.exists(path):
        return Image.open(path)
    import trimesh
    T = trimesh.load(r"D:/Desktop/head_practice/老师改的头.obj", process=False)
    V = (T.vertices - [0, T.vertices[:, 1].min(), 0]) / np.ptp(T.vertices[:, 1])
    m = trimesh.Trimesh(V, T.faces, process=False)
    im = sheet(None, size, "参照：老师改的头", mesh=m)
    im.save(path)
    return im


def _jpeg(im, q=88):
    b = io.BytesIO(); im.convert("RGB").save(b, "JPEG", quality=q); return b.getvalue()


# --------------------------------------------------------------------------
# 调模型
# --------------------------------------------------------------------------
def _cfg():
    try:
        c = json.load(open(CFG_PATH, encoding="utf8"))
        return c.get("ollama_url", "http://127.0.0.1:11434"), c.get("ollama_model", "qwen3.8:27b")
    except Exception:
        return "http://127.0.0.1:11434", "qwen3.8:27b"


def _parse_json(t):
    t = re.sub(r"^```(json)?|```$", "", t.strip(), flags=re.M).strip()
    i, j = t.find("{"), t.rfind("}")
    return json.loads(t[i:j + 1])


def ask(system, user, images, temperature=.2, retries=2):
    url, model = _cfg()
    body = {"model": model, "stream": False, "keep_alive": "20m", "think": False, "format": "json",
            "options": {"temperature": temperature, "num_ctx": 16384},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user, "images": [base64.b64encode(b).decode() for b in images]}]}
    last = None
    for _ in range(retries + 1):
        try:
            req = urllib.request.Request(url + "/api/chat", data=json.dumps(body).encode("utf8"),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=900) as r:
                    data = json.loads(r.read().decode("utf8"))
            except urllib.error.HTTPError as he:
                txt = he.read().decode("utf8", "ignore")
                if he.code == 400 and "think" in txt and "think" in body:
                    body.pop("think", None); continue
                raise
            return _parse_json(data["message"]["content"])
        except Exception as e:
            last = e; time.sleep(2)
    raise RuntimeError(f"视觉裁判调用失败：{last}")


SYSTEM = """你是资深的二次元手办原型师和头雕审稿人，给 3D 打印用的手办头雕灰模提意见。
要求：
1. 只评形体（比例、轮廓、面与面的过渡）。这是灰模：没有头发、没有画眼睛，眼睛之后用贴纸，不要因为没眼睛、没头发扣分。
2. 严格、具体，不说客套话。每条问题都要写清在哪个视图、什么位置看到的。没有把握的不要写。
3. 不允许回答“没有问题”：至少指出最明显的 2 条。
4. 只用给定的词表描述问题，方便程序自动修改参数。"""

def _vocab():
    return "\n".join(f"- {part}：{'、'.join(v.keys())}" for part, v in ISSUES.items())


def critique(P, target="少女", with_reference=True, img=None):
    im = img or sheet(P, label=f"待评：{target}")
    imgs = [_jpeg(im)]
    ref_note = ""
    if with_reference:
        imgs.insert(0, _jpeg(teacher_sheet()))
        ref_note = ("第 1 张是参照（老师修改过的少女头，形体过渡和精致度是标杆；年龄不同时比例不必照抄）。"
                    "第 2 张是待评的头。只评第 2 张。\n")
    user = f"""{ref_note}目标角色：{target}。四个视图：正面、侧面、四分之三、仰视。

请给待评的头打分（1～10，10=可以直接拿去开模；6=能看但明显业余；4 以下=难看）：
- 整体比例、正面轮廓、侧面轮廓、五官位置与形状、表面过渡（有没有拉扯感、折痕、凹坑、横向棱）、符合目标年龄样貌

然后列出问题，每条：部位、问题（只能从下面词表选）、程度（1 轻 / 2 中 / 3 重）、依据（哪个视图哪个位置）。
词表：
{_vocab()}
另外，表面过渡上的毛病（拉扯感、折痕、凹坑、棱）如果词表表达不了，写进“表面问题”，用一句话描述位置。

只输出 JSON：
{{"分数": {{"整体比例": n, "正面轮廓": n, "侧面轮廓": n, "五官": n, "表面过渡": n, "符合目标": n}},
 "总分": n, "问题": [{{"部位": "...", "问题": "...", "程度": n, "依据": "..."}}],
 "表面问题": ["..."], "一句话": "..."}}"""
    t = time.time()
    res = ask(SYSTEM, user, imgs)
    res["_用时"] = round(time.time() - t, 1)
    # 过滤掉不在词表里的问题
    ok, bad = [], []
    for p in res.get("问题", []):
        (ok if p.get("问题") in ISSUES.get(p.get("部位"), {}) else bad).append(p)
    res["问题"] = ok; res["_词表外"] = bad
    return res


def compare(PA, PB, target="少女", imA=None, imB=None):
    """返回 'A' / 'B' / '平'，以及两次的理由。左右各评一次。"""
    imA = imA or sheet(PA); imB = imB or sheet(PB)
    def one(left, right, lname, rname):
        w, h = left.size
        canvas = Image.new("RGB", (w * 2 + 20, h + 50), (255, 255, 255))
        canvas.paste(left, (0, 50)); canvas.paste(right, (w + 20, 50))
        d = ImageDraw.Draw(canvas); f = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 32)
        d.text((w // 2 - 20, 6), "左", fill=(0, 0, 0), font=f); d.text((w + 20 + w // 2 - 20, 6), "右", fill=(0, 0, 0), font=f)
        user = f"""左右两个都是同一类二次元手办头雕灰模（目标：{target}），各有正面、侧面、四分之三、仰视。
只看形体（比例、轮廓、面的过渡、有没有拉扯感），不考虑头发和眼睛涂装。
哪一个更好看、更接近可以开模的专业头雕？必须选一个，除非真的看不出差别。
只输出 JSON：{{"更好": "左" 或 "右" 或 "差不多", "理由": "一句话，说具体位置", "把握": 1-3}}"""
        r = ask(SYSTEM, user, [_jpeg(canvas)])
        pick = r.get("更好", "差不多")
        win = lname if pick == "左" else rname if pick == "右" else "平"
        return win, r
    w1, r1 = one(imA, imB, "A", "B")
    w2, r2 = one(imB, imA, "B", "A")
    winner = w1 if w1 == w2 else "平"
    return winner, [r1, r2]


if __name__ == "__main__":
    import sys
    age = sys.argv[1] if len(sys.argv) > 1 else "Q版/幼儿"; style = sys.argv[2] if len(sys.argv) > 2 else "圆脸可爱"
    P = hc.make_preset(age, style)
    r = critique(P, f"{age}·{style}")
    print(json.dumps(r, ensure_ascii=False, indent=1))
    newP, d = issues_to_delta(r["问题"], P)
    print("建议调整：", {hc.LABELS[k]: round(v, 4) for k, v in d.items()})

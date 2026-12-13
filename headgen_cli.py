# -*- coding: utf-8 -*-
"""命令行：批量/脚本化生成（给本地 AI 流水线、批量出图用）

例：
  python headgen_cli.py --age 成年男性 --style 方脸硬朗 --size 32 -o 男.stl
  python headgen_cli.py --params 参数.json -o a.obj --preview a.png
  python headgen_cli.py --set eye_h=0.36 --set chin_w=0.3 -o b.stl
  python headgen_cli.py --list                       # 列出预设和参数
  python headgen_cli.py --measure 某个头.obj          # 量一个外部的头（STL/OBJ）
"""
import argparse, json, sys
import numpy as np
import headgen_core as hc


def main():
    ap = argparse.ArgumentParser(description="手办头雕生成器（命令行）")
    ap.add_argument("--age", default="少女（老师版）"); ap.add_argument("--style", default="标准")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--params", help="参数 json（界面里“保存参数”存的文件）")
    ap.add_argument("--set", action="append", default=[], help="单独改某个参数 key=value")
    ap.add_argument("--size", type=float, default=30, help="头高 mm")
    ap.add_argument("--vs", type=float, default=.004, help="体素大小（头高的比例），越小越细")
    ap.add_argument("-o", "--out"); ap.add_argument("--preview", help="另存四视图 png")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--measure")
    a = ap.parse_args()

    if a.list:
        print("年龄段：", "、".join(hc.AGES)); print("样貌：", "、".join(hc.STYLES)); print("参数：")
        for k, lab, d, lo, hi, g, desc in hc.PARAMS:
            print(f"  {k:14s} {lab:8s} 默认 {d:<7} 范围 {lo}～{hi}  [{g}] {desc}")
        return
    if a.measure:
        import trimesh
        for k, v in hc.measure_head(trimesh.load(a.measure, force="mesh")).items():
            print(f"{k}: {v:.3f}")
        return

    p = hc.make_preset(a.age, a.style, a.strength)
    if a.params:
        d = json.load(open(a.params, encoding="utf8")); p.update(d.get("参数", d))
    for kv in a.set:
        k, v = kv.split("="); p[k.strip()] = float(v)
    p = hc.clamp(p)
    m = hc.generate(p, vs=a.vs)
    if a.preview:
        from headgen_render import render_sheet
        from PIL import Image
        Image.fromarray(render_sheet(m, 400)).save(a.preview)
    if a.out:
        hc.to_units(m, a.size).export(a.out)
        print(f"已导出 {a.out}：{len(m.faces)} 面，封闭={m.is_watertight}，头高 {a.size} mm")


if __name__ == "__main__":
    main()

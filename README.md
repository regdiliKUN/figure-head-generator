# 手办头雕生成器

**中文** | [English](README.en.md) | [日本語](README.ja.md)

参数化生成二次元手办头雕（Windows 桌面工具）：选年龄段（Q版/儿童/少女/少年/成年女性/成年男性）和样貌，拖滑杆调 30 多个比例/五官参数，导出可打印的 STL/OBJ。

![新旧算法对比：每行左 3 为新版（模板变形），右 3 为旧版（隐式场）](docs/compare_new_old.jpg)

**下载（Windows 64 位，免装 Python）**：[Releases](https://github.com/regdiliKUN/figure-head-generator/releases/latest) 里下 `FigureHeadGenerator_v*_win64.zip`，解压后双击 `头雕生成器.exe`。

> 模板头：template_teacher.npz 由作者课程老师修改的二次元头雕减面而来（make_template.py 生成）。

**12-13 起默认用「老师模板变形法」**（headgen_template.py）：以老师雕好的头为模板，参数只驱动光滑变形，表面质量和老师原件一样；
预览 8 万面约 0.05 秒，导出 40 万面。旧的隐式场算法保留（界面“生成方式/网格”里选“旧算法（对照）”，代码 method="field"）。
- 模板来源 D:\Desktop\head_practice\老师改的头.obj；换模板：python make_template.py 新的头.obj（生成 template_teacher.npz，打包时一起带上）
- 新旧对比：诊断脚本\模板法_终版_新旧对比.png；原理和踩过的坑：修复经验库.md 第〇节

双击「启动.bat」打开界面：选年龄段和样貌 → 套用预设 → 拖滑杆微调 → 导出 STL/OBJ（设定头高 mm）。

- 参数含义、年龄/样貌怎么调：参数手册.md
- 算法原理和精度：算法说明.md
- 命令行：python headgen_cli.py --list / --age 成年男性 --style 方脸硬朗 --size 32 -o 男.stl
- 预设效果：预设一览_年龄.png、预设一览_样貌.png

需要：Python 3 + numpy scipy scikit-image trimesh PySide6 pillow

## 打包（exe）
- 成品：I:\claude code\头雕生成器_打包\发布\头雕生成器\头雕生成器.exe（约 250 MB，onedir，不用装 Python），桌面有快捷方式「手办头雕生成器」
- 重新打包：cd I:\claude code\头雕生成器_打包 后运行 python -m PyInstaller --noconfirm --distpath 发布 头雕生成器.spec
- spec 里排除了 trimesh 的可选依赖（vtk、cupy、nvidia 等），否则 795 MB
- 验证：头雕生成器.exe --selftest 结果.txt（配合环境变量 QT_QPA_PLATFORM=offscreen 可离屏跑），最后一行 OK 即通过

## 裁判
- 界面右下「裁判打分」「裁判自动修正」，需要本地 Ollama（qwen3.8:27b）在运行
- 命令行：python judge_loop.py --age Q版/幼儿 --style 圆脸可爱 --rounds 4
- 只测表面：python judge_geom.py 年龄段 样貌
- 原理和局限：算法说明.md「裁判」一节

## 体检和防回归（12-10 加）
- 改完算法必跑：python tests_regression.py（约 1 分钟，全部通过才算没退步）
- 大改：python sweep.py 名字 200 → python compare_sweeps.py 基线名 名字
- 外观大改：python vlm_audit.py 旧代码.py 扫描名（视觉裁判盲比 + 会诊最差样本）
- 踩过的坑和通用规律：修复经验库.md
- 扫描结果\基线_修三处前 是修复前的基线，可一直拿来对比

## 诊断脚本
- 诊断脚本\鼻嘴截面对比老师.py：鼻子几个高度的横截面、嘴部去大形后的起伏，和老师的头对比
- 诊断脚本\脸颊横线检测.py：脸颊竖剖面的最大折点（横线），带对照实验开关
- closeup.py：鼻嘴下颌特写，上排老师
- 诊断脚本\掠射光特写.py：光从正上方斜照，放大水平起伏（注意：快速渲染放大后会出方块假象，要用剖面数字复核）
- 诊断脚本\脸颊斜率来回量.py：正对脸颊的竖/横剖面斜率来回波动量，和老师比
- judge_bands.py：贯穿脸颊的横线检测（只看 x=.10～.16 的正对脸颊列，老师 0.2～0.5 段为 41）
- ablation.py：全体消融，同一批样本每个改动单独开关，最终判决用这个

## 许可证

GPL-3.0（见 LICENSE）：可以免费使用、修改和转发；修改后的版本如果发布，也必须用 GPL-3.0 开源并公开源代码。模板数据 template_teacher.npz 同样按此许可证发布。

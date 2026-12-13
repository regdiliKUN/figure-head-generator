# Figure Head Generator

[中文](README.md) | **English** | [日本語](README.ja.md)

A Windows desktop tool that generates anime-style figure heads from parameters. Pick an age group (chibi / child / girl / boy / adult woman / adult man) and a face style, fine-tune 30+ proportion and facial-feature sliders, and export a printable STL/OBJ at a chosen head height (mm).

![Old vs new: in each row, left 3 = new template-deform method, right 3 = old implicit-field method](docs/compare_new_old.jpg)

**Download (Windows 64-bit, no Python needed):** get `FigureHeadGenerator_v*_win64.zip` from [Releases](https://github.com/regdiliKUN/figure-head-generator/releases/latest), unzip, run `头雕生成器.exe`.

## How it works (since 2026-12-13)

The default method deforms a hand-sculpted template head (`template_teacher.npz`, decimated from an anime head sculpt revised by the author's course teacher). Parameters only drive smooth spatial deformations, so the surface quality is the sculpt's own:

- Feature heights (chin / mouth / nose tip / nasion / crown) are aligned with a smooth monotone height map; width and depth are scaled per height.
- Eye sockets slide/scale/deepen on a front height map; mouth width, corner lift and slit depth are direct spatial warps; brow / cheekbone / baby fat / jaw angle are smooth bumps.
- All deformations depend on position only (never on vertex normals), which keeps the mesh free of folds.
- Default parameters reproduce the template exactly; the 400k-face export deviates from the original sculpt by 0.0007 % of head height on average. Preview: ~0.05 s (80k faces).

The older implicit-field generator is kept for comparison (UI: "旧算法（对照）", code: `method="field"`).

## Run

- GUI: `python app.py` (or `启动.bat`)
- CLI: `python headgen_cli.py --list` / `python headgen_cli.py --age 成年男性 --style 方脸硬朗 --size 32 -o head.stl`
- Requirements: Python 3, numpy, scipy, scikit-image, trimesh, PySide6, pillow (fast_simplification only for rebuilding the template)
- Use your own template head: `python make_template.py your_head.obj` (closed mesh, Y up, face toward +Z)

## Checks

- `python tests_regression.py` — structure (watertight, nose tip frontmost, measured proportions match parameters, no folds), geometry score vs. the template, cheek horizontal-line detector; ~20 s
- `python sweep.py NAME 200` — presets + every parameter at both extremes + 200 random combinations

UI and docs are in Chinese. Lessons learned while building it: `修复经验库.md` (section 0 covers the template method).

## License

GPL-3.0 (see LICENSE): free to use, modify and redistribute; any distributed modified version must also be released under GPL-3.0 with its source code. The template data template_teacher.npz is released under the same license.

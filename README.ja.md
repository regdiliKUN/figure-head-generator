# フィギュア頭部ジェネレーター

[中文](README.md) | [English](README.en.md) | **日本語**

パラメーターからアニメ調フィギュアの頭部を生成する Windows デスクトップツールです。年齢層（ちびキャラ／子ども／少女／少年／成人女性／成人男性）と顔立ちを選び、30 以上の比率・パーツのスライダーで調整して、指定した頭の高さ（mm）で印刷用 STL/OBJ を書き出せます。

![新旧比較：各行の左 3 つが新方式（テンプレート変形）、右 3 つが旧方式（陰関数場）](docs/compare_new_old.jpg)

**ダウンロード（Windows 64 ビット、Python 不要）**：[Releases](https://github.com/regdiliKUN/figure-head-generator/releases/latest) から `FigureHeadGenerator_v*_win64.zip` を取得し、解凍して `头雕生成器.exe` を実行。

## 仕組み（2026-12-13 以降）

既定の方式は、手で造形したテンプレート頭部（`template_teacher.npz`。作者の授業の先生が修正したアニメ頭部の造形を減面したもの）を変形します。パラメーターは滑らかな空間変形だけを動かすので、表面の品質は元の造形そのままです。

- あご／口／鼻先／鼻根／頭頂の高さを滑らかな単調マップで合わせ、高さごとに幅と奥行きを拡大縮小
- 目のくぼみは正面ハイトマップ上でスライド・拡大・深さ調整、口の幅・口角・口の切れ込みは直接の空間変形、眉弓・頬骨・ほっぺ・えらは滑らかな膨らみ
- すべての変形は位置だけに依存し（頂点法線は使わない）、メッシュの折れ返しを防ぐ
- 既定パラメーターではテンプレートと完全に一致。40 万面の書き出しと元の造形の差は平均で頭の高さの 0.0007 %。プレビュー約 0.05 秒（8 万面）

旧方式（陰関数場）も比較用に残しています（画面の「旧算法（对照）」、コードでは `method="field"`）。

## 実行

- GUI：`python app.py`（または `启动.bat`）
- CLI：`python headgen_cli.py --list` ／ `python headgen_cli.py --age 成年男性 --style 方脸硬朗 --size 32 -o head.stl`
- 必要なもの：Python 3、numpy、scipy、scikit-image、trimesh、PySide6、pillow（テンプレート作り直しには fast_simplification）
- 自分のテンプレート頭部を使う：`python make_template.py your_head.obj`（閉じたメッシュ、Y 上、顔は +Z 向き）

## チェック

- `python tests_regression.py`：構造（閉じている、鼻先が最前点、実測比率がパラメーターと一致、折れ返しなし）、テンプレート比の形状スコア、頬の横線検出。約 20 秒
- `python sweep.py 名前 200`：プリセット＋各パラメーターの両端＋ランダム 200 通り

画面と資料は中国語です。開発中に得た知見は `修复经验库.md`（第〇節がテンプレート方式）にあります。

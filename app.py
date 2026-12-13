# -*- coding: utf-8 -*-
"""手办头雕生成器 · 桌面界面（PySide6）"""
import sys, os, json, time, random, traceback
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QImage, QPixmap, QFont, QIcon
from PySide6.QtWidgets import (QApplication, QWidget, QMainWindow, QHBoxLayout, QVBoxLayout, QGridLayout,
                               QLabel, QSlider, QDoubleSpinBox, QComboBox, QPushButton, QGroupBox,
                               QScrollArea, QFileDialog, QMessageBox, QSpinBox, QSizePolicy, QPlainTextEdit)
import headgen_core as hc
from headgen_render import render, render_many

APP_DIR = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(APP_DIR, "导出")
VIEWS = [("正面", 0, 0), ("侧面", 90, 0), ("四分之三", 35, 8), ("仰视", 0, -55)]
# 12-13 起用老师模板变形：预览固定 8 万面、导出固定 40 万面（和老师原件偏差 0.0007% 头高）。
# “旧算法”= 以前的隐式场（体素），只留作对照
PREVIEW_VS = {"标准": .008, "旧算法（对照）": -.008}
EXPORT_VS = {"40 万面（老师原件精度）": .004, "旧算法 约 40 万面（对照）": -.003}


def _gen(params, vs, smooth):
    if vs < 0:
        return hc.generate(params, vs=-vs, smooth=smooth, method="field")
    return hc.generate(params, vs=vs, smooth=smooth)


class Worker(QThread):
    done = Signal(object, float, object)     # 图像, 用时, 网格
    failed = Signal(str)

    def __init__(self, params, vs, size):
        super().__init__(); self.params = dict(params); self.vs = vs; self.size = size

    def run(self):
        try:
            t = time.time()
            m = _gen(self.params, self.vs, 6)
            c = np.array([0, .5, -.07]); s = 1.1
            ims = render_many(m, [(y, p) for _, y, p in VIEWS], self.size, c, s)
            img = np.concatenate([np.concatenate(ims[:2], 1), np.concatenate(ims[2:], 1)], 0)
            self.done.emit(img, time.time() - t, m)
        except Exception:
            self.failed.emit(traceback.format_exc())


class JudgeWorker(QThread):
    """裁判：mode='score' 只评一次；mode='fix' 跑修正循环"""
    line = Signal(str); done = Signal(object); failed = Signal(str)

    def __init__(self, params, target, mode, rounds=4):
        super().__init__(); self.params = dict(params); self.target = target; self.mode = mode; self.rounds = rounds

    def run(self):
        try:
            if self.mode == "score":
                import judge_vlm as jv, judge_geom as jg
                self.line.emit("几何裁判…")
                ref = jg.teacher_reference()
                m = hc.generate(self.params, vs=.006, smooth=6); g = jg.analyze(m, self.params, ref)
                self.line.emit(f"几何分 {g['几何分']}（相对老师：{g['相对老师']}）")
                for h in g["热点"][:4]:
                    self.line.emit(f"    · {h['区域']} {h['类型']}")
                self.line.emit("视觉裁判看图中（约 20 秒）…")
                r = jv.critique(self.params, self.target, img=jv.sheet(self.params, label=f"待评：{self.target}", mesh=m))
                self.line.emit(f"总分 {r.get('总分')}  各项 {r.get('分数')}")
                self.line.emit(f"一句话：{r.get('一句话', '')}")
                for p in r["问题"]:
                    self.line.emit(f"    · {p['部位']}{p['问题']}（{p.get('程度', 1)}）—— {p.get('依据', '')}")
                for t in r.get("表面问题", []):
                    self.line.emit(f"    · 表面：{t}（参数改不了，属于算法问题）")
                self.done.emit(None)
            else:
                import judge_loop
                P, outdir, _ = judge_loop.run(self.params, self.target, self.rounds, log=self.line.emit)
                self.done.emit(P)
        except Exception:
            self.failed.emit(traceback.format_exc())


class ExportWorker(QThread):
    done = Signal(str); failed = Signal(str)

    def __init__(self, params, vs, size_mm, path):
        super().__init__(); self.params = dict(params); self.vs = vs; self.size = size_mm; self.path = path

    def run(self):
        try:
            m = _gen(self.params, self.vs, 10)
            m = hc.to_units(m, self.size)
            m.export(self.path)
            self.done.emit(f"已导出：{self.path}\n{len(m.vertices)} 顶点 / {len(m.faces)} 面，封闭={m.is_watertight}，头高 {self.size} mm")
        except Exception:
            self.failed.emit(traceback.format_exc())


class ParamRow(QWidget):
    changed = Signal()

    def __init__(self, key, label, lo, hi, desc):
        super().__init__()
        self.key, self.lo, self.hi = key, lo, hi
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        self.lab = QLabel(label); self.lab.setMinimumWidth(78); self.lab.setToolTip(desc)
        self.sl = QSlider(Qt.Horizontal); self.sl.setRange(0, 1000); self.sl.setToolTip(desc)
        self.sp = QDoubleSpinBox(); self.sp.setDecimals(3); self.sp.setRange(lo, hi)
        self.sp.setSingleStep((hi - lo) / 100); self.sp.setFixedWidth(78)
        lay.addWidget(self.lab); lay.addWidget(self.sl, 1); lay.addWidget(self.sp)
        self.sl.valueChanged.connect(self._from_slider); self.sp.valueChanged.connect(self._from_spin)
        self._lock = False

    def _from_slider(self, v):
        if self._lock: return
        self._lock = True; self.sp.setValue(self.lo + (self.hi - self.lo) * v / 1000); self._lock = False
        self.changed.emit()

    def _from_spin(self, v):
        if self._lock: return
        self._lock = True; self.sl.setValue(round((v - self.lo) / (self.hi - self.lo) * 1000)); self._lock = False
        self.changed.emit()

    def value(self): return self.sp.value()

    def set(self, v):
        self._lock = True
        self.sp.setValue(v); self.sl.setValue(round((v - self.lo) / (self.hi - self.lo) * 1000))
        self._lock = False

    def mark(self, diff):
        self.lab.setStyleSheet("color:#c0392b;font-weight:bold" if diff else "")


class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("手办头雕生成器")
        self.rows = {}; self.worker = None; self.pending = False; self.last_mesh = None
        self.ref = hc.make_preset()
        central = QWidget(); self.setCentralWidget(central)
        root = QHBoxLayout(central)

        # ---------- 左：参数 ----------
        left = QWidget(); lv = QVBoxLayout(left)
        g = QGroupBox("预设"); gl = QGridLayout(g)
        self.age = QComboBox(); self.age.addItems(list(hc.AGES)); self.age.setCurrentText("少女（老师版）")
        self.style = QComboBox(); self.style.addItems(list(hc.STYLES))
        self.strength = QSpinBox(); self.strength.setRange(0, 200); self.strength.setValue(100); self.strength.setSuffix(" %")
        b_apply = QPushButton("套用预设"); b_apply.clicked.connect(self.apply_preset)
        b_rand = QPushButton("随机微调"); b_rand.clicked.connect(self.randomize)
        gl.addWidget(QLabel("年龄段"), 0, 0); gl.addWidget(self.age, 0, 1)
        gl.addWidget(QLabel("样貌"), 1, 0); gl.addWidget(self.style, 1, 1)
        gl.addWidget(QLabel("样貌强度"), 2, 0); gl.addWidget(self.strength, 2, 1)
        gl.addWidget(b_apply, 3, 0); gl.addWidget(b_rand, 3, 1)
        tip = QLabel("红色参数名 = 与「少女（老师版）」不同。鼠标停在参数名上看说明。")
        tip.setWordWrap(True); tip.setStyleSheet("color:#666")
        lv.addWidget(g); lv.addWidget(tip)

        groups = {}
        for key, label, d, lo, hi, grp, desc in hc.PARAMS:
            if grp not in groups:
                box = QGroupBox(grp); box.setLayout(QVBoxLayout()); groups[grp] = box; lv.addWidget(box)
            r = ParamRow(key, label, lo, hi, desc); r.set(d); r.changed.connect(self.schedule)
            groups[grp].layout().addWidget(r); self.rows[key] = r
        lv.addStretch(1)
        sc = QScrollArea(); sc.setWidget(left); sc.setWidgetResizable(True); sc.setMinimumWidth(430)
        root.addWidget(sc)

        # ---------- 右：预览 + 导出 ----------
        right = QWidget(); rv = QVBoxLayout(right)
        self.view = QLabel("正在生成预览…"); self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(640, 640); self.view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.view.setStyleSheet("background:#ebebeb")
        rv.addWidget(self.view, 1)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("生成方式")); self.pq = QComboBox(); self.pq.addItems(list(PREVIEW_VS)); self.pq.setCurrentText("标准")
        self.pq.currentTextChanged.connect(self.schedule); bar.addWidget(self.pq)
        self.status = QLabel(""); bar.addWidget(self.status, 1)
        rv.addLayout(bar)
        ex = QGroupBox("导出"); el = QGridLayout(ex)
        self.size = QDoubleSpinBox(); self.size.setRange(5, 500); self.size.setValue(30); self.size.setSuffix(" mm"); self.size.setDecimals(1)
        self.eq = QComboBox(); self.eq.addItems(list(EXPORT_VS))
        b_stl = QPushButton("导出 STL"); b_stl.clicked.connect(lambda: self.export("stl"))
        b_obj = QPushButton("导出 OBJ"); b_obj.clicked.connect(lambda: self.export("obj"))
        b_save = QPushButton("保存参数"); b_save.clicked.connect(self.save_params)
        b_load = QPushButton("读取参数"); b_load.clicked.connect(self.load_params)
        b_png = QPushButton("保存预览图"); b_png.clicked.connect(self.save_png)
        el.addWidget(QLabel("头高（下巴到头顶）"), 0, 0); el.addWidget(self.size, 0, 1)
        el.addWidget(QLabel("网格"), 0, 2); el.addWidget(self.eq, 0, 3)
        el.addWidget(b_stl, 1, 0); el.addWidget(b_obj, 1, 1); el.addWidget(b_save, 1, 2); el.addWidget(b_load, 1, 3)
        el.addWidget(b_png, 2, 0)
        rv.addWidget(ex)
        jb = QGroupBox("裁判（本地看图模型 + 几何检查）"); jl = QGridLayout(jb)
        self.rounds = QSpinBox(); self.rounds.setRange(1, 10); self.rounds.setValue(4); self.rounds.setSuffix(" 轮")
        self.b_score = QPushButton("裁判打分"); self.b_score.clicked.connect(lambda: self.judge("score"))
        self.b_fix = QPushButton("裁判自动修正"); self.b_fix.clicked.connect(lambda: self.judge("fix"))
        self.jlog = QPlainTextEdit(); self.jlog.setReadOnly(True); self.jlog.setMaximumHeight(150)
        self.jlog.setPlaceholderText("需要本地 Ollama 在运行（qwen3.8:27b）。修正记录存在「裁判记录」文件夹。")
        jl.addWidget(self.b_score, 0, 0); jl.addWidget(self.b_fix, 0, 1); jl.addWidget(QLabel("最多"), 0, 2); jl.addWidget(self.rounds, 0, 3)
        jl.addWidget(self.jlog, 1, 0, 1, 4)
        rv.addWidget(jb)
        root.addWidget(right, 1)

        self.timer = QTimer(self); self.timer.setSingleShot(True); self.timer.timeout.connect(self.regenerate)
        self.img = None
        self.schedule()

    # ---------- 参数 ----------
    def params(self):
        return {k: r.value() for k, r in self.rows.items()}

    def set_params(self, p):
        p = hc.clamp(p)
        for k, r in self.rows.items(): r.set(p[k])
        self.schedule()

    def apply_preset(self):
        self.set_params(hc.make_preset(self.age.currentText(), self.style.currentText(), self.strength.value() / 100))

    def randomize(self):
        p = self.params()
        for k, (lo, hi) in hc.RANGES.items():
            p[k] += random.gauss(0, .06) * (hi - lo)
        self.set_params(p)

    # ---------- 预览 ----------
    def schedule(self):
        for k, r in self.rows.items(): r.mark(abs(r.value() - self.ref[k]) > 1e-6)
        self.timer.start(250)

    def regenerate(self):
        if self.worker and self.worker.isRunning():
            self.pending = True; return
        self.status.setText("生成中…")
        size = max(200, min(self.view.width(), self.view.height()) // 2 - 4)
        self.worker = Worker(self.params(), PREVIEW_VS[self.pq.currentText()], size)
        self.worker.done.connect(self.show_img); self.worker.failed.connect(self.show_err)
        self.worker.finished.connect(self._after)
        self.worker.start()

    def _after(self):
        if self.pending:
            self.pending = False; self.regenerate()

    def show_img(self, img, dt, mesh):
        self.img = np.ascontiguousarray(img); self.last_mesh = mesh
        h, w, _ = self.img.shape
        q = QImage(self.img.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.view.setPixmap(QPixmap.fromImage(q))
        self.status.setText(f"预览 {dt:.1f} 秒 · {len(mesh.faces)} 面 · 视图：正面 / 侧面 / 四分之三 / 仰视")

    def judge(self, mode):
        target = f"{self.age.currentText()}·{self.style.currentText()}"
        self.b_score.setEnabled(False); self.b_fix.setEnabled(False)
        self.jlog.appendPlainText(f"—— {'打分' if mode == 'score' else '自动修正'}：{target} ——")
        self.jw = JudgeWorker(self.params(), target, mode, self.rounds.value())
        self.jw.line.connect(self.jlog.appendPlainText)
        self.jw.done.connect(self._judge_done); self.jw.failed.connect(self._judge_fail); self.jw.start()

    def _judge_done(self, P):
        self.b_score.setEnabled(True); self.b_fix.setEnabled(True)
        if P is not None:
            self.set_params(P); self.jlog.appendPlainText("已把修正后的参数放回滑杆。")

    def _judge_fail(self, msg):
        self.b_score.setEnabled(True); self.b_fix.setEnabled(True)
        self.jlog.appendPlainText("裁判出错：" + msg.strip().splitlines()[-1])

    def show_err(self, msg):
        self.status.setText("生成失败"); QMessageBox.warning(self, "生成失败", msg[-1500:])

    # ---------- 文件 ----------
    def export(self, fmt):
        path, _ = QFileDialog.getSaveFileName(self, "导出", os.path.join(OUT_DIR, f"头雕.{fmt}"), f"*.{fmt}")
        if not path: return
        self.status.setText("导出中（高精度，约 10～40 秒）…")
        self.ew = ExportWorker(self.params(), EXPORT_VS[self.eq.currentText()], self.size.value(), path)
        self.ew.done.connect(lambda s: (self.status.setText("导出完成"), QMessageBox.information(self, "导出完成", s)))
        self.ew.failed.connect(self.show_err); self.ew.start()

    def save_params(self):
        path, _ = QFileDialog.getSaveFileName(self, "保存参数", os.path.join(OUT_DIR, "参数.json"), "*.json")
        if not path: return
        json.dump({"格式": "手办头雕生成器参数 v1", "年龄段": self.age.currentText(), "样貌": self.style.currentText(),
                   "参数": self.params()}, open(path, "w", encoding="utf8"), ensure_ascii=False, indent=1)
        self.status.setText(f"参数已保存：{path}")

    def load_params(self):
        path, _ = QFileDialog.getOpenFileName(self, "读取参数", OUT_DIR, "*.json")
        if not path: return
        d = json.load(open(path, encoding="utf8"))
        self.set_params(d.get("参数", d))

    def save_png(self):
        if self.img is None: return
        path, _ = QFileDialog.getSaveFileName(self, "保存预览图", os.path.join(OUT_DIR, "预览.png"), "*.png")
        if path:
            from PIL import Image; Image.fromarray(self.img).save(path)


def selftest(report):
    """离屏自检：预览 → 切预设 → 导出 STL，结果写进 report 文件"""
    from PySide6.QtCore import QEventLoop
    app = QApplication(sys.argv); app.setWindowIcon(_app_icon()); w = Main(); w.resize(1280, 860); w.show()
    log = []
    log.append(f"图标 {'有' if not app.windowIcon().isNull() else '无'}")
    def wait(sec):
        l = QEventLoop(); QTimer.singleShot(int(sec * 1000), l.quit); l.exec()
    def idle(maxs=90):
        t = time.time()
        while time.time() - t < maxs:
            wait(.3)
            if not w.timer.isActive() and not (w.worker and w.worker.isRunning()) and not w.pending:
                return True
        return False
    try:
        log.append(f"预览1 {idle()} {w.status.text()}")
        w.age.setCurrentText("Q版/幼儿"); w.style.setCurrentText("圆脸可爱"); w.apply_preset()
        log.append(f"预览2 {idle()} {w.status.text()}")
        w.grab().save(os.path.join(OUT_DIR, "_自检截图.png"))
        path = os.path.join(OUT_DIR, "_自检.stl"); res = []
        ew = ExportWorker(w.params(), .004, 30, path); ew.done.connect(res.append); ew.failed.connect(res.append); ew.start()
        t = time.time()
        while not res and time.time() - t < 180: wait(.5)
        log.append("导出 " + (res[0] if res else "超时"))
        if os.path.exists(path): os.remove(path)
        log.append("OK" if res and "已导出" in res[0] and "预览" in w.status.text() else "FAIL")
    except Exception:
        log.append(traceback.format_exc()); log.append("FAIL")
    open(report, "w", encoding="utf8").write(chr(10).join(log))


def _app_icon():
    """窗口/任务栏图标：打包后在 _MEIPASS 里，源码运行时在本目录"""
    for d in (getattr(sys, "_MEIPASS", None), os.path.dirname(os.path.abspath(__file__))):
        if d and os.path.exists(os.path.join(d, "icon.ico")):
            return QIcon(os.path.join(d, "icon.ico"))
    return QIcon()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    if len(sys.argv) > 2 and sys.argv[1] == "--selftest":
        return selftest(sys.argv[2])
    app = QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei", 9))
    app.setWindowIcon(_app_icon())
    w = Main(); w.resize(1280, 860); w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

import os, sys, time
os.environ["QT_QPA_PLATFORM"]="offscreen"
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QEventLoop, QTimer
import app as A
qa=QApplication(sys.argv); w=A.Main(); w.resize(1280,860); w.show()
def wait(sec):
    l=QEventLoop(); QTimer.singleShot(int(sec*1000), l.quit); l.exec()
def wait_idle(maxs=60):
    t=time.time()
    while time.time()-t<maxs:
        wait(.3)
        if not w.timer.isActive() and not (w.worker and w.worker.isRunning()) and not w.pending: return time.time()-t
    raise SystemExit("超时")
print("首次预览", round(wait_idle(),1), w.status.text())
w.grab().save("界面截图.png")
w.age.setCurrentText("成年男性"); w.style.setCurrentText("方脸硬朗"); w.apply_preset()
print("切预设", round(wait_idle(),1), w.status.text())
# 连续拖动模拟：快速改 5 次，只应合并成少量生成
for v in [0.3,0.32,0.34,0.36,0.38]: w.rows["eye_h"].set(v); w.schedule()
print("连续改参数", round(wait_idle(),1), w.status.text(), "eye_h=",w.params()["eye_h"])
pass
# 导出（不弹对话框，直接用导出线程）
ew=A.ExportWorker(w.params(), .004, 30, "_tmp_export.stl"); res=[]
ew.done.connect(res.append); ew.failed.connect(res.append); ew.start()
t=time.time()
while not res and time.time()-t<120: wait(.5)
print("导出", round(time.time()-t,1), res[0] if res else "超时")
import os; os.path.exists("_tmp_export.stl") and os.remove("_tmp_export.stl")

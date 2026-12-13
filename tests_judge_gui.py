# 离屏测：界面里点“裁判打分”，等结果
import os, sys, time
os.environ["QT_QPA_PLATFORM"]="offscreen"; os.environ.setdefault("QT_QPA_FONTDIR","C:/Windows/Fonts")
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QEventLoop, QTimer
import app as A
qa=QApplication(sys.argv); w=A.Main(); w.resize(1280,1000); w.show()
def wait(s):
    l=QEventLoop(); QTimer.singleShot(int(s*1000), l.quit); l.exec()
wait(3); w.judge("score"); t=time.time()
while not w.b_score.isEnabled() and time.time()-t<300: wait(1)
print(w.jlog.toPlainText()); w.grab().save("_judge_gui.png")

# 检查：每个预设实测值是否贴近参数（并行）
import numpy as np, headgen_core as hc
from concurrent.futures import ProcessPoolExecutor
def one(a):
    P=hc.make_preset(a); r=hc.measure_head(hc.generate(P,vs=.006,smooth=6))
    return f"{a:8s} 鼻尖高 {P['nose_h']:.3f}/{r['鼻尖高度']:.3f}  头深 {P['depth']:.3f}/{r['头深/头高']:.3f}  头宽 {P['width']:.3f}/{r['头宽/头高']:.3f}  下巴后缩 {P['chin_back']:.3f}/{r['下巴后缩']:.3f}  下巴宽 {P['chin_w']:.3f}/{r['下巴宽(5%)']:.3f}  下颌宽 {P['jaw_w']:.3f}/{r['下颌宽(15%)']:.3f}"
if __name__=="__main__":
    print("（参数/实测）")
    with ProcessPoolExecutor(6) as ex:
        for s in ex.map(one,list(hc.AGES)): print(s)

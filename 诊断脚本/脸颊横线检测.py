import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 用上一级的生成器模块
# 脸颊上横线检测：x=.08/.12/.16 竖直剖面在 h .18~.34 的最大二阶差
import numpy as np, headgen_core as hc
from concurrent.futures import ProcessPoolExecutor
def prof(m,x0,hs):
    # 沿截线插值（旧写法“小格取顶点”在粗网格上会漏格、取到后面的面，见经验库 9k）
    import judge_bands as jb
    g,v=jb._section_profile(m,[x0,0,0],[1,0,0],1,(hs[0]-.01,hs[-1]+.01),lambda Q:Q[:,2]>0)
    return np.interp(hs,g,v)
def one(a):
    nm,extra,age=a
    P=hc.make_preset(age); P.update(extra); m=hc.generate(P,vs=.004,smooth=10)
    hs=np.arange(.18,.34,.004); out=[]
    for x0 in [.08,.12,.16]:
        d2=np.abs(np.diff(prof(m,x0,hs),2)); out.append((d2.max()*1e4, hs[1:-1][d2.argmax()]))
    return nm,age,out
if __name__=="__main__":
    cfg=[("现在",{}),("中线差用旧宽度",{"_mid_old":1}),("不加宽人中",{"_no_wph":1}),("裙边旧3×.25",{"_skirt_w":3,"_skirt_a":.25}),("三个都旧",{"_mid_old":1,"_no_wph":1,"_skirt_w":3,"_skirt_a":.25})]
    jobs=[(n,e,a) for n,e in cfg for a in ["少女（老师版）","成年男性"]]
    with ProcessPoolExecutor(10) as ex:
        for nm,age,out in ex.map(one,jobs): print(f"{nm:12s}{age:8s}", "  ".join(f"x={x}: {v:.1f}@{h:.3f}" for x,(v,h) in zip([.08,.12,.16],out)))

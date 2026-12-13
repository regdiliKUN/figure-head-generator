import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 用上一级的生成器模块
# 脸颊斜率来回波动（非单调）的量：竖剖 x=.10/.12/.14/.16、横剖 h=.20/.24/.28 上，斜率一阶差的符号变化处的幅度之和
import numpy as np, headgen_core as hc, judge_bands as jb, trimesh
from concurrent.futures import ProcessPoolExecutor
def prof(m,axis,c,rng):
    # 用 judge_bands 的沿截线插值剖面（旧写法“小格取顶点”在粗网格上会漏格、取到后面的面，见经验库 9k）
    g0=np.arange(*rng,.004)
    if axis=="v": g,v=jb._section_profile(m,[c,0,0],[1,0,0],1,(rng[0],rng[1]),lambda Q:Q[:,2]>0)
    else: g,v=jb._section_profile(m,[0,c,0],[0,1,0],0,(rng[0],rng[1]),lambda Q:Q[:,2]>0)
    return np.interp(g0,g,v)
def wig(z):
    s=np.diff(z)/.004; s=s[~np.isnan(s)]; d=np.diff(s); return float(np.sum(np.abs(d))-abs(s[-1]-s[0]))   # 总变差 − 净变化 = 来回量
def score(m):
    w=sum(wig(prof(m,"v",x,(.14,.42))) for x in [.1,.12,.14,.16])+sum(wig(prof(m,"h",h,(.06,.22))) for h in [.2,.24,.28])
    return w
def one(a):
    nm,age,ex=a
    if age=="老师":
        T=trimesh.load(r"D:/Desktop/head_practice/老师改的头.obj",process=False); V=(T.vertices-[0,T.vertices[:,1].min(),0])/np.ptp(T.vertices[:,1]); m=trimesh.Trimesh(V,T.faces,process=False)
        return nm,age,score(m),0,0
    P=hc.make_preset(age); P.update(ex); m=hc.generate(P,vs=.003,smooth=12)
    return nm,age,score(m),jb.line_score(m)[0],0
if __name__=="__main__":
    jobs=[("—","老师",{})]+[(n,a,e) for a in ["少女（老师版）","Q版/幼儿","成年男性"] for n,e in [("不抛光",{"_cheek_pol":0}),("抛光",{})]]
    with ProcessPoolExecutor(7) as ex:
        for nm,age,w,l,_ in ex.map(one,jobs): print(f"{age:8s}{nm:5s} 斜率来回量 {w:.2f}  脸颊横线 {l:.0f}")

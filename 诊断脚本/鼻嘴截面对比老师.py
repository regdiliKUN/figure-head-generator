import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 用上一级的生成器模块
# 量老师的头和生成头的：鼻子横截面（几个高度）、嘴缝曲线、上下唇前突沿 x 的分布
import numpy as np, trimesh, headgen_core as hc
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei']
def teacher():
    T=trimesh.load(r"D:/Desktop/head_practice/老师改的头.obj",process=False)
    V=(T.vertices-[0,T.vertices[:,1].min(),0])/np.ptp(T.vertices[:,1]); return trimesh.Trimesh(V,T.faces,process=False)
def front_z(m, h, xs, w=.003):
    S=m.section(plane_origin=[0,h,0],plane_normal=[0,1,0])
    P=np.vstack(S.discrete); P=P[P[:,2]>.1]
    return np.array([P[np.abs(P[:,0]-x)<w][:,2].max() if (np.abs(P[:,0]-x)<w).any() else np.nan for x in xs])
def grid(m, xs, hs):
    return np.array([front_z(m,h,xs) for h in hs])
T=teacher(); G=hc.generate(hc.make_preset(),vs=.0035,smooth=10)
xs=np.linspace(-.13,.13,105)
fig,ax=plt.subplots(2,3,figsize=(18,10))
# 鼻子横截面：鼻尖、鼻尖上 .03、鼻梁中、鼻尖下 .02
for k,(dh,lab) in enumerate([(+.0,"鼻尖高度"),(+.03,"鼻尖上0.03"),(+.06,"鼻梁中"),(-.02,"鼻尖下0.02")]):
    a=ax[0,k] if k<3 else ax[1,0]
    for m,c,n in [(T,"r","老师"),(G,"b","生成")]:
        z=front_z(m,.25+dh,xs); a.plot(xs,z-np.nanmax(z),c,label=n)
    a.set_title(f"横截面 {lab}（h={.25+dh:.2f}）"); a.legend(); a.set_aspect('equal'); a.grid(alpha=.3)
# 嘴：正面看的“嘴缝曲线”——每个 x 上在 h∈[.09,.18] 找 z 的最低（最凹）点
hs=np.linspace(.09,.18,91)
for m,c,n in [(T,"r","老师"),(G,"b","生成")]:
    Z=grid(m,np.linspace(-.08,.08,65),hs)
    base=np.array([np.polyval(np.polyfit(hs,Z[:,j],2),hs) for j in range(Z.shape[1])]).T
    res=Z-base
    ax[1,1].imshow(res, origin="lower", extent=[-.08,.08,.09,.18], cmap="coolwarm_r" if n=="老师" else "coolwarm_r", aspect="auto", vmin=-.006, vmax=.006) if n=="老师" else ax[1,2].imshow(res, origin="lower", extent=[-.08,.08,.09,.18], cmap="coolwarm_r", aspect="auto", vmin=-.006, vmax=.006)
ax[1,1].set_title("老师：嘴部去掉大形后的起伏（蓝=凹 红=凸）"); ax[1,2].set_title("生成：同上")
fig.tight_layout(); fig.savefig("_nose_mouth_analysis.png",dpi=90)
# 数值：鼻子截面半宽（降到峰值下 .01/.02 处的宽度）
for m,n in [(T,"老师"),(G,"生成")]:
    for h in [.25,.28,.31]:
        z=front_z(m,h,xs); z=z-np.nanmax(z)
        def wid(d):
            k=np.where(z>-d)[0]; return xs[k[-1]]-xs[k[0]] if len(k) else np.nan
        print(n,"h=%.2f 宽@-0.005 %.3f 宽@-0.01 %.3f 宽@-0.02 %.3f"%(h,wid(.005),wid(.01),wid(.02)))

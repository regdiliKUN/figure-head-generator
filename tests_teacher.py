# 回归测试：老师版预设 vs 老师的头
import time, numpy as np, trimesh, sys
from PIL import Image
import headgen_core as hc
from headgen_render import render
t=time.time(); m=hc.generate(hc.make_preset(), vs=float(sys.argv[1]) if len(sys.argv)>1 else .004)
print("生成 %.1fs, 顶点 %d, 封闭 %s"%(time.time()-t,len(m.vertices),m.is_watertight))
m.vertices=np.column_stack([m.vertices[:,0]*1.158,-0.594+m.vertices[:,1]*1.158,m.vertices[:,2]*1.158])
T=trimesh.load(r"D:/Desktop/head_practice/老师改的头.obj",process=False)
d=trimesh.proximity.closest_point(T,m.vertices[::15])[1]
print("平均偏差 %.2f%%H, 95%% %.2f%%H"%(d.mean()/1.158*100,np.percentile(d,95)/1.158*100))
vs=[(0,0),(90,0),(40,8),(0,-60)]
a=np.concatenate([render(T,*v,W=560) for v in vs],1); b=np.concatenate([render(m,*v,W=560) for v in vs],1)
Image.fromarray(np.concatenate([a,b],0)).save("回归_上老师_下生成.png")

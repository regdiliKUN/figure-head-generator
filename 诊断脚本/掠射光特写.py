import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 用上一级的生成器模块
# 掠射光特写：光从正上方斜照，水平方向的起伏会被放大成明暗条
import sys, numpy as np, trimesh, importlib.util, headgen_core as hc
from PIL import Image, ImageDraw, ImageFont
import headgen_render as hr
F=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",16)
def graze(m, yaw, W=300, center=np.array([0,.24,.2]), scale=.5):
    V=m.vertices; F_=m.faces; R=hr._rot(yaw,0); Vr=(V-center)@R.T; N=m.vertex_normals@R.T
    px=(Vr[:,0]/scale+.5)*W; py=(.5-Vr[:,1]/scale)*W
    L=np.array([0,.95,.3]); L/=np.linalg.norm(L)
    ws=np.array([[1/3,1/3,1/3],[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]])
    X=(px[F_]@ws.T).ravel().astype(int); Y=(py[F_]@ws.T).ravel().astype(int); Z=(Vr[F_,2]@ws.T).ravel()
    Nn=np.einsum("tkc,sk->tsc",N[F_],ws).reshape(-1,3); ok=(X>=0)&(X<W)&(Y>=0)&(Y<W)
    idx=(Y*W+X)[ok]; o=np.argsort(Z[ok]); idx=idx[o]; Nn=Nn[ok][o]
    sh=np.clip((Nn/np.linalg.norm(Nn,axis=1,keepdims=True))@L,0,1)**1.5
    img=np.full(W*W,40.); img[idx]=30+225*sh
    return np.stack([img.reshape(W,W)]*3,-1).astype(np.uint8)
def teacher():
    T=trimesh.load(r"D:/Desktop/head_practice/老师改的头.obj",process=False); V=(T.vertices-[0,T.vertices[:,1].min(),0])/np.ptp(T.vertices[:,1]); return trimesh.Trimesh(V,T.faces,process=False)
def load(p):
    sp=importlib.util.spec_from_file_location("o",p); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
if __name__=="__main__":
    rows=[("老师",teacher())]
    old=load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"_基线","headgen_core_v_before_relief.py"))
    for age in ["少女（老师版）","Q版/幼儿","成年男性"]:
        rows.append((f"{age} 本轮前",old.generate(old.make_preset(age),vs=.004,smooth=10)))
        rows.append((f"{age} 现在",hc.generate(hc.make_preset(age),vs=.004,smooth=10)))
    out=[]
    for nm,m in rows:
        im=Image.fromarray(np.concatenate([graze(m,0),graze(m,30),graze(m,60)],1)); ImageDraw.Draw(im).text((4,2),nm,fill=(255,230,120),font=F); out.append(np.array(im))
    Image.fromarray(np.concatenate(out,0)).save(sys.argv[1] if len(sys.argv)>1 else "_graze.png")

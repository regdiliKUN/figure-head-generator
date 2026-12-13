# 局部特写：鼻子/嘴（正面、侧面、四分之三）+ 下颌底（仰视、侧下方），上排老师，下面各预设
import sys, numpy as np, trimesh, headgen_core as hc
from headgen_render import render
from PIL import Image, ImageDraw, ImageFont
F=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",18)
def teacher():
    T=trimesh.load(r"D:/Desktop/head_practice/老师改的头.obj",process=False)
    V=(T.vertices-[0,T.vertices[:,1].min(),0])/np.ptp(T.vertices[:,1]); return trimesh.Trimesh(V,T.faces,process=False)
def row(m,lab,W=260):
    face=np.array([0,.2,.25]); jaw=np.array([0,.12,.05])
    ims=[render(m,0,0,W,face,.34),render(m,90,0,W,face,.34),render(m,40,5,W,face,.34),
         render(m,0,-70,W,jaw,.75),render(m,60,-35,W,jaw,.75)]
    im=Image.fromarray(np.concatenate(ims,1)); ImageDraw.Draw(im).text((6,4),lab,fill=(30,30,30),font=F); return np.array(im)
if __name__=="__main__":
    out=sys.argv[1]; rows=[row(teacher(),"老师")]
    for a,s in [("少女（老师版）","标准"),("Q版/幼儿","圆脸可爱"),("成年男性","标准")]:
        rows.append(row(hc.generate(hc.make_preset(a,s),vs=.004,smooth=10),f"{a}·{s}"))
    Image.fromarray(np.concatenate(rows,0)).save(out)

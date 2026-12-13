# 生成预设一览图
import sys, numpy as np, headgen_core as hc
from headgen_render import render
from PIL import Image, ImageDraw, ImageFont
from concurrent.futures import ProcessPoolExecutor
font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",22)
def one(args):
    age,style=args
    m=hc.generate(hc.make_preset(age,style),vs=.006,smooth=8)
    c=np.array([0,.5,-.07]); s=1.08
    ims=[render(m,a,b,W=260,center=c,scale=s) for a,b in [(0,0),(90,0),(35,8)]]
    return age,style,np.concatenate(ims,1)
if __name__=="__main__":
    mode=sys.argv[1]
    jobs=[(a,"标准") for a in hc.AGES] if mode=="ages" else [("少女（老师版）",s) for s in hc.STYLES]
    with ProcessPoolExecutor(6) as ex: res=list(ex.map(one,jobs))
    rows=[]
    for age,style,im in res:
        img=Image.fromarray(im); d=ImageDraw.Draw(img); d.text((8,6),f"{age} · {style}",fill=(40,40,40),font=font); rows.append(np.array(img))
    # 两列
    if len(rows)%2: rows.append(np.full_like(rows[0],235))
    sheet=np.concatenate([np.concatenate(rows[i::2],0) for i in range(2)],1)
    Image.fromarray(sheet).save(f"预设一览_{'年龄' if mode=='ages' else '样貌'}.png"); print("ok")

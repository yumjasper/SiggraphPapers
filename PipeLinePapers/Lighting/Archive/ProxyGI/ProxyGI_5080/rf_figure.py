"""Same camera and fixed display transform. Different transport targets."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import json
out=Path(__file__).parent/'mesh_run'
fig=Image.new('RGB',(1272,980),'#f1f4f6')
draw=ImageDraw.Draw(fig)
def label(x,y,s,size=19):
    draw.text((x,y),s,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),fill='#14324a',anchor='lt')
label(18,16,'换一个新房间   /   同一相机、灯光和曝光，512 × 512',27)
label(18,62,'上排为无历史首帧，下排左图为第 8 帧单帧。右侧两张参考图用于区分反射深度。',18)
names=['rf1','rf2','roomAffineCold','roomAffineWarm','roomRef','roomDeep']
txt=['RenderFormer V1 Base','RenderFormer V2','ProxyGI 首帧 = PT  4 spp','ProxyGI 仿射第 8 帧  4 spp','一次间接反射 PT  1,024 spp','六次间接反射 PT  1,024 spp']
arr={}
for i,k in enumerate(names):
    arr[k]=np.load(out/(k+'.npy'))
    x=16+i%3*418;y=104+(i//3)*434
    label(x,y,txt[i]);fig.paste(Image.open(out/(k+'.png')).resize((402,402),Image.Resampling.LANCZOS),(x,y+27))
fig.save(out/'rf_comparison.png')
fig.resize((848,653),Image.Resampling.LANCZOS).save(out/'rf_preview.png')
stats={}
for name in names+['roomMLPWarm','roomPTWarm']:
    val=np.load(out/(name+'.npy'))
    stats[name]=dict(mean=float(val.mean()),deep_mae=float(np.abs(val-arr['roomDeep']).mean()),shallow_mae=float(np.abs(val-arr['roomRef']).mean()))
print(stats)
(out/'rf_diagnostics.json').write_text(json.dumps(stats,indent=2))

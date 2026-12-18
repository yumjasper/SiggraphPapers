"""Render experimental HDR buffers and measured routing masks as labeled comparison plates."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np,json
out=Path(__file__).resolve().parent/'solver_run'
d=json.loads((out/'eval.json').read_text())
pt=json.loads((out/'pt_short.json').read_text())
def font(n,b=False):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',n)
def title(width,height,heading,note):
    im=Image.new('RGB',(width,height),'#0e1722')
    dr=ImageDraw.Draw(im)
    dr.text((24,14),heading,font=font(28,True),fill='#e5f0fa')
    dr.text((25,59),note,font=font(17),fill='#b6c7d7')
    return im,dr
def label(dr,x,y,s,b=False):
    dr.text((x,y),s,font=font(17,b),fill='#7be2c2' if b else '#dfebf5')
def tone(a):
    a=1.7*np.maximum(a,0)
    return (a/(1+a))**(1/2.2)
def tile(im,x,y,a,w,h):
    b=Image.fromarray(np.uint8(np.clip(a,0,1)*255+.5))
    im.paste(b.resize((w,h),Image.Resampling.LANCZOS if a.shape[1]>w else Image.Resampling.NEAREST),(x,y))
def heat(delta,scale=.03):
    v=np.clip(delta/scale,-1,1)[...,None]
    neutral=np.array([.1,.12,.17])
    return neutral+np.maximum(v,0)*([.15,.97,.78]-neutral)+np.maximum(-v,0)*([1,.35,.18]-neutral)

def rooms():
    im,dr=title(1352,708,'ProxyGI   /   真实网格上的首帧渲染','RTX 5080     ·     256 × 192     ·     每个场景均使用冻结权重     ·     图下为 GPU 时间和线性 HDR 平均绝对误差')
    for i,name in enumerate(['路径追踪  /  短路径','只计算直接光','Transformer  /  精算 25%','路径追踪参考  /  1,024 spp']):
        label(dr,24+330*i,96,name,i==2)
    for j,s in enumerate(['101','102']):
        a=np.load(out/f'eval_{s}.npz');p=pt[s];q=p['selected']
        low=np.load(out/f"pt_{p['bounces']}b_{s}.npy")
        y=129+290*j
        for i,img in enumerate([low,a['direct'],a['sparse'],a['ref']]):
            x=24+i*330
            tile(im,x,y,tone(img),314,236)
            label(dr,x,y+245,[f"{q['ms']:.3f} ms   ·   {q['mae']:.5f}   ·   {p['bounces']} 次间接",
                           "4 点灯面采样   ·   %.5f"%d[s]['direct']['mae'],
                           "%.3f ms   ·   %.5f"%(d['ms'][s]['learn']['p50'],d[s]['learn']['mae']),
                           '展厅 '+s+'   ·   最多 6 次间接反射'][i],i==2)
    im.save(out/'rooms.png')

def routing():
    im,dr=title(1352,687,'同样精算 192 块，网络把计算花在哪里？','前两列为实际选区，青色覆盖入选的 8 × 8 像素块。后两列按每块的平均绝对误差下降量着色，青色有益，橙色有害。')
    for i,name in enumerate(['固定间隔选取','网络选取','网络预测的收益','离线实测的收益']):
        label(dr,24+330*i,96,name,i==1)
    for j,s in enumerate(['101','102']):
        a=np.load(out/f'eval_{s}.npz')
        y=128+j*272
        mask=a['mask'];fix=np.zeros_like(mask)
        fix.flat[2::4]=1
        assert mask.sum()==fix.sum()==192
        for i,m in enumerate([fix,mask]):
            v=m.repeat(8,0).repeat(8,1)[...,None]
            rgb=tone(a['base'])*.84
            tile(im,24+330*i,y,(1-.55*v)*rgb+.55*v*np.array([.07,1,.86]),314,236)
        for i,m in enumerate([np.sinh(a['score'])/100,a['gain']]):
            tile(im,24+330*(i+2),y,heat(m),314,236)
        label(dr,24,y+239,"MAE   %.5f"%d[s]['uniform']['mae'])
        label(dr,354,y+239,"MAE   %.5f"%d[s]['learn']['mae'],True)
        label(dr,684,y+239,"色阶范围   −0.03 至 +0.03")
        label(dr,1014,y+239,"知道参考图后选取   %.5f"%d[s]['oracle']['mae'])
    im.save(out/'routing.png')
def rf():
    a=np.load(out/'eval_103.npz')
    im,dr=title(1352,774,'开顶房间   /   相同相机与三角形面灯','512 × 512     ·     上排统一曝光，下排为每像素 RGB 平均绝对误差，越亮代表误差越大，0.08 及以上显示为白色。')
    for i,(k,name) in enumerate([('rf1','RenderFormer V1'),('rf2','RenderFormer V2'),('sparse','ProxyGI   ·   精算 25%'),('ref','路径追踪参考')]):
        x=24+330*i
        label(dr,x,93,name,i==2)
        tile(im,x,125,tone(a[k]),314,314)
        if k!='ref':
            err=np.abs(a[k]-a['ref']).mean(-1,keepdims=True)
            tile(im,x,451,np.repeat(err/.08,3,axis=2),314,314)
            label(dr,x+8,460,'',False)
            dr.rectangle([x,405,x+174,438],fill='#0b1421')
            label(dr,x+7,409,'MAE   %.5f'%d['103'][k]['mae'],i==2)
        else:
            first=np.load(out/'initial/eval_103.npz')
            tile(im,x,451,tone(first['sparse']),314,314)
            dr.rectangle([x,451,x+314,484],fill='#283444')
            label(dr,x+6,455,'初版预测  /  MAE   0.09399')
    im.save(out/'comparison.png')
if __name__=='__main__':
    rooms();routing();rf()

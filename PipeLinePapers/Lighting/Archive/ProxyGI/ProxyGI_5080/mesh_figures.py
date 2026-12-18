"""Plot recorded RGB buffers only; all panels share the same exposure."""
import numpy as np
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent/'mesh_run'
regular='C:/Windows/Fonts/msyh.ttc'
bold='C:/Windows/Fonts/msyhbd.ttc'
font_manager.fontManager.addfont(regular)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=regular).get_name(),'axes.unicode_minus':False})
ink='#172735';light='#f1f4f6';muted='#475c6c'
colors=['#52677c','#007f78','#ce5a21','#334155']
names=['路径追踪 PT','ProxyGI 仿射','ProxyGI MLP','参考 PT']
def put(draw,x,y,label,size=20,c=ink,b=False):
    draw.text((x,y),label,font=ImageFont.truetype(bold if b else regular,size),fill=c,anchor='lt')
def read(k,i):return json.loads((out/f'{k}{i}.json').read_text())
def tonemap(x):
    x=np.maximum(x,0)*1.7
    return (x/(1+x))**(1/2.2)
def rgb(x):return Image.fromarray((tonemap(x)*255+.5).astype('uint8'))
def buffers(seed):
    q=read('quality',seed)
    vals=[np.load(out/f'{seed}_{m}.npz') for m in ['PT','Affine','MLP']]
    ref=np.load(out/f"ref{seed}_{q['ref_spp']}.npz")
    return vals,ref
for seed,title in [(101,'曲面雕塑与台阶'),(102,'陶瓶与格栅')]:
    vals,ref=buffers(seed)
    timing=read('time',seed);q=read('quality',seed)
    canvas=Image.new('RGB',(1640,1186),'white');d=ImageDraw.Draw(canvas)
    put(d,28,22,f'{title}    /    每帧 4 ms 目标',30,ink,True)
    put(d,28,70,f"RTX 5080     ·     {timing['triangles']:,} 个三角形     ·     384 × 288     ·     第 8 帧，第一组灯光     ·     同曝光，无空间滤波",20,muted)
    for i,name in enumerate(names):
        x=28+400*i
        label=f"{timing['ms'][i]:.3f} ms   /   {timing['rates'][i]:.2f} spp" if i<3 else "4,096 spp"
        put(d,x,116,name,24,colors[i],True);put(d,x,153,label,18,muted)
        col=vals[i]['rgb7'] if i<3 else ref['rgb'][0]
        mean=vals[i]['mean7'] if i<3 else ref['rgb'][0]
        canvas.paste(rgb(col),(x,189));canvas.paste(rgb(mean),(x,533))
        if i<3:
            err=np.abs(tonemap(col)-tonemap(ref['rgb'][0])).mean(-1)
            pic=mpl.colormaps['magma'](np.clip(err/.25,0,1))[:,:,:3]
            canvas.paste(Image.fromarray(np.uint8(pic*255)),(x,873))
    put(d,28,493,'相同 8 帧累积   /   在线性空间取均值，然后统一映射到显示空间',20,ink,True)
    put(d,28,837,'单帧绝对误差   /   显示空间 RGB 平均值，越亮误差越大',20,ink,True)
    result=canvas
    ramp=np.tile(np.linspace(0,1,355),(18,1))
    result.paste(Image.fromarray(np.uint8(255*mpl.colormaps['magma'](ramp)[:,:,:3])),(1230,890))
    put(d,1230,920,'0',17);put(d,1517,920,'≥ 0.25',17)
    put(d,1230,973,'整段线性 RGB 均方误差',20,ink,True)
    for i in range(3):
        put(d,1230,1016+39*i,names[i],19,colors[i],True)
        put(d,1465,1016+39*i,f"{q['time'][i]['mse']:.6f}",19)
    result.save(out/f'compare{seed}.png')
    result.resize((820,593),Image.Resampling.LANCZOS).save(out/f'preview{seed}.png')
    for i,name in enumerate(['PT','Affine','MLP','ref']):
        rgb(vals[i]['rgb7'] if i<3 else ref['rgb'][0]).save(out/f'{seed}_{name}.png')
fig,axes=plt.subplots(2,2,figsize=(13,6.8),layout='constrained',gridspec_kw={'width_ratios':[1,1.45]})
for j,seed in enumerate([101,102]):
    q=read('quality',seed);tm=read('time',seed)
    ax,curve=axes[j]
    for i in [1,2]:
        vals=[100*(1-q[mode][i]['mse']/q[mode][0]['mse']) for mode in ['same_spp','time']]
        y=np.arange(2)+(.17 if i==1 else -.17)
        ax.barh(y,vals,height=.29,color=colors[i])
        for pos,val in zip(y,vals):
            ax.text(val+(.12 if val>=0 else -.12),pos,f'{val:+.2f}%',va='center',ha='left' if val>=0 else 'right',fontsize=10)
    ax.set_yticks([0,1],['固定 4 spp','目标 4 ms'])
    ax.set_xlim(-2.1,8.8);ax.axvline(0,color=ink,lw=.8)
    ax.set_title(('雕塑' if not j else '陶瓶')+'   /   相对 PT 的 MSE 降幅，正值更好',loc='left',fontsize=12)
    for i in range(3):
        line=np.asarray(q['time'][i]['curve'])/np.asarray(q['time'][0]['curve'])
        curve.plot(np.arange(1,25),100*(1-line),label=names[i],color=colors[i],lw=1.8,marker='o',ms=3)
    curve.set_xticks([1,4,8,9,12,16,17,20,24]);curve.set_xlim(.6,24.4)
    for k in (8.5,16.5):curve.axvline(k,ls='--',color='#8293a2',lw=1)
    curve.set_title('逐帧 MSE 降幅（%）   /   虚线处切换灯光',loc='left',fontsize=12)
    curve.set_ylim(-7,9)
    if j==0:curve.legend(frameon=False,fontsize=9,ncol=3,loc='upper left')
    if j==1:curve.set_xlabel('帧号')
    for axis in [ax,curve]:
        axis.spines[['top','right','left','bottom']].set_visible(False)
        axis.grid(axis='x' if axis==ax else 'y',alpha=.2);axis.set_axisbelow(True)
        axis.tick_params(length=0,labelcolor=muted)
fig.suptitle('ProxyGI    /    同采样数和同时间预算的差别',fontsize=17,fontweight='bold',color=ink)
fig.savefig(out/'performance.png',dpi=140)
fig.savefig(out/'performance_small.png',dpi=78)

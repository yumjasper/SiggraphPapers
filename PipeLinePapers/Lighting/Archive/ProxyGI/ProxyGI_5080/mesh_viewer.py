"""Build a self-contained local A/B viewer from recorded frame buffers."""
import json,base64,io
from pathlib import Path
from PIL import Image
import numpy as np
out=Path(__file__).resolve().parent/'mesh_run'
src={}
def encode(t):
    t=np.maximum(t,0)*1.7
    pic=Image.fromarray(np.uint8(255*(t/(1+t))**(1/2.2)+.5))
    buf=io.BytesIO()
    pic.save(buf,format='PNG')
    return base64.b64encode(buf.getvalue()).decode()
for seed in (101,102):
    q=json.loads((out/f'quality{seed}.json').read_text())
    ref=np.load(out/f"ref{seed}_{q['ref_spp']}.npz")
    for name in ['PT','Affine','MLP','Reference']:
        frames=np.load(out/f'{seed}_{name}.npz') if name!='Reference' else None
        for layer in ['rgb','gi']:
            for k in [0,7,8,15,16,23]:
                key=f'{seed}-{name}-{layer}-{k}'
                if frames is None and k%8:continue
                src[key]=encode(ref[layer][k//8] if frames is None else frames[layer+str(k)])
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ProxyGI · RTX 5080 对照</title>
<style>
body{background:#11191e;color:#eef3f5;font:16px system-ui;margin:24px auto;padding:0 18px;max-width:1024px}
h1{font-size:24px}p{color:#b6c7ce;font-size:14px}section{display:flex;flex-wrap:wrap;gap:12px}select{background:#25343d;color:white;padding:8px;border-radius:5px;border:1px solid #4d666f;font:inherit}label{display:grid;gap:6px;color:#aac1cd;font-size:14px}
figure{position:relative;aspect-ratio:4/3;margin:14px auto 4px;touch-action:none;cursor:ew-resize;user-select:none}
img{position:absolute;width:100%;image-rendering:pixelated;pointer-events:none}i{position:absolute;top:0;height:100%;width:2px;background:white;box-shadow:0 0 5px #222}
input{width:100%;accent-color:#54cebe}
</style><h1>ProxyGI　/　等时渲染对照</h1>
<p>RTX 5080　·　384 × 288　·　目标 4 ms　·　参考图 4,096 spp　·　线性 HDR 统一曝光后显示</p>
<section>
<label>场景<select id="scene"><option value="101">雕塑</option><option value="102">陶瓶</option></select></label>
<label>帧号<select id="frame"><option value="0">01 冷启动</option><option value="7" selected>08</option><option value="8">09 切灯</option><option value="15">16</option><option value="16">17 切灯</option><option value="23">24</option></select></label>
<label>通道<select id="layer"><option value="rgb">合成图</option><option value="gi">间接光</option></select></label>
<label>左侧<select id="left"></select></label><label>右侧<select id="right"></select></label>
</section>
<figure id="box"><img id="back" alt="右侧图像"><img id="front" alt="左侧图像"><i id="bar"></i></figure>
<input aria-label="移动分界线" type="range" value="50" id="slider">
<p>拖动图像分界线，或用方向键移动滑块。所有图像均来自同一组已保存的单帧输出，无降噪。切灯在第 9 和 17 帧发生。</p>
<script>
const $=id=>document.getElementById(id), db=DATA;
for(const key of ['left','right'])for(const [name,label] of Object.entries({PT:'路径追踪',Affine:'仿射',MLP:'MLP',Reference:'参考图'}))$(key).add(new Option(label,name));
$('right').value='Affine';
function clip(){const x=$('slider').value;$('front').style.clipPath='inset(0 '+(100-x)+'% 0 0)';$('bar').style.left=x+'%'}
function draw(){for(const [side,id] of [['left','front'],['right','back']]){
let k=+$('frame').value,m=$(side).value;if(m==='Reference')k-=k%8;
$(id).src='data:image/png;base64,'+db[[$('scene').value,m,$('layer').value,k].join('-')]}clip()}
for(const s of document.querySelectorAll('select'))s.onchange=draw;
$('slider').oninput=clip;
function move(e){const r=$('box').getBoundingClientRect();$('slider').value=100*(e.clientX-r.left)/r.width;clip()}
$('box').onpointerdown=e=>{$('box').setPointerCapture(e.pointerId);move(e)};
$('box').onpointermove=e=>{if(e.buttons)move(e)};draw()
</script></html>"""
(out/'viewer.html').write_text(html.replace('db=DATA','db='+json.dumps(src)),encoding='utf8')
print(len(src),'images')

"""Cold and warm ProxyGI on the RenderFormer diagnostic camera."""
import mesh_engine as eng
from mesh_engine import *
from PIL import Image
src=(root/'proxy.cu').read_text('utf8').replace('(.99f*W)','(1.7f*W)').replace('-.038f,-1',',-1').replace('1.77f,5.68f','1.77f,8.5f')
src=src.replace('V dir=v(lx+1.3f*(rnd(s)-.5f),3.61f,lz+1.1f*(rnd(s)-.5f))-o;', '''
 float u=rnd(s),v0=rnd(s);
 if(u+v0>1){u=1-u;v0=1-v0;}
 V dir=v(-1.25f+.77781746f*u+.38890873f*v0,13.35f,.7f+.67360968f*v0)-o;''').replace('power*1.43f','3200.f*.26197268f')
assert src.count('(1.7f*W)')==2 and '13.35f' in src
eng.render=cp.RawModule(code=src).get_function('render')
# Construct square frame buffers with the original engine's tile indexing.
e=Engine(103,704,True)
e.w=e.h=512;e.n=512**2;e.tiles=e.n//16
e.image=cp.empty((512,512,3),'f');e.gi=cp.empty_like(e.image)
e.load()
L=light(0)
def save(key,x):
    x=x.get()
    np.save(out/(key+'.npy'),x)
    x=1.7*np.maximum(x,0)
    Image.fromarray(np.uint8(255*(x/(1+x))**(1/2.2)+.5)).save(out/(key+'.png'))
summary={}
for mode,key in enumerate(['roomPT','roomAffine','roomMLP']):
    for i in range(3):e.frame(mode,4,1234+i,L,L if i else None)
    times=[]
    for i in range(8):
        sync();start=time.perf_counter()
        e.frame(mode,4,5000+i,L,L if i else None)
        sync();times.append((time.perf_counter()-start)*1000)
        if i==0:save(key+'Cold',e.image)
    save(key+'Warm',e.image)
    summary[key]=dict(times=times,median_ms=float(np.median(times[1:])))
print(summary,flush=True)
assert np.array_equal(np.load(out/'roomPTCold.npy'),np.load(out/'roomMLPCold.npy'))
assert np.array_equal(np.load(out/'roomPTCold.npy'),np.load(out/'roomAffineCold.npy'))
(out/'room_times.json').write_text(json.dumps(summary,indent=2))
avg=cp.zeros_like(e.image)
for j in range(32):
    e.frame(0,32,300000+j,L)
    avg+=e.image/32
save('roomRef',avg)
# Independent deeper PT reference with up to five more diffuse vertices.
deep=src.replace('y=q.r*direct(g,x+ray*far+m*.00015f,m,lx,lz,power,s);','''
 V through=q.r,here=x+ray*far+m*.00015f;
 for(int depth=0;depth<6;depth++){
   y=y+through*direct(g,here,m,lx,lz,power,s);
   if(depth==5)break;
   V a=unit(cross(m,fabsf(m.y)<.95f?v(0,1,0):v(1,0,0)));
   float p=rnd(s),ss,cc;sincosf(6.2831853f*rnd(s),&ss,&cc);
   V d2=(a*cc+cross(m,a)*ss)*sqrtf(p)+m*sqrtf(1-p);
   float len=100.f;int j=intersect<false>(g,here,d2,len);
   if(j<0)break;
   Tri h=tri[j];m=h.n*(dot(h.n,d2)<0?1.f:-1.f);
   here=here+d2*len+m*.00015f;through=through*h.r;
 }''')
assert deep!=src
eng.render=cp.RawModule(code=deep).get_function('render')
avg.fill(0)
for j in range(32):
    e.frame(0,32,600000+j,L)
    avg+=e.image/32
save('roomDeep',avg)

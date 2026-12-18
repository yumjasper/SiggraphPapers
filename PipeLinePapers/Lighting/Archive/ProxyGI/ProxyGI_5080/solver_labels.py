"""Offline supervision only. Up to six indirect diffuse vertices."""
from mesh_engine import cp, gallery, root
import numpy as np
import time, json
from pathlib import Path

def tracer(high=False,adjust_aspect=False,bounces=6):
    src=(root/'proxy.cu').read_text('utf8')
    if adjust_aspect:
        src=src.replace('(H*.5f-py-.5f)/(.99f*W)','(H*.5f-py-.5f)*(.75f/(.99f*H))')
        assert '.75f/(.99f*H)' in src
    if high:
        src=src.replace('(.99f*W)','(1.7f*W)').replace('-.038f,-1',',-1').replace('1.77f,5.68f','1.77f,8.5f')
        src=src.replace('V dir=v(lx+1.3f*(rnd(s)-.5f),3.61f,lz+1.1f*(rnd(s)-.5f))-o;', '''
        float u=rnd(s),v0=rnd(s);
        if(u+v0>1){u=1-u;v0=1-v0;}
        V dir=v(lx-.38890873f+.77781746f*u+.38890873f*v0,power,lz-.22453656f+.67360968f*v0)-o;''').replace('power*1.43f','3200.f*.26197268f*(power/13.35f)*(power/13.35f)')
        assert 'power/13.35f' in src and 'v0,power' in src
    first='y=q.r*direct(g,x+ray*far+m*.00015f,m,lx,lz,power,s);'
    assert src.count(first)==1
    src=src.replace(first,'''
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
    assert 1<=bounces<=6
    src=src.replace('depth<6;',f'depth<{bounces};').replace('depth==5)',f'depth=={bounces-1})')
    return cp.RawModule(code=src).get_function('render')

def trace(fn,tri,tree,w,h,light,seed,spp,direct,gi,extra=0):
    dummy=gi
    fn(((w*h+127)//128,),(128,), (tri,tree,np.int32(len(tree)),np.int32(w),np.int32(h),np.uint32(seed),np.int32(spp),np.int32(extra),*map(np.float32,light),np.int32(0),dummy,dummy,dummy,direct,gi,dummy))

def main():
    fn=tracer()
    sky=tracer(True)
    folder=root/'solver_run'/'labels'
    folder.mkdir(exist_ok=True,parents=True)
    jobs=[(s,256,192,1024) for s in (101,102)]+[(s,160,120,96) for s in range(1000,1320)]+[(s,160,120,512) for s in range(2000,2012)]
    jobs.extend([(s,160,120,96) for s in range(3000,3192)]+[(s,160,120,512) for s in range(4000,4012)])
    start=time.perf_counter()
    for i,(s,w,h,spp) in enumerate(jobs):
        dest=folder/f'{s}.npz'
        if dest.exists():continue
        high=s>=3000
        tri,tree=gallery(s,varied=s>=1000,open_top=high)
        rng=np.random.default_rng(50000+s)
        light=np.float32([*rng.uniform([-1.35,-.98],[1.35,1.22]),20]) if s>=1000 else np.float32([-.85,.65,20] if s==101 else [.78,-.62,20])
        if high:
            # Third field is height for the high lamp. Its radiance scales as height squared.
            light=np.float32([*rng.uniform([-2.5,-1.8],[2.5,2.2]),rng.integers(7000,18001)*.001])
        tg,bg=cp.asarray(tri),cp.asarray(tree)
        img=cp.empty((h,w,3),'f');gi=cp.empty_like(img)
        avg=cp.zeros((h,w,6),'f')
        for p in range(spp//32):
            trace(sky if high else fn,tg,bg,w,h,light,s*500+p,32,img,gi)
            avg[:,:,:3]+=img*(32/spp)
            avg[:,:,3:]+=gi*(32/spp)
        y=avg.get()
        assert np.isfinite(y).all()
        np.savez(dest,tri=tri,light=light,y=y,spp=spp)
        if i<5 or not i%20 or i==len(jobs)-1:print(i,s,len(tri),y.mean((0,1)).round(3),round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':main()

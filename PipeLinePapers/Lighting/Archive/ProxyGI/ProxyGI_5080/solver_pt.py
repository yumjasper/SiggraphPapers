"""Match the sparse model's measured GPU time with the same estimator as the label generator."""
import json
import numpy as np
from solver_labels import tracer,trace,cp,root,gallery
out=root/'solver_run'
up=cp.RawKernel(r'''
extern "C" __global__ void up(const float* low,int w,int h,float* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=256*192*3)return;
    float x=fmaxf(0.f,((i/3)%256+.5f)*w/256-.5f);
    float y=fmaxf(0.f,((i/3)/256+.5f)*h/192-.5f);
    int a=int(x),b=int(y),c=min(a+1,w-1),d=min(b+1,h-1);
    float u=x-a,v=y-b;
    low+=i%3;
    out[i]=(1-v)*((1-u)*low[3*(b*w+a)]+u*low[3*(b*w+c)])
                +v*((1-u)*low[3*(d*w+a)]+u*low[3*(d*w+c)]);
}''','up')
def measure(s,fn,budget,small=False,prefix='pt_'):
    tri,tree=map(cp.asarray,gallery(s))
    with np.load(out/'labels'/f'{s}.npz') as a:
        y=a['y'];light=a['light']
    h,w=y.shape[:2]
    assert w*h==256*192
    img=cp.empty((h,w,3),'f');gi=cp.empty_like(img)
    low=cp.empty_like(img)
    def size(n):return n,4*round(n*.75/4)
    def launch(n,seed):
        if small:
            a,b=size(n)
            trace(fn,tri,tree,a,b,light,seed,1,low,gi)
            up((1152,),(128,),(low,np.int32(a),np.int32(b),img))
        else:trace(fn,tri,tree,w,h,light,seed,n//16,img,gi,n%16*(w*h//16))
    def bench(n):
        times=[]
        for i in range(5):launch(n,8100000+i)
        for i in range(21):
            a,b=cp.cuda.Event(),cp.cuda.Event()
            a.record()
            for j in range(6):launch(n,8200000+i*6+j)
            b.record();b.synchronize()
            times.append(cp.cuda.get_elapsed_time(a,b)/6)
        return float(np.median(times)),float(np.percentile(times,90))
    # Choose fractional spp using time alone; no image data consulted.
    one=bench(256 if small else 16)[0]
    def adjust(n,ms):
        if small:return min(256,max(32,4*round(n*np.sqrt(budget/ms)/4)))
        return max(16,round(n*budget/ms))
    rate=adjust(256 if small else 16,one)
    tests={}
    for _ in range(5):
        ms,p90=bench(rate)
        tests[rate]=ms
        new=adjust(rate,ms)
        if new in tests:break
        rate=new
    best=min(tests,key=lambda n:abs(tests[n]-budget))
    ms,p90=bench(best)
    errors=[];rmse=[]
    for i in range(16):
        launch(best,8300000+i)
        a=img.get()
        if i==0:np.save(out/(('pt_low_' if small else prefix)+f'{s}.npy'),a)
        errors.append(float(np.abs(a-y[:,:,:3]).mean()))
        rmse.append(float(np.mean((a-y[:,:,:3])**2)**.5))
    return dict(target_ms=budget,ms=ms,p90=p90,res=size(best) if small else (w,h),mean_spp=1 if small else best/16,mae=np.mean(errors),sd=np.std(errors),rmse=np.mean(rmse),calibration=tests)
if __name__=='__main__':
    data=json.loads((out/'eval.json').read_text())
    fn=tracer()
    report={s:measure(s,fn,data['ms'][str(s)]['learn']['p50']) for s in [101,102]}
    print(report)
    (out/'pt.json').write_text(json.dumps(report,indent=2))
    fn=tracer(adjust_aspect=True)
    low={s:measure(s,fn,data['ms'][str(s)]['learn']['p50'],True) for s in [101,102]}
    print(low)
    (out/'pt_low.json').write_text(json.dumps(low,indent=2))
    # Also try shorter paths at full resolution. Choose only by closeness in time.
    report={}
    for s in [101,102]:
        table={i:measure(s,tracer(bounces=i),data['ms'][str(s)]['learn']['p50'],prefix=f'pt_{i}b_') for i in (1,2,3)}
        best=min(table,key=lambda i:abs(table[i]['ms']-table[i]['target_ms']))
        report[s]=dict(bounces=best,selected=table[best],all_depths=table)
        print(s,report[s])
    (out/'pt_short.json').write_text(json.dumps(report,indent=2))

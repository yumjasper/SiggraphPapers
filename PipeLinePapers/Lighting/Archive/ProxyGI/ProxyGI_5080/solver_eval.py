"""Cold-start tests. References available to metrics and the explicitly named oracle only."""
from solver_data import t,np,scene,out,image,tiles,root,gallery,cp
from solver_model import Solver,replace,take
import json,time,gc

def scalar(x):
    return float(x.mean().item())
def error(y,rgb,gi):
    dif=rgb-y[...,:3]
    return {'mae':scalar(dif.abs()),'rmse':scalar(dif.square())**.5,
            'log_rmse':scalar((t.log1p(rgb)-t.log1p(y[...,:3])).square())**.5,
            'gi_mae':scalar((gi-y[...,3:]).abs()) if y.shape[-1]>3 else None}

def aggregate(rows):
    return {k:{m:float(np.mean([r[k][m] for r in rows])) for m in rows[0][k] if rows[0][k][m] is not None} for k in rows[0]}
def run(model,seed):
    r,y=scene(seed)
    x,z=r.base()
    n=x.shape[1]
    k=n//4
    p,world,g,score=model.start(x,z)
    d=x[...,6:9]*x[...,9:10]
    idx=t.arange(n,device='cuda')[None]
    f=r.fine(idx)
    d2=x[...,6:9]*f
    g2=model.detail(x,p,world,f)
    rgb,rgb2=d+g,d2+g2
    truth=y[...,:3]
    actual=((rgb-truth).abs()-(rgb2-truth).abs()).mean((-2,-1))
    results={}
    save={}
    def record(name,a,b):
        results[name]=error(y,a,b)
        if seed<1000:save[name]=image(a,r.w).cpu().numpy()
    record('direct',d,t.zeros_like(g))
    record('base',rgb,g)
    record('full',rgb2,g2)
    if seed<1000:
        save.update(ref=image(truth,r.w).cpu().numpy(),gain=actual.reshape(-1,r.w//8).cpu().numpy(),score=score.reshape(-1,r.w//8).cpu().numpy())
        if seed!=103:save['gi_ref']=image(y[...,3:],r.w).cpu().numpy()
    def selected(ids,key):
        a=replace(rgb,ids,take(rgb2,ids))
        b=replace(g,ids,take(g2,ids))
        record(key,a,b)
        return a,b
    def rank(q,k=k):
        return q.topk(k,sorted=False).indices
    sel=rank(score)
    learned,lg=selected(sel,'learn')
    if seed<1000:
        save['mask']=t.zeros_like(score).scatter_(1,sel,1).reshape(-1,r.w//8).cpu().numpy()
        save['gi']=image(lg,r.w).cpu().numpy()
    selected(rank(actual),'oracle')
    selected(rank(x[...,11].mean(-1)),'edge')
    selected(((t.arange(k,device='cuda')+.5)*n/k).long()[None],'uniform')
    for frac in (.125,.5):
        selected(rank(score,round(frac*n)),'learn'+str(frac))
    record('check_only',replace(rgb,sel,take(d2+g,sel)),g)
    record('split_only',d+lg,lg)
    # Switch off recurrent propagation while keeping receiver choices frozen.
    for it in (0,1,4):
        ph,w0,g0,_=model.start(x,z,it)
        g1=model.detail(take(x,sel),take(ph,sel),w0,take(f,sel))
        a=replace(g0,sel,g1)
        record('steps'+str(it),replace(d,sel,take(d2,sel))+a,a)
    # Independent, genuinely sparse inference vs per-tile counterfactual table.
    output,gi,_=model.render(r,.25)
    delta=scalar((output-learned).abs())
    assert delta<2e-4,delta
    record('sparse',output,gi)
    if seed<1000:
        if seed==103:
            for name in ('rf1','rf2','roomAffineWarm','roomMLPWarm'):
                a=t.tensor(np.load(root/'mesh_run'/f'{name}.npy'),device='cuda')
                record(name,tiles(a),None)
        np.savez(out/f'eval_{seed}.npz',**save)
    print(seed, {k:round(v['mae'],6) for k,v in results.items()},'sparse-diff',delta,flush=True)
    return results,delta

def gpu_ms(fn,group=6):
    for _ in range(8):fn()
    t.cuda.synchronize()
    times=[]
    for _ in range(15):
        a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(group):fn()
        b.record();b.synchronize()
        times.append(a.elapsed_time(b)/group)
    return dict(p50=float(np.median(times)),p90=float(np.percentile(times,90)))

def bench(model,seed):
    r,_=scene(seed)
    result={}
    # Graph replay includes writing fresh depth buffers, shading and routing on each launch.
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    graphs={}
    with t.cuda.stream(stream):
        for name,frac,mode in [('base',0,'learn'),('uniform',.25,'uniform'),('edge',.25,'edge'),('learn',.25,'learn'),('half',.5,'learn'),('full',1.,'learn'),('raster',-1,'learn')]:
            def forward():
                if frac<0:return r.base()
                return model.render(r,frac,mode)
            for _ in range(4):forward()
            stream.synchronize()
            g=t.cuda.CUDAGraph()
            with t.cuda.graph(g,stream=stream):
                snap=forward()
            graphs[name]=(g,snap)
            g.replay()
            if name=='learn':
                result['eager']=gpu_ms(forward,3)
                assert (snap[0]-forward()[0]).abs().mean().item()<1e-5
        times={name:[] for name in graphs}
        rng=np.random.default_rng(5080)
        for _ in range(25):
            for name in rng.permutation(list(graphs)):
                graph=graphs[name][0]
                a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(6):graph.replay()
                b.record();b.synchronize()
                times[name].append(a.elapsed_time(b)/6)
        for name,ms in times.items():
            result[name]=dict(p50=float(np.median(ms)),p90=float(np.percentile(ms,90)))
    t.cuda.synchronize()
    print('Time',seed,result,flush=True)
    return result

def main():
    t.manual_seed(5080);t.set_num_threads(2)
    model=Solver().cuda().eval()
    model.load_state_dict(t.load(out/'solver.pt',weights_only=True))
    data={}
    with t.inference_mode(), t.autocast('cuda',dtype=t.bfloat16,cache_enabled=False):
        for s in [*range(2000,2012),*range(4000,4012),101,102,103]:
            data[s],diff=run(model,s)
            data.setdefault('sparse_difference',{})[s]=diff
        data['held']=aggregate([data[s] for s in range(2000,2012)])
        data['held_high']=aggregate([data[s] for s in range(4000,4012)])
        data['galleries']=aggregate([data[s] for s in (101,102)])
        dest=out/'eval.json'
        dest.write_text(json.dumps(data,indent=2))
        data['ms']={}
        for s in (101,102,103):
            data['ms'][s]=bench(model,s)
            dest.write_text(json.dumps(data,indent=2))
if __name__=='__main__':main()

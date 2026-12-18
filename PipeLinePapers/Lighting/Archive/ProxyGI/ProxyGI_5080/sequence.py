"""Online 4-receiver reuse, one fresh ray per receiver/frame in evaluation.
Analytic cosine-integrated rectangle reference. Run with python sequence.py.
"""
from pathlib import Path
import torch as t
import json, math, time
from torch import nn

dev = "cuda"
t.manual_seed(281)
t.set_num_threads(2)
rand = lambda *s: t.rand(*s,device=dev)
idx=t.arange(16,device=dev)
pid=(idx//8)*2+(idx%4)//2
pool=nn.functional.one_hot(pid,4).float()/4
offset=t.tensor([[-1,-1],[-1,1],[1,-1],[1,1]],device=dev)
sign=t.tensor([[-1,-1],[1,-1],[1,1],[-1,1]],device=dev)

def rect(lo,hi):
    # Integral of cos(theta)/pi over the rectangular footprint at unit z.
    v=(lo+hi)[...,None,:]*.5+(hi-lo)[...,None,:]*.5*sign
    v=t.cat((v,t.ones_like(v[...,:1])),dim=-1)
    s=t.linalg.cross(v,v.roll(-1,-2))
    mag=s.norm(dim=-1)
    angle=t.atan2(mag,(v*v.roll(-1,-2)).sum(-1))
    return ((s[...,2]*angle/mag.clamp_min(1e-9)).sum(-1)/(2*math.pi)).clamp(0,1)*((hi>lo).all(-1))

def rollout(n,steps,train,mode):
    loc=offset[None]*rand(n,1,1)*(.4 if mode=='wide' else .07)
    center=(rand(n,1,2)-.5)*1.7
    size=.2+rand(n,1,2)
    start=rand(n,1,2)-.5
    half=.08+rand(n,1,2)*.42
    amp=(rand(n,1,2)-.5)*1.15
    speed=rand(n,1,1)*.23
    if mode=='fast': speed*=4
    phase=rand(n,1,1)*6.28
    high=.5+rand(n,1)*3
    base=.02+rand(n,1)*.25
    a=center-loc-size
    b=center-loc+size
    hist=t.zeros(n,16,device=dev)
    age=t.full_like(hist,-1)
    last=start+amp*phase.sin()
    old_power=1.
    data=[]
    for frame in range(steps):
        block=start+amp*(phase+frame*speed).sin()
        power=[1.,0.,1.,.35][(frame//16)%4] if mode!='steady' else 1.
        # Receiver-relative slopes. The blocker is at z=0.5.
        c=2*(block-loc-half)
        d=2*(block-loc+half)
        valid=age>=0
        fill=hist.sum(1,True)/valid.sum(1,True).clamp_min(1)
        m=t.where(valid,hist,fill)
        coarse=(m@pool)[:,pid]
        low=coarse-fill
        fine=m-coarse
        scale=fill+1e-5
        motion=(block-last).norm(dim=-1)
        x=t.cat([low.square().mean(1,True).sqrt()/scale,
                 fine.square().mean(1,True).sqrt()/scale,
                 m.amax(1,True)/scale,valid.float().mean(1,True),
                 age.clamp_min(0).mean(1,True)/8,motion,
                 loc[:,0,:1].abs(),t.full_like(fill,power),
                 t.full_like(fill,power-old_power)],1)
        # Random directions only after the features have been frozen.
        u,v=rand(2,n,4,2 if train else 1)
        angle=2*t.pi*v
        ray=(u/(1-u)).sqrt()[...,None]*t.stack((angle.cos(),angle.sin()),-1)
        def inside(p,q):
            return ((ray>p[:,:,None])&(ray<q[:,:,None])).all(-1)
        y=(base[...,None]+power*high[...,None]*inside(a,b)).masked_fill(inside(c,d),0)
        keys=(u*4).long()*4+(v*4).long()
        def at(z):
            return z.gather(1,keys.flatten(1)).reshape_as(y)
        rays=t.stack([y,at(low),at(fine)],-1)
        if train:
            data.append((x,rays[:,:,0]-rays[:,:,1]))
        else:
            ref=base*(1-rect(c,d))+power*high*(rect(a,b)-rect(t.maximum(a,c),t.minimum(b,d)))
            data.append((x,rays[:,:,0],ref))
        # Only the first sample enters the next frame, average collisions.
        j=keys[:,:,0]
        count=t.zeros_like(m).scatter_add_(1,j,t.ones_like(y[:,:,0]))
        val=t.zeros_like(m).scatter_add_(1,j,y[:,:,0])/count.clamp_min(1)
        hist=t.where(count>0,val,hist)
        age=t.where(count>0,0.,age+valid.float())
        last,old_power=block,power
    return [t.stack(seq) for seq in zip(*data)]

def predict(samples,w):
    return samples[...,0]-(samples[...,1:]*w.unsqueeze(-2)).sum(-1)

def affine(x):
    return t.cat([t.ones_like(x[...,:1]),x],-1)

t.cuda.reset_peak_memory_stats()
t.cuda.synchronize()
start_time=time.perf_counter()
x,z=rollout(2048,64,True,'mixed')
x,z=x.flatten(0,1),z.flatten(0,1)
# Same paired training data for fixed, affine and nonlinear models.
def fit(f):
    design=(f[:,None,None,:]*z[:,:,1:,None]).flatten(2).flatten(0,1).double()
    eye=t.eye(design.shape[1],device=dev)
    return t.linalg.solve(design.T@design+1e-4*eye,design.T@z[:,:,0].flatten().double()).reshape(2,-1).float()
fixed=fit(t.ones_like(x[:,:1])).T.clamp(0,1)
linear=fit(affine(x))
def model(k):
    return nn.Sequential(nn.Linear(9,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,k),nn.Sigmoid()).to(dev)
net=model(2)
single=model(1)
opt=t.optim.AdamW([*net.parameters(),*single.parameters()],lr=.004,fused=True)
for step in range(1500):
    j=t.randint(len(x),(1024,),device=dev)
    f,s=x[j],z[j]
    with t.autocast('cuda',dtype=t.bfloat16):
        w1,w2=single(f),net(f)
    loss=(predict(s,w2.float()).square()+predict(s,w1.float()).square()).mean()/2
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
t.cuda.synchronize()
out={'train_s':time.perf_counter()-start_time,'train_alloc_MiB':t.cuda.max_memory_allocated()/2**20,
     'train_reserved_MiB':t.cuda.max_memory_reserved()/2**20,'train_seed':281,'test_seed_start':912,
     'fixed':fixed.tolist(),'params_mlp2':sum(p.numel() for p in net.parameters()),'tests':{}}
@t.no_grad()
def evaluate(mode):
    X,S,ref=rollout(1024,64,False,mode)
    raw=S[...,0]
    def smooth(frames,reset):
        ema=[frames[0]]
        for i,value in enumerate(frames[1:],1):
            changed=reset and mode!='steady' and i%16==0
            ema.append(value if changed else .8*ema[-1]+.2*value)
        return t.stack(ema)
    preds={'raw':raw,'fixed':predict(S,fixed),'affine':predict(S,(affine(X)@linear.T).clamp(0,1)),
           'mlp1':predict(S,single(X)),'mlp2':predict(S,net(X))}
    for name in ['raw','affine','mlp2']:
        preds[name+'_ema']=smooth(preds[name],False)
        preds[name+'_reset']=smooth(preds[name],True)
    report={}
    per_seq={}
    for name,p in preds.items():
        e=(p-ref).double()
        per_seq[name]=e.square().mean((0,2))
        report[name]={'mse':e.square().mean().item(),'mean_error':e.mean().item(),
                      'negative_fraction':(p<0).float().mean().item(),
                      'transition_mse':e[[16,32,48]].square().mean().item(),
                      'delta_error_mse':e.diff(dim=0).square().mean().item()}
    for suffix in ['','_ema','_reset']:
        for baseline in (['raw','affine','mlp1','fixed'] if not suffix else ['raw','affine']):
            d=per_seq['mlp2'+suffix]-per_seq[baseline+suffix]
            report['mlp2'+suffix+'_minus_'+baseline+suffix+'_95ci']=(d.mean()+t.tensor([-1.96,1.96],device=dev)*d.std()/len(d)**.5).tolist()
    return report
for k,mode in enumerate(['mixed','steady','fast','wide']):
    t.manual_seed(912+k)
    out['tests'][mode]=evaluate(mode)
    print(mode,{m:round(v['mse'],6) for m,v in out['tests'][mode].items() if isinstance(v,dict)})
print(out['train_s'],out['train_alloc_MiB'])
Path(__file__).with_name('sequence_results.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
# Save tiny learned gates as plain JSON so they can be inspected independently.
Path(__file__).with_name('sequence_weights.json').write_text(json.dumps({
    'affine':linear.tolist(),'mlp2':{k:v.tolist() for k,v in net.state_dict().items()}}),encoding='utf8')

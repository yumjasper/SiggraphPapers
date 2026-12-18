"""Two-band control variate pilot. Run with python pilot.py (CUDA PyTorch).
No external data. Each item is a diffuse receiver in a random two-plane scene.
Statistics are conditional single-ray variances, not image MSE or frame times.
"""
import json
import time
from pathlib import Path
import torch as t
from torch import nn

dev = 'cuda'
t.manual_seed(20261216)
t.set_num_threads(2)
grid = t.arange(16, device=dev)
uv0 = t.stack([grid // 4, grid % 4], -1)
parent = (grid // 8) * 2 + (grid % 4) // 2
pool = nn.functional.one_hot(parent, 4).float() / 4
rand = lambda *shape: t.rand(*shape, device=dev)

def slope(uv):
    # Cosine weighted hemisphere. Ray intersection with plane z=1.
    u, v = uv.unbind(-1)
    a = 2*t.pi*v
    return t.sqrt(u / (1-u).clamp_min(1e-7))[...,None]*t.stack([a.cos(), a.sin()], -1)

def scene(n, pairs=1, mode='mixed'):
    # Unit diffuse floor at the origin. A two-tone ceiling at z=1 and
    # an opaque, dark rectangular blocker at z=0.5. Scalar linear radiance.
    center = (rand(n,1,2)-.5)*2
    extent = .22 + rand(n,1,2)*1.05
    block = (rand(n,1,2)-.5)*1.25
    half = .06 + rand(n,1,2)*.43
    if mode == 'thin':
        half[:,:,0] *= .12
        extent[:,:,1] *= .35
    delta = (rand(n,1,2)-.5)*rand(n,1,1)*1.6
    if mode == 'static':
        delta.zero_()
    if mode == 'jump':
        delta *= 4
    base = .02 + rand(n,1)*.35
    high = .5 + rand(n,1)*3
    def trace(uv, pos):
        xy = slope(uv)
        lit = ((xy-center).abs() < extent).all(-1)
        occ = ((.5*xy-pos).abs() < half).all(-1)
        return (base+lit*high).masked_fill(occ, 0)
    hist = trace((uv0+rand(n,16,2))/4, block)
    coarse = (hist @ pool)[:,parent]
    mean = hist.mean(1,True)
    low, fine = coarse-mean, hist-coarse
    scale = mean + 1e-5
    # Only pre-sample data. Motion is the object's displacement in scene units.
    motion = delta.norm(dim=-1)
    feat = t.cat([low.square().mean(1,True).sqrt()/scale,
                  fine.square().mean(1,True).sqrt()/scale,
                  (hist==0).float().mean(1,True),
                  hist.amax(1,True)/scale, motion, motion.square()],1)
    uv = rand(n,pairs*2,2)
    idx = (uv*4).long()
    ids = idx[:,:,0]*4+idx[:,:,1]
    def diff(x):
        return x[:,0::2]-x[:,1::2]
    return feat, diff(trace(uv,block+delta)), diff(low.gather(1,ids)), diff(fine.gather(1,ids))

def net(outputs):
    return nn.Sequential(nn.Linear(6,32),nn.SiLU(),nn.Linear(32,32),
                         nn.SiLU(),nn.Linear(32,outputs),nn.Sigmoid()).to(dev)

def residual(y,l,h,w):
    return y-w[:,:1]*l-w[:,-1:]*h

def sync_time():
    t.cuda.synchronize()
    return time.perf_counter()

one, two = net(1), net(2)
opt = t.optim.AdamW([*one.parameters(),*two.parameters()],lr=.004, fused=True)
t.cuda.reset_peak_memory_stats()
start = sync_time()
for step in range(1000):
    x,y,l,h = scene(1024)
    with t.autocast('cuda',dtype=t.bfloat16):
        w1,w2 = one(x),two(x)
    loss = sum(residual(y,l,h,w.float()).square().mean()/2 for w in (w1,w2))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
training = sync_time()-start
peak = t.cuda.max_memory_allocated()/2**20
reserved = t.cuda.max_memory_reserved()/2**20

@t.no_grad()
def evaluate():
    t.manual_seed(411)
    # Non-neural baselines, fitted on a separate draw of training scenes.
    x,y,l,h = scene(32768,8)
    fixed = t.stack([(y*z).sum()/z.square().sum() for z in (l,h)])[None].clamp(0,1)
    def features(v):
        return t.cat([t.ones_like(v[:,:1]),v],1)
    # Fit two affine gates via least squares on the very same paired objective.
    X = features(x)
    mat = t.cat([X[:,None]*z[:,:,None] for z in (l,h)],2).reshape(-1,14).double()
    coeff = t.linalg.solve(mat.T@mat+1e-5*t.eye(14,device=dev),mat.T@y.flatten().double()).reshape(2,7).float()
    results = {}
    for k,mode in enumerate(['mixed','static','jump','thin']):
        t.manual_seed(901+k)
        chunks = []
        for _ in range(16):
            x,y,l,h = scene(1024,64,mode)
            methods = {'raw':y,'full':y-l-h,'fixed2':residual(y,l,h,fixed),
                       'affine2':residual(y,l,h,(features(x)@coeff.T).clamp(0,1)),
                       'mlp1':residual(y,l,h,one(x)), 'mlp2':residual(y,l,h,two(x))}
            chunks.append(t.stack([v.square().mean(1)/2 for v in methods.values()],1))
        values = t.cat(chunks).double()
        stats = dict(zip(methods,values.mean(0).tolist()))
        for name in ['affine2','mlp1','fixed2','raw']:
            gap = values[:,-1]-values[:,list(methods).index(name)]
            stats['mlp2_minus_'+name+'_95ci'] = (gap.mean()+t.tensor([-1.96,1.96],device=dev)*gap.std()/len(gap)**.5).tolist()
        results[mode] = stats
    return fixed.tolist(),results

fixed,stats = evaluate()
report = dict(device=t.cuda.get_device_name(),torch=t.__version__,seed=20261216,
              train_seconds_both=training,train_peak_allocated_MiB=peak,
              train_peak_reserved_MiB=reserved,parameters_two=sum(p.numel() for p in two.parameters()),
              fixed_weights=fixed,scenes_per_test=16384,pairs_per_scene=64,variance=stats)
output = json.dumps(report,indent=2)
print(output)
Path(__file__).with_name('pilot_results.json').write_text(output+'\n',encoding='utf8')

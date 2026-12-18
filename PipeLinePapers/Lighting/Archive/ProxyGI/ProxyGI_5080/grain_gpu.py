"""Fixed-area scaling test on the original Stanford Happy Buddha scene.
The attention stack is an inference cost surrogate, not a learned renderer.
Run mesh_visibility.py --fetch first if the archive is not cached.
"""
import json
import torch
from torch import nn
from torch.nn import functional as F
from mesh_visibility import (cp, np, ROOT, ARCHIVE, load_archive, build, outside_queries,
                             launch, summarize)


class Block(nn.Module):
    def __init__(self,d=128):
        super().__init__()
        self.n1=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d)
        self.proj=nn.Linear(d,d)
        self.mlp=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))

    def forward(self,x):
        b,w,d=x.shape
        q,k,v=self.qkv(self.n1(x)).view(b,w,3,4,d//4).permute(2,0,3,1,4).unbind()
        y=F.scaled_dot_product_attention(q,k,v)
        x=x+self.proj(y.transpose(1,2).reshape(b,w,d))
        return x+self.mlp(x)


def patches(mesh,groups,side):
    # One square receiver per group normal to x or z, and one compact fixed
    # transmitter. The checker conservatively enlarges both endpoint boxes
    # to the larger radius. Each child covers 1/(side*side) of the receiver.
    baseline=outside_queries(mesh,groups)
    small=.0004
    radius=.025
    baseline[:,0,3]=small
    baseline[:,1,3]=radius/side
    # Use the endpoint coordinate placed exactly at +.58*extent by the generator.
    dims=np.ptp(mesh.reshape(-1,3),axis=0)
    axis=np.argmin(abs(baseline[:,1,[0,2]]/dims[[0,2]]-.58),axis=1)*2
    q=np.repeat(baseline[:,None,:,:],side**2,axis=1)
    i,j=np.mgrid[:side,:side].reshape(2,-1)
    q[:,:,1,1]+=radius*((2*i+1)/side-1)
    q[np.arange(groups),:,1,2-axis]+=radius*((2*j+1)/side-1)
    np.testing.assert_allclose(q[:,:,1,:3].astype(float).mean(1),baseline[:,1,:3],atol=2e-7)
    return np.ascontiguousarray(q.reshape(-1,2,4))


def timer(run,reps=41):
    stream=torch.cuda.current_stream()
    for _ in range(5):
        run()
    stream.synchronize()
    events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
            for _ in range(reps)]
    for a,b in events:
        a.record(stream)
        run()
        b.record(stream)
    stream.synchronize()
    ms=[a.elapsed_time(b) for a,b in events]
    return dict(median_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)),
                samples=ms)


@torch.inference_mode()
def trial(net,scene,q,groups):
    tokens=len(q)
    x=torch.randn(tokens//32,32,128,device="cuda",dtype=torch.bfloat16)
    for _ in range(3):
        net(x)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        y=net(x)
    graph.replay()
    assert torch.isfinite(y).all().item()
    record=dict(tokens=tokens,attention=timer(graph.replay))
    for key,cap in [('complete',0),('cap128',128),('one_per_parent',0)]:
        sub=q if key!='one_per_parent' else q.reshape(groups,-1,2,4)[:,0].copy()
        stats=cp.empty((len(sub),6),cp.int32)
        def check():
            launch(scene,sub,stats,4,cap)
        def both():
            graph.replay()
            check()
        motion=timer(check)
        serial=timer(both)
        raw=stats.get()
        record[key]=dict(queries=len(sub),check=motion,joint=serial,**summarize(raw,4))
    return record


def run(groups=512):
    torch.manual_seed(5080)
    data=load_archive(ARCHIVE,[''],True)
    mesh=data['']
    scene=build(cp.asarray(mesh),cp.asarray(data['_index']))
    cp.cuda.Stream.null.synchronize()
    s=torch.cuda.Stream()
    runs={}
    with torch.cuda.stream(s),cp.cuda.ExternalStream(s.cuda_stream):
        assert cp.cuda.get_current_stream().ptr==s.cuda_stream
        net=nn.Sequential(Block(),Block()).to('cuda',dtype=torch.bfloat16).eval()
        for side in (1,2,4,8,16):
            q=cp.asarray(patches(mesh,groups,side))
            rec=trial(net,scene,q,groups)
            runs[str(side)]=rec
            print(side,len(q),'net',round(rec['attention']['median_ms'],4),flush=True)
            for key in ('complete','cap128','one_per_parent'):
                row=rec[key]
                print(key,'query, both, P95, determined, packets',
                      *(round(t,5) for t in [row['check']['median_ms'],row['joint']['median_ms'],
                        row['joint']['p95_ms'],(row['clear']+row['blocked'])/row['queries'],
                        row['packets'][0]]),flush=True)
    return dict(groups=groups,triangles=len(mesh),torch=torch.__version__,cupy=cp.__version__,
                gpu=torch.cuda.get_device_name(),model_parameters=sum(p.numel() for p in net.parameters()),
                scope='Untrained two-block BF16 geometry cost surrogate. Serial GPU events on same stream; no decoder, training, data movement, scheduling, graph build or correction.',
                runs=runs)


if __name__=='__main__':
    (ROOT/'grain_gpu.json').write_text(json.dumps(run(),indent=2,allow_nan=False)+'\n',encoding='utf8')

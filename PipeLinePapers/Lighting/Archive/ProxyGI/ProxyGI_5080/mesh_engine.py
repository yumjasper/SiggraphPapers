import sys, tempfile, os, time, json
from pathlib import Path
sys.path.insert(0,str(Path(tempfile.gettempdir())/'proxygi_lib'))
import cupy as cp
import numpy as np
from gallery_mesh import gallery
root=Path(__file__).resolve().parent
out=root/'mesh_run'
out.mkdir(exist_ok=True)
mod=cp.RawModule(code=(root/'proxy.cu').read_text('utf8'))
render,prepare,gate=[mod.get_function(s) for s in ['render','prepare','gate']]
sync=cp.cuda.Stream.null.synchronize
methods=['PT','Affine','MLP']
def light(k):
    return [(-.85,.65,19.),(.78,-.62,16.),(.22,.77,8.)][(k//8)%3]

class Engine:
    def __init__(self,seed,w,export=False):
        self.w=w;self.h=w*3//4
        n=self.w*self.h;self.n=n;self.tiles=n//16
        tri,bvh=gallery(seed,out/f'gallery{seed}.obj' if export else None)
        self.tri=cp.asarray(tri);self.tree=cp.asarray(bvh)
        def empty(*dims):return cp.empty(dims,cp.float32)
        self.hist=empty(n,4);self.fresh=empty(n,4);self.band=empty(n,6)
        self.feature=empty(self.tiles,10);self.gates=empty(self.tiles,2)
        self.image=empty(self.h,w,3);self.gi=empty(self.h,w,3)
        self.pairs=cp.zeros((n,3,3),'f')
        self.weights={1:cp.zeros(20,'f'),2:cp.zeros(1442,'f')}
    def load(self):
        data=np.load(out/'weights.npz')
        self.weights={j:cp.asarray(data[methods[j]]) for j in (1,2)}
    def frame(self,mode,spp,seed,light,prev=None,events=None):
        x,z,p=light
        f=np.float32
        if mode:
            x0,z0,p0=prev or light
            prepare(((self.tiles+127)//128,),(128,),(np.int32(self.tiles),np.int32(prev is None),
                f(np.hypot(x-x0,z-z0)),f(p/20),f((p-p0)/20),self.hist,self.fresh,self.band,self.feature))
            if events:events[0].record()
            if mode!=3:
                gate(((self.tiles*(32 if mode==2 else 1)+127)//128,),(128,),
                     (np.int32(self.tiles),np.int32(mode),self.feature,self.weights[mode],self.gates))
            if events:events[1].record()
        n=int(spp)
        args=(self.tri,self.tree,np.int32(len(self.tree)),np.int32(self.w),np.int32(self.h),
              np.uint32(seed),np.int32(n),np.int32(round((spp-n)*self.tiles)),f(x),f(z),f(p),
              np.int32(mode),self.band,self.gates,self.fresh,self.image,self.gi,self.pairs)
        render(((self.n+127)//128,),(128,),args)

def train():
    import torch as t
    from torch import nn
    t.manual_seed(1108);t.set_num_threads(2)
    rng=np.random.default_rng(781)
    t.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    feats=[];pairs=[]
    for j in range(12):
        e=Engine(j+1,128)
        e.gates.fill(0)
        prev=None
        for k in range(16):
            if k%5==0:
                x,z,p=rng.uniform([-1.5,-1.1,5],[1.5,1.2,26])
            L=(x+.04*k,z,p)
            e.frame(3,2,200000+j*16+k,L,prev)
            feats.append(e.feature.copy());pairs.append(e.pairs.copy())
            prev=L
    X=cp.concatenate(feats);Y=cp.concatenate(pairs)
    sync()
    pre=time.perf_counter()
    x=t.as_tensor(X,device='cuda').repeat_interleave(16,0)
    y=t.as_tensor(Y,device='cuda')
    # Paired RGB least squares with output clipping in deployment.
    xx=t.zeros((20,20),device='cuda',dtype=t.double)
    xy=t.zeros(20,device='cuda',dtype=t.double)
    for a,b in zip(x.chunk(32),y.chunk(32)):
        matrix=(b[:,1:,:,None]*a[:,None,None,:]).transpose(1,2).reshape(-1,20).double()
        xx+=matrix.T@matrix;xy+=matrix.T@b[:,0].reshape(-1).double()
    aff=t.linalg.solve(xx+1e-3*t.eye(20,device='cuda'),xy).float()
    model=nn.Sequential(nn.Linear(9,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,2),nn.Sigmoid()).cuda()
    opt=t.optim.AdamW(model.parameters(),lr=.003,fused=True)
    losses=[]
    for i in range(1800):
        idx=t.randint(len(x),(2048,),device='cuda')
        w=model(x[idx,:9])
        b=y[idx]
        loss=(b[:,0]-(b[:,1:]*w[:,:,None]).sum(1)).square().mean()*.5
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i%200==0:losses.append(loss.item())
    mlp=t.cat([p.detach().ravel() for p in model.parameters()])
    np.savez(out/'weights.npz',Affine=aff.cpu().numpy(),MLP=mlp.cpu().numpy())
    sync()
    end=time.perf_counter()
    # Validate the two fused inference kernels independently of training.
    e.load()
    errors=[]
    for mode in [1,2]:
        gate(((e.tiles*(32 if mode==2 else 1)+127)//128,),(128,),
             (np.int32(e.tiles),np.int32(mode),e.feature,e.weights[mode],e.gates))
        sync()
        a=t.as_tensor(e.feature,device='cuda')
        expected=(a@aff.view(2,10).T).clamp(0,1) if mode==1 else model(a[:,:9])
        errors.append((expected-t.as_tensor(e.gates,device='cuda')).abs().max().item())
    assert max(errors)<.0001
    stats=dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),torch=t.__version__,
               cupy=cp.__version__,rows=len(y),generate_s=pre-start,fit_s=end-pre,
               torch_peak_MiB=t.cuda.max_memory_allocated()/2**20,cupy_pool_MiB=cp.get_default_memory_pool().total_bytes()/2**20,
               gate_errors=errors,train_loss_samples=losses)
    print(stats,flush=True)
    (out/'train.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
    train()
    from PIL import Image
    for seed in [101,102]:
        e=Engine(seed,384,True)
        e.frame(0,32,100,light(0))
        color=e.image.get()
        print(seed,len(e.tri),color.mean(),color.max(),e.gi.get().mean(),flush=True)
        Image.fromarray((255*(color/(1+color))**(1/2.2)).astype('uint8')).save(out/f'check{seed}.png')

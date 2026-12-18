"""GPU raster inputs and offline label loading. Inference needs only triangles and a lamp."""
import sys,tempfile
from pathlib import Path
import numpy as np
import torch as t
sys.path.insert(0,str(Path(tempfile.gettempdir())/'proxygi_lib'))
import cupy as cp
from gallery_mesh import gallery
root=Path(__file__).resolve().parent
out=root/'solver_run'
module=cp.RawModule(code=(root/'solver_raster.cu').read_text('utf8'))
depth,features,check=[module.get_function(s) for s in ['depth','features','check']]
def launch(fn,grid,*args,threads=128):
    # Both libraries use the current CUDA device, torch owns every buffer.
    def convert(a):
        if isinstance(a,t.Tensor):
            assert a.is_cuda and a.is_contiguous()
            return np.uint64(a.data_ptr())
        return np.int32(a) if isinstance(a,int) else np.float32(a)
    fn(grid,(threads,),tuple(map(convert,args)),stream=cp.cuda.ExternalStream(t.cuda.current_stream().cuda_stream))

def tiles(y):
    h,w,c=y.shape
    return y.reshape(h//8,8,w//8,8,c).transpose(1,2).reshape(1,-1,64,c)
def image(x,w):
    c=x.shape[-1]
    return x.reshape(-1,w//8,8,8,c).transpose(1,2).reshape(-1,w,c)

class Raster:
    def __init__(self,tri,w,h,lx,lz,diag=0,R=256,P=12):
        assert tri.dtype==t.float32 and tri.shape[1]==16 and not (w%8 or h%8)
        self.w,self.h=w,h
        self.args=R,float(lx),float(lz),int(diag)
        self.tri=tri
        self.cam=t.empty((h,w),dtype=t.int64,device='cuda')
        self.atlas=t.empty((20,R,R),dtype=t.int64,device='cuda')
        self.x=t.empty((1,w*h//64,64,16),device='cuda')
        self.surf=t.empty((1,P*P,16),device='cuda')
        self.P=P
    def base(self,refine=True):
        n=20 if refine else 4
        self.cam.fill_(-1);self.atlas[:n].fill_(-1)
        self.x.zero_();self.surf.zero_()
        launch(depth,(len(self.tri),n+1),self.tri,self.cam,self.atlas,self.w,self.h,*self.args)
        launch(features,((max(self.w*self.h,self.P**2)+127)//128,),self.tri,self.cam,self.atlas,self.w,self.h,*self.args,self.P,self.x,self.surf)
        return self.x,self.surf
    def fine(self,ids):
        assert ids.dtype==t.long and ids.shape[0]==1
        a=t.empty((1,ids.numel(),64,1),device='cuda')
        launch(check,((ids.numel()+1)//2,),self.x,self.atlas,*self.args,ids,ids.numel(),a)
        return a

def scene(seed):
    if seed==103:
        y=t.tensor(np.load(root/'mesh_run/roomDeep.npy'),device='cuda')
        return Raster(t.tensor(gallery(seed)[0],device='cuda'),512,512,-.86109127,.92453656,13350),tiles(y)
    with np.load(out/'labels'/f'{seed}.npz') as a:
        y=t.tensor(a['y'],device='cuda')
        tri=t.tensor(a['tri'],device='cuda')
        return Raster(tri,y.shape[1],y.shape[0],*a['light'][:2],round(a['light'][2]*1000) if seed>=3000 else 0),tiles(y)
def sample(s):
    raster,y=scene(s)
    x,z=raster.base()
    f=raster.fine(t.arange(x.shape[1],device='cuda')[None])
    return x,z,f,y
if __name__=='__main__':
    for s in (1000,101,102,2000,103):
        x,z,f,y=sample(s)
        d=y[...,:3]-y[...,3:] if s!=103 else y
        print(s,x.shape,z[...,9].mean().item(), 'Dmean / D4 / D16 / error4 / error16 / miss / max',
              [round(float(u),5) for u in (d.mean(),(x[...,6:9]*x[...,9:10]).mean(),(x[...,6:9]*f).mean(),(d-x[...,6:9]*x[...,9:10]).abs().mean(),(d-x[...,6:9]*f).abs().mean(),(x[...,6]==0).float().mean(),x.max())])

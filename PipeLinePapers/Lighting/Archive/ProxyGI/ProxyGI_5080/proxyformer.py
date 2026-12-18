"""Trainable V2 student. Requires the pinned RenderFormer-Studio source and
checkpoints documented in PROXYFORMER.md. No path tracing or rasterizer."""
import os,sys,tempfile,json,time,math
from pathlib import Path
os.environ.update(ATTN_IMPL='sdpa',DISABLE_FLEX_COMPILE='1')
base=Path(os.getenv('PROXYFORMER_HOME',str(Path(tempfile.gettempdir())/'proxygi_rf')))
sys.path[:0]=[str(base/'libs'),str(base/'rf2/src')]
import torch as t
from torch import nn
import torch.nn.functional as F
import numpy as np
from renderformer import RenderFormerV2Pipeline
from renderformer.models import attention as attn
from renderformer.data import SceneData
from safetensors.torch import load_file,save_file
from gallery_mesh import gallery
out=Path(__file__).resolve().parent/'student_run'
out.mkdir(exist_ok=True)
t.set_num_threads(4)
t.backends.cuda.matmul.allow_tf32=True
t.backends.cudnn.allow_tf32=True
def mark():
    t.cuda.synchronize()
    return time.perf_counter()

class Windows:
    """One unpadded scene. Sink rows see every key; all rows see sink keys.
    Only the local key ranges needed by a block are materialized."""
    def __init__(self,sink_num,window_size,lengths):
        assert len(lengths)==1
        self.g=int(sink_num.item());self.n=int(lengths.item())
        self.windows=[]
        for start in range(self.g,self.n,256):
            end=min(self.n,start+256)
            l=max(self.g,start-window_size);r=min(self.n,end+window_size)
            q=t.arange(start,end,device=lengths.device)
            k=t.arange(l,r,device=lengths.device)
            mask=F.pad((q[:,None]-k).abs()<=window_size,(self.g,0),value=True)
            self.windows.append((start,end,l,r,mask))
def sparse(q,k,v,block_mask):
    b=block_mask
    assert q.size(0)==1 and q.shape[-2]==b.n
    g=b.g
    sdpa=F.scaled_dot_product_attention
    result=[sdpa(q[:,:,:g],k,v)]
    for a,z,l,r,m in b.windows:
        strip=lambda u:t.cat((u[:,:,:g],u[:,:,l:r]),2)
        result.append(sdpa(q[:,:,a:z],strip(k),strip(v),attn_mask=m))
    return t.cat(result,2)
def install():
    # Local process only. Studio builds one layout per scene for all layers.
    attn.create_sliding_sink_mask_mod=Windows
    attn.create_block_mask=lambda layout,*args,**kw:layout
    attn.flex_attention=sparse

def check():
    x=t.randn(3,1,2,1033,64,device='cuda',dtype=t.float32,requires_grad=True)
    m=Windows(t.tensor([53],device='cuda'),256,t.tensor([1033],device='cuda'))
    q=t.arange(m.n,device='cuda')
    mask=((q[:,None]-q).abs()<=256)|(q[:,None]<m.g)|(q[None,:]<m.g)
    a=sparse(*x,m);b=F.scaled_dot_product_attention(*x,attn_mask=mask)
    d=t.randn_like(a)
    ga=t.autograd.grad((a*d).sum(),x)[0];gb=t.autograd.grad((b*d).sum(),x)[0]
    errors=[(a-b).abs().max().item(),(ga-gb).abs().max().item()]
    assert max(errors)<.0002,errors
    return errors

def pipeline():
    from diffusers import AutoencoderKLQwenImage
    vae=AutoencoderKLQwenImage.from_pretrained(base/'vae',torch_dtype=t.float16,
              low_cpu_mem_usage=False).cuda().eval()
    return RenderFormerV2Pipeline.from_pretrained(str(base/'v2'),transformer_subfolder='transformer_512',
            texture_encoder=vae,texture_encoder_is_video=True,texture_encoder_dtype=t.float16,
            environment_encoder=vae,environment_encoder_is_video=True,device='cuda',
            apply_fused_kernels=False,local_files_only=True)

def gpu(a):return t.as_tensor(a,device='cuda',dtype=t.float32)

def power_scale(power,env):
    # Group-exposure equivariance in linear HDR. Preserve all relative colors.
    e=0 if env is None else float(env.max())/4
    return max(float(power.max())/3200,e)

class Builder:
    def __init__(self,pipe):
        from renderformer.models.material.mappers import DiffuseSpecularToLatent,PrincipledBRDFToLatentWithTransmission
        self.pipe=pipe
        def load(cls,name):
            m=cls();m.load_state_dict(load_file(base/'v2'/name/'model.safetensors'))
            return m.eval().cuda()
        self.diff=load(DiffuseSpecularToLatent,'diffspec_mapper')
        self.glass=load(PrincipledBRDFToLatentWithTransmission,'metallic_transmission_mapper')

    @t.no_grad()
    def build(self,seed,kind,exposure=1.,held=False):
        rng=np.random.default_rng(seed)
        tri,_=gallery(103)
        pos=tri[:,:3]
        xyz=np.stack([pos,pos+tri[:,3:6],pos+tri[:,6:9]],1)
        albedo=tri[:,12:15].copy()
        sphere=albedo[:,0]>.84
        stand=(albedo[:,0]>.8)&~sphere
        wall=~(sphere|stand)
        # Vary topology, placements, color and lighting. The exact probe room
        # and camera are excluded from all training batches.
        if not held:
            left=stand&(xyz.mean(1)[:,0]<0)
            xyz[left,:,1]*=rng.uniform(.37,1.37)
            xyz[left,:,2]+=rng.uniform(-.45,.65)
            center=np.array([.92,1.4,.23])
            size=rng.uniform(.64,1.1)
            xyz[sphere]=(xyz[sphere]-center)*size+center+[rng.uniform(-.18,.13),.65*(size-1),rng.uniform(-.23,.19)]
            if seed%3==1:
                # Remove the left pillar completely.
                xyz=xyz[~left];albedo=albedo[~left];sphere=sphere[~left];wall=wall[~left]
            elif seed%3==2:
                # Use an additional short cuboid.
                extra=xyz[left]*[.58,.34,.67]+[.45,0,1.73]
                xyz=np.concatenate([xyz,extra]);albedo=np.vstack([albedo,albedo[left]])
                sphere=np.r_[sphere,np.zeros(len(extra),bool)];wall=np.r_[wall,np.zeros(len(extra),bool)]
            for col in np.unique(albedo,axis=0):
                albedo[(albedo==col).all(-1)]=rng.uniform(.08,.88,3)
        lamp=np.array([[-1.5,13.35,.1],[-.2,13.35,.1],[-.85,13.35,1.2]],'f')
        lamp=np.array([[-1.25,13.35,.7],[-.47218254,13.35,.7],[-.86109127,13.35,1.37360968]],'f')
        if not held:lamp+=rng.uniform([-1.3,-.75,-2],[2.5,.6,1.3])
        lights=[lamp]
        if kind=='multi':lights.append(lamp+[2.8,-.15,-1.1])
        xyz=np.concatenate([xyz,*[v[None] for v in lights]])
        R=np.array([[1,0,0],[0,0,1],[0,-1,0]],'f')
        tr=lambda p:((p-np.array([0,1.85,.5],'f'))@R)/5.
        coords=tr(xyz);vn=np.cross(coords[:,1]-coords[:,0],coords[:,2]-coords[:,0])
        vn/=np.linalg.norm(vn,axis=1,keepdims=True)
        cam=np.eye(4,dtype='f');cam[:3,:3]=R.T;cam[:3,3]=tr([0,1.77,8.5])
        if not held:cam[:3,3]+=rng.uniform([-.11,-.15,-.09],[.11,.08,.08])
        cols,ids=np.unique(albedo,axis=0,return_inverse=True)
        which=int(ids[sphere][0]);N=len(cols)
        ids=np.r_[ids,[N]*len(lights)]
        params=gpu(np.column_stack([np.vstack([cols,[1,1,1]]),np.zeros((N+1,3)),np.ones(N+1)]))
        mat=self.diff(params)
        if kind in ('glass','metal','gloss'):
            par={'glass':[.95,.99,1,0,.04,1.5,1],'metal':[.96,.8,.35,1,.12,1.5,0],
                 'gloss':[.55,.12,.05,.3,.22,1.5,0]}[kind]
            mat[which]=self.glass(gpu([par]))[0]
        raw=t.zeros((N+1,16,32,32),device='cuda')
        raw[:,:9]=mat[:,:,None,None];raw[:,11]=1.
        yy,xx=t.meshgrid(t.arange(32,device='cuda'),t.arange(32,device='cuda'),indexing='ij')
        if kind in ('texture','height'):
            # Share one texture tile across the large subdivided backdrop.
            bg=int(ids[np.flatnonzero(wall & (np.abs(xyz[:-len(lights),:,2].mean(1)+2)<.001))[0]])
            if kind=='texture':
                second=self.diff(gpu([[.06,.16,.53,0,0,0,.9]]))[0]
                raw[bg,:9]=t.where((xx+yy)[None]<17,second[:,None,None],raw[bg,:9])
            else:
                raw[bg,15]=.06*t.sin(xx*.18)*t.sin(yy*.18)
        env=None
        if kind=='env':
            y,x=t.meshgrid(t.linspace(-1,1,256,device='cuda'),t.linspace(-1,1,512,device='cuda'),indexing='ij')
            env=exposure*(gpu([.15,.21,.38])[:,None,None]+gpu([3.7,2.2,1.])[:,None,None]*t.exp(-32*((x-.2)**2+(y+.2)**2)))
        raw[-1,12:15]=3200*exposure/len(lights)
        gain=power_scale(raw[:,12:15],env)
        if gain<=0:raise ValueError('Dark scenes bypass rendering and return zeros.')
        raw[:,12:15]/=gain
        if env is not None:env/=gain
        tex=self.pipe.encode_texture(raw,dtype=t.float16)
        vol=None
        if kind=='fog':
            points=t.cartesian_prod(t.linspace(-.34,.34,6),t.linspace(-.2,.2,5),t.linspace(-.25,.25,5)).cuda()
            vol=dict(position=points,density=gpu(np.full((len(points),64),.8)),
                rotation=t.zeros_like(points),scale=t.full_like(points,.12),
                scattering=t.ones_like(points)*2.5,absorption=t.ones_like(points)*.22)
        return SceneData(Path('synthetic'),gpu(coords),tex[ids],gpu(np.repeat(vn[:,None],3,1)),gpu(cam[None]),
                       gpu([[np.degrees(2*np.arctan(.5/1.7))]]),gpu(np.eye(4)[None]),
                       light_strength=raw[ids,12:15,0,0],env_map=env,volume=vol),gain

def map_tensors(a,fn):
    if t.is_tensor(a):return fn(a)
    if isinstance(a,dict):return {k:map_tensors(v,fn) for k,v in a.items()}
    if isinstance(a,tuple):return tuple(map_tensors(i,fn) for i in a)
    return a

def capture(pipe,scene,res):
    items=[]
    def grab(module,args,kwargs):
        items.append((args,kwargs))
    handle=pipe.model.register_forward_pre_hook(grab,with_kwargs=True)
    try:
        result=pipe.render_scene(scene,resolution=res,precision='bf16',view_transformer_tf32=False)
    finally:handle.remove()
    assert len(items)==1
    return map_tensors((*items[0],result.raw),lambda a:a.detach().cpu().clone())

def ffns(model):
    return [m for m in model.modules() if isinstance(m,attn.FeedForwardSwiGLU)]

def compressed(model,hidden,stats=None):
    # Reconstruction from empirical second moments of gated activations.
    for idx,m in enumerate(ffns(model)):
        old=m.w1.out_features
        if stats is not None:
            G=stats[idx].cuda()
            proj=m.w2.weight.detach().float()
            keep=(G.diag()*proj.square().sum(0)).topk(hidden).indices.sort().values
            omitted=t.ones(old,dtype=t.bool,device='cuda');omitted[keep]=False
            A=G[keep][:,keep].contiguous()
            A.diagonal().add_(A.diagonal().mean()*.035)
            rhs=G[keep][:,omitted]@proj[:,omitted].T
            fitted=proj[:,keep]+t.linalg.solve(A,rhs).T
        for key in ('w1','w2','w3'):
            l=getattr(m,key)
            assert l.bias is None
            new=nn.Linear(hidden,l.out_features,bias=False,device=l.weight.device) if key=='w2' else nn.Linear(l.in_features,hidden,bias=False,device=l.weight.device)
            if stats is not None:new.weight.data.copy_(fitted if key=='w2' else l.weight.detach()[keep])
            setattr(m,key,new)
    return model
if __name__=='__main__':
    install()
    print('kernel',check(),flush=True)
    pipe=pipeline()
    print('FFNs',len(ffns(pipe.model)),flush=True)
    build=Builder(pipe)
    for kind in ['diffuse','fog','env','glass']:
        scene,_=build.build(103,kind,held=True)
        a,k,y=capture(pipe,scene,256)
        print(kind,y.shape,y.mean().item(),flush=True)

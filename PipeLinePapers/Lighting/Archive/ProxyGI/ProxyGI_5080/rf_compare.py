"""Single-scene diagnostic, official RenderFormer-Studio checkout b128481a in TEMP/proxygi_rf/rf2."""
from pathlib import Path
import sys,tempfile,numpy as np,time,json
from gallery_mesh import gallery
base=Path(tempfile.gettempdir())/'proxygi_rf'
sys.path[:0]=[str(base/'libs'),str(base/'rf2/src')]
import torch as t
from renderformer import RenderFormerPipeline,RenderFormerV2Pipeline
from renderformer.data import SceneData
from PIL import Image
out=Path(__file__).parent/'mesh_run'
t.set_num_threads(4)
def make(ver,pipe):
    tri,_=gallery(103)
    pos=tri[:,:3]
    xyz=np.stack([pos,pos+tri[:,3:6],pos+tri[:,6:9]],1)
    lamp=np.array([[-1.25,13.35,.7],[-.47218254,13.35,.7],[-.86109127,13.35,1.37360968]],'f')
    xyz=np.concatenate([xyz,lamp[None]])
    # Rigid conversion from Y-up to Z-up, all positions in [-.5,.5].
    R=np.array([[1,0,0],[0,0,1],[0,-1,0]],'f')
    tr=lambda p:((p-np.array([0,1.85,.5],'f'))@R)/5.
    vn=np.vstack([tri[:,9:12],[[0,-1,0]]])@R
    cam=np.eye(4,dtype='f')
    cam[:3,:3]=R.T;cam[:3,3]=tr([0,1.77,8.5])
    gpu=lambda x:t.as_tensor(x,dtype=t.float32,device='cuda')
    colors=np.vstack([tri[:,12:15],np.zeros((1,3))])
    mats,idx=np.unique(colors,axis=0,return_inverse=True)
    params=gpu(np.column_stack([mats,np.zeros_like(mats),np.ones(len(mats))]))
    power=gpu(np.where(mats.sum(-1,keepdims=True)==0,3200.,0.)*np.ones((1,3)))
    params[power[:,0]>0,:3]=1
    normal=gpu([[.5,.5,1] if ver==1 else [0,0,1]]*len(mats))
    if ver==2:
        from renderformer.models.material.mappers import DiffuseSpecularToLatent
        from safetensors.torch import load_file
        mapper=DiffuseSpecularToLatent()
        mapper.load_state_dict(load_file(base/'v2/diffspec_mapper/model.safetensors'))
        params=mapper.cuda()(params)
    tex=t.cat([params,normal,power],1)[:,:,None,None].expand(-1,-1,32,32).clone()
    if ver==1:
        q=t.arange(32,device='cuda')
        tex[:,:,q[:,None]+q[None,:]>32]=0
    else:
        tex=pipe.encode_texture(tex,dtype=t.float16)
    return SceneData(Path('room'),gpu(tr(xyz)),tex[idx],gpu(np.repeat(vn[:,None],3,1)),gpu(cam[None]),
                     gpu([[np.degrees(2*np.arctan(.5/1.7))]]),gpu(np.eye(4)[None]),light_strength=power[idx])
@t.inference_mode()
def test(ver):
    kw=dict(device='cuda',apply_fused_kernels=False,local_files_only=True)
    if ver==1:pipe=RenderFormerPipeline.from_pretrained(str(base/'first'),**kw)
    else:
        from diffusers import AutoencoderKLQwenImage
        vae=AutoencoderKLQwenImage.from_pretrained(base/'vae',torch_dtype=t.float16).cuda().eval()
        pipe=RenderFormerV2Pipeline.from_pretrained(str(base/'v2'),transformer_subfolder='transformer_512',
                    texture_encoder=vae,texture_encoder_is_video=True,texture_encoder_dtype=t.float16,
                    environment_encoder=vae,environment_encoder_is_video=True,**kw)
    scene=make(ver,pipe)
    print(ver,scene.texture.shape,flush=True)
    ms=[]
    for i in range(9):
        t.cuda.synchronize();start=time.perf_counter()
        result=pipe.render_scene(scene,resolution=512,precision='fp16')
        t.cuda.synchronize();ms.append((time.perf_counter()-start)*1000)
    hdr=result.hdr[0,0].float().cpu().numpy()
    assert np.isfinite(hdr).all()
    np.save(out/f'rf{ver}.npy',hdr)
    img=np.maximum(hdr,0)*1.7
    Image.fromarray(np.uint8(255*(img/(1+img))**(1/2.2)+.5)).save(out/f'rf{ver}.png')
    record=dict(ms=ms,median_ms=float(np.median(ms[2:])),mean=float(hdr.mean()),triangles=len(scene.triangles))
    print(record)
    (out/f'rf{ver}.json').write_text(json.dumps(record,indent=2))
for ver in sys.argv[1:]:test(int(ver))

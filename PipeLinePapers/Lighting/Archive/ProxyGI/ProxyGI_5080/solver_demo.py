"""Standalone forward pass with frozen weights. No PT references, no BVH traversal or fine tuning.
A custom npz contains triangles [T,3,3] (xyz) and albedo [T,3] (linear RGB).
The Y-up room, camera and one downward lamp follow the training coordinate system.
"""
import argparse,json
from solver_data import np,t,Raster,image,out,gallery
from solver_model import Solver
from PIL import Image

def pack(path):
    with np.load(path) as a:
        v,c=a['triangles'].astype('f'),a['albedo'].astype('f')
    assert v.shape[1:]==(3,3) and c.shape==(len(v),3) and np.isfinite(v).all()
    assert np.all((c>=0)&(c<=1))
    p,u,w=v.transpose(1,0,2)
    e,f=u-p,w-p
    n=np.cross(e,f)
    length=np.linalg.norm(n,axis=1,keepdims=True)
    ok=length[:,0]>1e-7
    if not ok.any():raise ValueError('No nondegenerate faces')
    return np.column_stack([p,e,f,n/np.maximum(length,1e-7),c,np.zeros(len(n))]).astype('f')[ok]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,choices=[101,102,103],default=101)
    parser.add_argument('--mesh',type=str,help='Optional npz in the coordinate system of the selected preset')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--fraction',type=float)
    group.add_argument('--ms',type=float,help='Select the largest measured preset within a profiled p90 target. Requires CUDA graph replay for timing.')
    parser.add_argument('--scale',type=float,default=1.,help='Relative lamp output, applied in linear RGB after solving')
    args=parser.parse_args()
    s=args.seed
    if args.scale<0:parser.error('Negative radiance')
    w,h,lx,lz,high={101:(256,192,-.85,.65,0),102:(256,192,.78,-.62,0),103:(512,512,-.86109127,.92453656,13350)}[s]
    if args.ms is not None:
        if args.mesh:parser.error('The saved timings only apply to the preset meshes.')
        times=json.loads((out/'eval.json').read_text())['ms'][str(s)]
        valid=[q for q,key in [(0,'base'),(.25,'learn'),(.5,'half'),(1,'full')] if times[key]['p90']<=args.ms]
        if not valid:parser.error('No profiled preset fits that time target')
        f=max(valid)
    else:f=.25 if args.fraction is None else args.fraction
    if not 0<=f<=1:parser.error('Fraction must be in [0,1]')
    tri=pack(args.mesh) if args.mesh else gallery(s)[0]
    r=Raster(t.tensor(tri,device='cuda'),w,h,lx,lz,high)
    m=Solver().cuda().eval()
    m.load_state_dict(t.load(out/'solver.pt',weights_only=True))
    with t.inference_mode(),t.autocast('cuda',dtype=t.bfloat16,cache_enabled=False):
        if args.ms is not None:
            # Reusable graph for the selected shape. Measurement excludes setup.
            stream=t.cuda.Stream()
            stream.wait_stream(t.cuda.current_stream())
            with t.cuda.stream(stream):
                for _ in range(4):m.render(r,f)
                stream.synchronize()
                graph=t.cuda.CUDAGraph()
                with t.cuda.graph(graph,stream=stream):rgb,gi,score=m.render(r,f)
                a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(30):graph.replay()
                b.record();b.synchronize()
                print('Measured replay mean (ms)',round(a.elapsed_time(b)/30,4))
        else:rgb,gi,score=m.render(r,f)
        hdr=image(rgb,w).cpu().numpy()*args.scale
        assert np.isfinite(hdr).all() and hdr.min()>=0
        np.savez(out/'preview.npz',rgb=hdr,gi=image(gi,w).cpu().numpy()*args.scale,scores=score.cpu().numpy(),fraction=f)
        a=hdr*1.7
        Image.fromarray(np.uint8(255*(a/(1+a))**(1/2.2)+.5)).save(out/'preview.png')
        print(len(tri),'triangles',round(w*h*f/64),'refined blocks',out/'preview.png')
if __name__=='__main__':main()

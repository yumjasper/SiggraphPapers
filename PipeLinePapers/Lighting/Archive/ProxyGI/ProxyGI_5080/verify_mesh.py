"""Check GPU traversal against brute force float64 ray/triangle intersections."""
from mesh_engine import *
kernel=cp.RawModule(code=(root/'proxy.cu').read_text('utf8')+'''
extern "C" __global__ void validate(const Tri* t,const Node* b,int count,const V* o,const V* d,float* z){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 float best=100.f;
 intersect<false>({t,b,count},o[i],d[i],best);
 z[i]=best;
}''').get_function('validate')
rng=np.random.default_rng(714)
all_stats={}
for seed in (101,102):
    e=Engine(seed,384)
    orig=rng.uniform([-2.45,.01,-1.98],[2.45,3.68,2.9],(1024,3)).astype('f')
    dirs=rng.normal(size=(1024,3)).astype('f')
    dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
    dist=cp.empty(1024,'f')
    kernel((8,),(128,),(e.tri,e.tree,np.int32(len(e.tree)),cp.asarray(orig),cp.asarray(dirs),dist))
    got=dist.get()
    tri=e.tri.get().astype('d')
    a,b,c=tri[:,:3],tri[:,3:6],tri[:,6:9]
    normal=np.cross(b,c)
    # Intersect supporting plane; recover barycentrics from the edge Gram matrix.
    dot=lambda u,v:(u*v).sum(-1)
    bb,cc,bc=dot(b,b),dot(c,c),dot(b,c)
    denom=bb*cc-bc*bc
    expected=[]
    for o,d in zip(orig.astype('d'),dirs.astype('d')):
        t=dot(normal,a-o)/dot(normal,d)
        p=o+t[:,None]*d-a
        pb,pc=dot(p,b),dot(p,c)
        u=(pb*cc-pc*bc)/denom;v=(pc*bb-pb*bc)/denom
        expected.append(np.min(t[(t>1e-5)&(u>=0)&(v>=0)&(u+v<=1)],initial=100.))
    err=np.abs(got-expected)
    assert err.max()<1e-4,err.max()
    e.load()
    for k in range(9):e.frame(2,4,607+k,light(k),light(k-1) if k else None)
    mean_error=float(cp.abs(e.band.reshape(-1,16,6).mean(1)).max())
    assert mean_error<1e-5
    assert cp.isfinite(e.image).all()
    all_stats[seed]=dict(rays=len(got),max_dist_error=err.max(),max_band_mean=mean_error)
    print(seed,all_stats[seed])
(out/'verification.json').write_text(json.dumps(all_stats,indent=2))

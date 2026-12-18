"""GPU microbenchmark for conservative area-pair visibility filtering.

Stanford 3D Scanning Repository, Happy Buddha (Stanford University Computer
Graphics Laboratory). Research only. Original model is not redistributed.
See https://graphics.stanford.edu/data/3Dscanrep/ for terms and citation.
Requires NumPy, CuPy + CUDA, and the official happy_recon.tar.gz archive.
"""
import argparse
import hashlib
import json
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(tempfile.gettempdir())/'proxygi_lib'))
import cupy as cp

ROOT = Path(__file__).resolve().parent
ARCHIVE = Path(tempfile.gettempdir())/'proxygi_happy_recon.tar.gz'
URL = 'https://graphics.stanford.edu/pub/3Dscanrep/happy/happy_recon.tar.gz'
SHA = '409cd294efbfd8244e15a382b95a9423f153b7776e736c9b09f19ec9d3c10ed0'
module = cp.RawModule(code=(ROOT/'mesh_visibility.cu').read_text(encoding='utf8'))
morton,reduce_boxes,check_pairs,flat = [module.get_function(s) for s in
                                        ('morton','reduceBoxes','checkPairs','flat')]
sync = cp.cuda.Stream.null.synchronize
i32 = np.int32


def load_archive(path, names, with_faces=False):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
        raise ValueError("Archive digest mismatch. Expected Stanford happy_recon.tar.gz")
    result = {}
    with tarfile.open(path) as tar:
        for name in names:
            raw = tar.extractfile('happy_recon/happy_vrip'+name+'.ply').read()
            header, body = raw.split(b'end_header\n',1)
            nv = int(header.split(b'element vertex ')[1].splitlines()[0])
            nf = int(header.split(b'element face ')[1].splitlines()[0])
            data = np.fromstring(body, sep=' ',dtype=np.float64)
            vertices = data[:3*nv].reshape(-1,3)
            faces = data[3*nv:].reshape(-1,4).astype(np.int32)
            assert len(faces)==nf and np.all(faces[:,0]==3)
            assert faces[:,1:].min()>=0 and faces[:,1:].max()<nv
            if name=='':
                center = (vertices.max(0)+vertices.min(0))/2
                length = np.ptp(vertices,axis=0).max()
            result[name] = ((vertices-center)/length).astype('f')[faces[:,1:]]
            if with_faces:
                result[name+'_index']=faces[:,1:].copy()
    return result


def neighbors(faces):
    """Only pair exactly two occurrences of a nondegenerate edge in reverse order."""
    a=faces.reshape(-1)
    b=faces[:,[1,2,0]].reshape(-1)
    code=(cp.minimum(a,b).astype(cp.uint64)<<32)|cp.maximum(a,b).astype(cp.uint64)
    ix=cp.argsort(code)
    k=code[ix]
    unique=cp.empty(len(k)-1,dtype=cp.bool_)
    unique[:]=k[1:]==k[:-1]
    unique[1:] &= k[1:-1]!=k[:-2]
    unique[:-1] &= k[1:-1]!=k[2:]
    same=a[ix]
    valid=unique & (same[1:]!=same[:-1]) & (ix[1:]//3!=ix[:-1]//3)
    link=cp.maximum(cp.r_[cp.int32(-1),cp.where(valid,ix[:-1]//3,-1)],
                    cp.r_[cp.where(valid,ix[1:]//3,-1),cp.int32(-1)])
    result=cp.empty(len(k),cp.int32)
    result[ix]=link.astype(cp.int32)
    return result.reshape(-1,3)


def build(gpu,faces=None):
    n = len(gpu)
    key = cp.empty(n,cp.uint32)
    morton(((n+255)//256,), (256,), (gpu, i32(n), key))
    order = cp.argsort(key)
    tri = cp.ascontiguousarray(gpu[order])
    meta = [(0,n)]
    off = 0
    while n>32:
        n = (n+31)//32
        meta.append((off,n))
        off += n
    assert len(meta)<=7
    boxes = cp.empty((max(1,off),6),cp.float32)
    for level,(start,count) in enumerate(meta[1:]):
        src, prev = meta[level]
        reduce_boxes(((prev+255)//256,), (256,),
                     (tri,boxes[src:],i32(prev),boxes[start:],i32(level==0)))
    # level l has ceil(N/32**l) contiguous boxes, offsets in box units.
    result=tri,boxes,cp.asarray(meta,dtype=cp.int32)
    return result if faces is None else (*result,neighbors(faces[order]))


def outside_queries(mesh,n):
    # External emitter and receiver boxes. Shared between all resolutions.
    rng=np.random.default_rng(5080)
    q=np.empty((n,2,4),'f')
    size=np.ptp(mesh.reshape(-1,3),axis=0)
    q[:,:,:3]=rng.uniform(-.62,.62,(n,2,3))*size
    axes=rng.choice([0,2],n)
    q[np.arange(n),0,axes]=-.58*size[axes]
    q[np.arange(n),1,axes]= .58*size[axes]
    q[:,:,3]=.001
    return q


def patch_queries(mesh,n,with_tri=False):
    # Real surface patches: enclosing cubes of opposed, strictly facing triangles.
    # Retain all original triangles (even the two endpoints), deliberately
    # pessimistic at contacts. These queries expose the self-contact problem.
    rng=np.random.default_rng(1108)
    out=[]
    geometry=[]
    while sum(map(len,out))<n:
        pair=mesh[rng.integers(len(mesh),size=(n*4,2))]
        c=pair.mean(axis=2)
        normal=np.cross(pair[:,:,1]-pair[:,:,0],pair[:,:,2]-pair[:,:,0])
        norm=np.linalg.norm(normal,axis=-1)
        normal/=np.maximum(norm[...,None],1.e-20)
        delta=c[:,1]-c[:,0]
        facing=np.einsum('qad,qd->qa',normal,delta)
        valid=(facing[:,0]>.005)&(facing[:,1]<-.005)
        r=abs(pair-c[:,:,None,:]).max(axis=(2,3))
        out.append(np.concatenate((c,r[:,:,None]),axis=-1)[valid])
        if with_tri:
            geometry.append(pair[valid])
    boxes=np.ascontiguousarray(np.concatenate(out)[:n])
    if with_tri:
        return boxes,np.ascontiguousarray(np.concatenate(geometry)[:n])
    return boxes


def launch(scene,q,stats,mode,cap=0,bits=None):
    tri,tree,meta=scene[:3]
    assert mode!=4 or len(scene)==4
    check_pairs(((len(q)+3)//4,), (128,),
                (tri,tree,meta,i32(len(meta)-1),q,i32(len(q)),i32(mode),i32(cap),
                 stats,bits if bits is not None else stats,i32(bits is not None),
                 scene[3] if len(scene)==4 else stats))


def measure(fn,reps,inner=1):
    for _ in range(3):
        fn()
    sync()
    start,end=cp.cuda.Event(),cp.cuda.Event()
    samples=[]
    for _ in range(reps):
        start.record()
        for _ in range(inner):
            fn()
        end.record()
        end.synchronize()
        samples.append(cp.cuda.get_elapsed_time(start,end)/inner)
    return dict(median_ms=float(np.median(samples)),p95_ms=float(np.percentile(samples,95)),
                samples=reps, launches_per_sample=inner)


def audit(scene, q, tight):
    n=len(scene[0])
    length=(n+31)//32
    a=cp.zeros((len(q),length),cp.uint32)
    b=cp.zeros_like(a)
    stats=cp.empty((len(q),6),cp.int32)
    launch(scene,q,stats,tight,bits=a)
    def baseline():
        flat(((n+255)//256,len(q)),(256,),(scene[0],i32(n),q,b,i32(tight)))
    elapsed=measure(baseline,7)
    mismatch=int(cp.count_nonzero(a!=b))
    assert mismatch==0, (n,len(q),mismatch)
    return dict(queries=len(q), triangle_pairs=len(q)*n, unequal_words=mismatch,
                flat_kernel=elapsed)


def summarize(x,mode):
    result={}
    for name,col in zip(('packets','leaf_packets','candidates'),x.T):
        result[name]=[float(col.mean()),float(np.percentile(col,95)),int(col.max())]
    if mode>=2:
        full=x[:,4]>0
        cut=x[:,5]>0
        clear=(x[:,3]==0)&~full&~cut
        result.update(blocked=int(full.sum()),clear=int(clear.sum()),capped=int(cut.sum()),
                      unresolved=int((~(full|clear|cut)).sum()))
    return result


def benchmark(scene,queries,settings,reps,verify=0):
    q=cp.asarray(queries)
    output=cp.empty((len(q),6), cp.int32)
    record=dict(pairs=len(q),tests={})
    if verify:
        record['audit']={str(t):audit(scene,q[:verify],t) for t in (0,1)}
    complete=None
    for name,mode,cap in settings:
        fn=lambda:launch(scene,q,output,mode,cap)
        elapsed=measure(fn,reps)
        raw=output.get()
        if cap:
            assert raw[:,0].max()<=cap and complete is not None
            finished=raw[:,5]==0
            assert np.array_equal(complete[finished],raw[finished])
        if mode in (3,4) and not cap:
            complete=raw
        record['tests'][name]=dict(**summarize(raw,mode),**elapsed,mode=mode,cap=cap)
    return record

def sheet_checks():
    """Exact controls, every query crosses the middle of the plate if intact.
    For hole cases a vertical open path between the interior of both boxes
    is known analytically. A full-block answer in those cases is an error.
    """
    n=64
    y,x=np.mgrid[:n+1,:n+1]
    v=np.column_stack((x.ravel()/n-.5,y.ravel()/n-.5,np.zeros(x.size))).astype('f')
    i=(x[:-1,:-1]+(n+1)*y[:-1,:-1]).ravel()
    f=np.stack([np.column_stack([i,i+1,i+n+2]),np.column_stack([i,i+n+2,i+n+1])],1)
    f=f.reshape(-1,3).astype(np.int32)
    cell=(32*n+32)*2
    mid=1./(2*n)
    q=np.array([[[mid,mid,-.4,.04],[mid,mid,.4,.04]]],'f')
    results={}
    rng=np.random.default_rng(904)
    # Small shifts retain both a guaranteed open point in the gap and solid
    # parts of the plate inside the footprint.
    q=np.repeat(q,256,axis=0)
    q[:,:,:2]+=rng.uniform(-.018,.018,(len(q),2,2))
    q=cp.asarray(q)
    flip=f.copy()
    flip[cell]=flip[cell,::-1]
    for key,faces in [('plate',f),('reversed',f[:,::-1].copy()),
                      ('one_missing',np.delete(f,cell,axis=0)),
                      ('hole',np.delete(f,[cell,cell+1],axis=0)),
                      ('bad_winding',flip),('nonmanifold',np.vstack([f,f[cell]]))]:
        scene=build(cp.asarray(v[faces]),cp.asarray(faces))
        stats=cp.empty((len(q),6),cp.int32)
        results[key]={}
        for mode,cap in [(3,0),(4,0),(4,1)]:
            launch(scene,q,stats,mode,cap)
            rec=summarize(stats.get(),mode)
            assert rec['clear']==0
            expected=len(q) if mode==4 and not cap and key in ('plate','reversed') else 0
            assert rec['blocked']==expected, (key,mode,cap,rec)
            if cap:
                assert rec['capped']==len(q)
            results[key][str((mode,cap))]=rec['blocked']
    return results


def driver(path=ARCHIVE,quick=False):
    reps=9 if quick else 41
    n=4096
    meshes=load_archive(path,['','_res2','_res3','_res4'],True)
    ref=meshes['']
    outside=outside_queries(ref,n)
    surface=patch_queries(ref,n)
    settings=[('box',0,0),('support',1,0),('certificate',3,0),('sheet',4,0)]
    budgets=[('cap'+str(b),4,b) for b in (32,64,128,256,512)]
    report=dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
                cupy=cp.__version__,cuda=cp.cuda.runtime.runtimeGetVersion(),
                archive=URL,sha256=SHA,units='ms; triples [mean, p95, maximum]',
                limitations='Kernel only. Query generation, downloads, file parsing, upload, JIT, training, neural rendering and readback excluded.',
                plate_checks=sheet_checks(),runs={})
    for key in ['_res4','_res3','_res2','','tiled']:
        if key=='tiled':
            # Explicit geometry copies, no instancing acceleration.
            positions=np.array([[x,0,z] for x in (-.47,.47) for z in (-.47,.47)],dtype='f')
            mesh=np.concatenate([ref+p for p in positions])
            indices=np.concatenate([meshes['_index']+i*543652 for i in range(4)])
            query=outside_queries(mesh,n)
        else:
            mesh=meshes[key]
            indices=meshes[key+'_index']
            query=outside
        gpu=cp.asarray(mesh)
        faces=cp.asarray(indices)
        sync()
        scene=build(gpu,faces)
        sync()
        rec=dict(faces=len(gpu),bytes_geometry=int(scene[0].nbytes),
                 bytes_inner_nodes=int(scene[1].nbytes+scene[2].nbytes),
                 bytes_adjacency=int(scene[3].nbytes),
                 levels=scene[2].get().tolist(),build=measure(lambda:build(gpu),11),
                 build_with_links=measure(lambda:build(gpu,faces),11))
        name=key or 'full'
        print(name,rec['faces'],'build',rec['build'],flush=True)
        suites={'exterior':(query,settings+budgets)}
        if key=='':
            large=outside.copy()
            large[:,:,3]=.025
            small=outside.copy()
            small[:,:,3]=.0001
            suites['large']=(large,settings[1:]+budgets)
            suites['small']=(small,settings[1:]+budgets)
            suites['surface']=(surface,settings[1:]+budgets)
        for label,(q,methods) in suites.items():
            verify=64 if label in ('exterior','surface') else 16
            rec[label]=benchmark(scene,q,methods,reps,verify)
            for method,s in rec[label]['tests'].items():
                print(label,method,round(s['median_ms'],4),round(s['p95_ms'],4),
                      np.round(s['packets'][:2],1),round(s['candidates'][0],1),
                      *(s.get(k,'') for k in ['blocked','clear','unresolved','capped']),flush=True)
        report['runs'][name]=rec
        del scene,gpu,mesh,faces,indices
        cp.get_default_memory_pool().free_all_blocks()
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path,default=ARCHIVE)
    parser.add_argument('--fetch',action='store_true',help='Download original Stanford archive if absent')
    parser.add_argument('--quick',action='store_true')
    args=parser.parse_args()
    if args.fetch and not args.archive.exists():
        import urllib.request
        data=urllib.request.urlopen(URL,timeout=90).read()
        if hashlib.sha256(data).hexdigest()!=SHA:
            raise ValueError("Invalid archive")
        with args.archive.open('xb') as target:
            target.write(data)
    results=driver(args.archive,args.quick)
    name='mesh_visibility_quick.json' if args.quick else 'mesh_visibility.json'
    (ROOT/name).write_text(json.dumps(results,indent=2,allow_nan=False)+'\n',encoding='utf8')

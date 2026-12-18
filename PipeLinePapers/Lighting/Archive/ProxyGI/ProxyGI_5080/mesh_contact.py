"""Optional contact audit. Run after mesh_visibility.py on the same archive."""
import json
from mesh_visibility import (cp, np, ROOT, ARCHIVE, i32, load_archive, patch_queries,
                             build, measure, launch, summarize)

def run():
    code=(ROOT/'mesh_visibility.cu').read_text(encoding='utf8')
    kernel=cp.RawModule(code='#define SURFACE_CHECK\n'+code).get_function('checkPairs')
    data=load_archive(ARCHIVE,[''],True)
    x,p=patch_queries(data[''],4096,True)
    scene=build(cp.asarray(data['']),cp.asarray(data['_index']))
    tri,tree,meta,adj=scene
    q,actual=cp.asarray(x),cp.asarray(p)
    out=cp.empty((len(x),6),cp.int32)
    results={}
    ref=None
    for cap in (0,128,256,64):
        def exact():
            kernel(((len(x)+3)//4,), (128,), (tri,tree,meta,i32(len(meta)-1),q,i32(len(x)),
                   i32(4),i32(cap),out,out,i32(0),adj,actual))
        base=lambda:launch(scene,q,out,4,cap)
        btime=measure(base,41)
        old=out.get()
        etime=measure(exact,41)
        new=out.get()
        assert np.all(new[:,3]<=old[:,3])
        assert np.array_equal(new[:,[0,1,2,4,5]],old[:,[0,1,2,4,5]])
        if not cap:
            ref=new
        else:
            done=new[:,5]==0
            assert np.array_equal(new[done],ref[done])
        results[str(cap)]=dict(box={**btime,**summarize(old,4)},
                               contact={**etime,**summarize(new,4)})
        print(cap,btime['median_ms'],etime, summarize(new,4))
    return results

if __name__=='__main__':
    (ROOT/'mesh_contact.json').write_text(json.dumps(run(),indent=2)+'\n',encoding='utf8')

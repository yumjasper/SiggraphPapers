"""Held-out RGB evaluation. High-spp reference draws are independent of test paths."""
from mesh_engine import *
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--ref',type=int,default=4096)
parser.add_argument('--scene',type=int,choices=[101,102])
parser.add_argument('--refresh',action='store_true')
args=parser.parse_args()
def display(t):
    t=cp.maximum(t,0)*1.7
    return (t/(1+t))**(1/2.2)
def reference(e,seed):
    key=out/f'ref{seed}_{args.ref}.npz'
    if key.exists() and not args.refresh:
        data=np.load(key)
        assert data['rgb'].shape==(3,e.h,e.w,3)
        return cp.asarray(data['rgb']),cp.asarray(data['gi']),float(data['noise'])
    assert args.ref%64==0
    means=[];gis=[];noise=[]
    for j in range(3):
        halves=[]
        for k in range(2):
            a=cp.zeros_like(e.image);g=cp.zeros_like(e.gi)
            for i in range(args.ref//64):
                e.frame(0,32,1000000+j*20000+k*10000+i,light(8*j))
                a+=e.image;g+=e.gi
                if i%8==7:sync()
            halves.append((a*(64/args.ref),g*(64/args.ref)))
        means.append((halves[0][0]+halves[1][0])*.5)
        gis.append((halves[0][1]+halves[1][1])*.5)
        noise.append(float(cp.mean((halves[0][0]-halves[1][0])**2))*.25)
        print('reference',seed,j,noise[-1],flush=True)
    a=cp.stack(means);g=cp.stack(gis)
    np.savez(key,rgb=a.get(),gi=g.get(),noise=np.mean(noise))
    return a,g,float(np.mean(noise))

def evaluate(e,seed,rates,refs,gi_refs,code,repeat):
    results=[]
    tone=display(refs)
    for m in range(3):
        rows=[];save={}
        for rep in range(repeat):
            avg=cp.zeros_like(e.image)
            prev=None;err=None
            data=[]
            for k in range(24):
                j=k//8
                e.frame(m,rates[m],400000+rep*100+k,light(k),prev)
                prev=light(k)
                if k%8==0:avg.fill(0)
                avg+=e.image/8
                diff=e.image-refs[j]
                data.append(cp.stack([cp.mean(diff**2),cp.mean((e.gi-gi_refs[j])**2),
                    cp.mean((display(e.image)-tone[j])**2),cp.mean(diff),cp.mean(e.image<0,dtype=cp.float32),
                    cp.mean((diff-err)**2) if err is not None else cp.zeros((),dtype=cp.float32),
                    cp.mean((avg-refs[j])**2) if k%8==7 else cp.zeros((),dtype=cp.float32)]))
                err=diff
                if rep==0 and k in [0,7,8,15,16,23] and code=='time':
                    save['rgb'+str(k)]=e.image.get()
                    save['gi'+str(k)]=e.gi.get()
                    if k%8==7:save['mean'+str(k)]=avg.get()
            rows.append(cp.stack(data).get().astype('d'))
        if save:np.savez_compressed(out/f'{seed}_{methods[m]}.npz',**save)
        a=np.stack(rows);b=a.mean((0,1))
        stats=dict(mse=b[0],gi_mse=b[1],psnr=-10*np.log10(b[2]),bias=b[3],neg=b[4],
                   delta_mse=a[:,1:,5].mean(),mean8_mse=a[:,7::8,6].mean(),
                   cold=a[:,0,0].mean(),switch=a[:,8::8,0].mean(),
                   steady=a.reshape(repeat,3,8,7)[:,:,1:,0].mean(),
                   curve=a.mean(0)[:,0].tolist(),rep_mse=a[:,:,0].mean(1).tolist())
        results.append(stats)
        print(code,seed,methods[m],np.round([stats[s] for s in ['mse','gi_mse','psnr','mean8_mse','switch']],7),flush=True)
    return results

for seed in [args.scene] if args.scene else [101,102]:
    bench=json.loads((out/f'time{seed}.json').read_text())
    e=Engine(seed,bench['width']);e.load()
    refs,gis,noise=reference(e,seed)
    result={'ref_spp':args.ref,'reference_mse_est':noise}
    result['time']=evaluate(e,seed,bench['rates'],refs,gis,'time',8)
    result['same_spp']=evaluate(e,seed,[4.]*3,refs,gis,'same',4)
    (out/f'quality{seed}.json').write_text(json.dumps(result,indent=2))

"""Time all GPU passes with CUDA events. Same PT integrator and max depth."""
from mesh_engine import *
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--quick',action='store_true')
parser.add_argument('--target',type=float,default=0.)
parser.add_argument('--scene',type=int,choices=[101,102])
parser.add_argument('--width',type=int,default=384)
args=parser.parse_args()
def sequence(e,mode,spp,start,frames=24):
    prev=None
    for k in range(frames):
        L=light(k)
        e.frame(mode,spp,start+k,L,prev)
        prev=L
def timed(e,mode,spp,seed=9600,n=24):
    a,b=cp.cuda.Event(),cp.cuda.Event()
    a.record();sequence(e,mode,spp,seed,n);b.record();b.synchronize()
    return cp.cuda.get_elapsed_time(a,b)/n
def interleaved(e,rates,count,seed):
    durations=[[] for _ in methods]
    for j in range(count):
        for m in np.roll([0,1,2],j%3):
            durations[m].append(timed(e,int(m),rates[m],seed+j*24))
    return np.array(durations)
def bench(e):
    for j in range(3):sequence(e,j,2,900,5)
    sync()
    a=np.median(interleaved(e,[1]*3,3,3200),axis=1)
    b=np.median(interleaved(e,[4]*3,3,4200),axis=1)
    print('ms at 1,4 spp',a,b,flush=True)
    if args.quick:return
    slopes=np.maximum((b-a)/3,.0001)
    target=args.target or float(np.max(a+1.7*slopes))
    rates=np.clip(1+(target-a)/slopes,1,16)
    history=[]
    for j in range(4):
        measured=np.median(interleaved(e,rates,4,5000+j*100),axis=1)
        history.append([rates.tolist(),measured.tolist()])
        print('cal',rates,measured,flush=True)
        if np.max(np.abs(measured/target-1))<.014: break
        rates=np.clip(rates+.82*(target-measured)/slopes,1.,16.)
    rates=np.round(rates*e.tiles)/e.tiles
    times=interleaved(e,rates,15,8700)
    ms=np.median(times,axis=1)
    print('target',target,'spp',rates,'ms',ms,'spread',ms.max()/ms.min()-1,flush=True)
    detail=[]
    for m in [1,2]:
        records=[]
        for j in range(48):
            ev=[cp.cuda.Event() for _ in range(4)]
            ev[0].record()
            e.frame(m,rates[m],55000+j,light(j),light(j-1) if j%24 else None,ev[1:3])
            ev[3].record();records.append(ev)
        sync()
        detail.append(np.median([[cp.cuda.get_elapsed_time(a,b) for a,b in zip(ev,ev[1:])] for ev in records],0).tolist())
    return dict(target=target,ms=ms.tolist(),rates=rates.tolist(),times=times.tolist(),
                median_pass_ms=detail,calibration=history,one_ms=a.tolist(),four_ms=b.tolist())
if __name__=='__main__':
    for seed in [args.scene] if args.scene else [101,102]:
        e=Engine(seed,args.width,True);e.load()
        report=bench(e)
        if args.quick:continue
        report.update(triangles=len(e.tri),width=e.w,height=e.h)
        (out/f'time{seed}.json').write_text(json.dumps(report,indent=2))

"""Supervise the physical solve and the benefit of extra work on the same scenes."""
import time,json,math,sys
from solver_data import t, sample, out
from solver_model import Solver,take

def train(n=4800,b=6,high=1):
    t.set_num_threads(2)
    t.manual_seed(5080)
    t.backends.cuda.matmul.allow_tf32=True
    t.cuda.reset_peak_memory_stats()
    scenes=list(range(1000,1320))+(list(range(3000,3192)) if high else [])
    dataset=tuple(t.cat(batch,0) for batch in zip(*(sample(i) for i in scenes)))
    model=Solver().cuda()
    optim=t.optim.AdamW(model.parameters(),lr=.0015,fused=True,weight_decay=.01)
    elapsed=time.perf_counter()
    records=[]
    print('Loaded',dataset[0].shape,sum(p.numel() for p in model.parameters()),flush=True)
    for i in range(n):
        idx=t.randint(len(scenes),(b,),device='cuda')
        x,z,f,y=(u.index_select(0,idx) for u in dataset)
        with t.autocast('cuda',dtype=t.bfloat16):
            p,world,g,score=model.start(x,z)
            # Periodic full counterfactual batches train both branches on every action.
            # Other batches use a hard budget with randomized exploration.
            dense=i<500 or i%4==0
            if dense:
                u,p2,f2,y2,s2,g2=x,p,f,y,score,g
            else:
                count=x.shape[1]//4
                ids=(score.detach()+.18*t.randn_like(score)).topk(count,sorted=False).indices
                u,p2,f2,y2,s2,g2=(take(a,ids) for a in (x,p,f,y,score,g))
            fine=model.detail(u,p2,world,f2)
        def loss(a):
            return (a.square()+.0001).sqrt().mean()
        coarse_loss=loss(g-y[...,3:])
        fine_loss=loss(fine-y2[...,3:])
        # Joint action = use 16 receiver proxies and refine area-light visibility.
        err0=(u[...,6:9]*u[...,9:10]+g2-y2[...,:3]).abs().mean((-1,-2))
        err1=(u[...,6:9]*f2+fine-y2[...,:3]).abs().mean((-1,-2))
        target=t.asinh(100*(err0-err1).detach())
        route=((s2-target)**2).mean()
        obj=coarse_loss+fine_loss+.012*route
        optim.zero_grad(set_to_none=True)
        obj.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optim.param_groups[0]['lr']=.0015*min((i+1)/80,1)*(.08+.92*math.cos(1.570796*i/n)**2)
        optim.step()
        if i in (0,19,99) or not (i+1)%250 or i==n-1:
            row=dict(step=i+1,coarse=float(coarse_loss.detach()),fine=float(fine_loss.detach()),policy=float(route.detach()),
                     gain=float((err0-err1).mean().detach()),dense=dense,elapsed=time.perf_counter()-elapsed)
            if not math.isfinite(row['coarse']+row['fine']+row['policy']):raise ArithmeticError(row)
            print(row,flush=True)
            records.append(row)
            if i>=249:
                t.save(model.state_dict(),out/'solver.pt')
                meta=dict(gpu=t.cuda.get_device_name(),torch=t.__version__,seed=5080,scenes=len(scenes),batch=b,steps=i+1,parameters=sum(p.numel() for p in model.parameters()),
                          allocated_MiB=t.cuda.max_memory_allocated()/2**20,reserved_MiB=t.cuda.max_memory_reserved()/2**20,records=records)
                (out/'train.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':train(*map(int,sys.argv[1:]))

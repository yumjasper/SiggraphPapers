"""Budgeted hard routing toy. Parallel illumination on two 1-D apertures.

The selected 2/5/8-token subgraphs are executed in separate packed batches.
The checker is a deterministic interval test, not the scanned-mesh CUDA checker.
No per-scene training, no sampled rays, no neural rendering quality claim.
"""
from pathlib import Path
import json, math, time, sys, gc
import torch as t
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parent
DEV = "cuda"
BUDGETS = [5,6,9,10]
PRICE = [1,2,4,8]
MIB = 1024**2


class LocalBlock(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,3*width)
        self.out=nn.Linear(width,width)
        self.ff=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.GELU(),
                              nn.Linear(width*2,width))

    def forward(self,x):
        b,w,d=x.shape
        q,k,v=self.qkv(self.norm(x)).view(b,w,3,4,d//4).permute(2,0,3,1,4).unbind()
        y=F.scaled_dot_product_attention(q,k,v)
        y=x+self.out(y.transpose(1,2).reshape(b,w,d))
        return y+self.ff(y)


def dataset(n,gen):
    # Public geometry features of the learned paths are quantized. The original
    # edges are available to the hard physical checker and to offline labels.
    def rand(*s):
        return t.rand(n,2,*s,device=DEV,generator=gen)
    center=rand()*1.6-.3
    half=.04+.56*rand()
    low,high=center-half,center+half
    rho=.45+.5*rand()
    src=F.one_hot((rand()*4).long(),4).float()
    contrast=rand(1)
    power=(.18+.82*rand(1))*((1-contrast)*.25+contrast*src)
    budget=t.tensor(BUDGETS,device=DEV)[t.randint(4,(n,),device=DEV,generator=gen)]
    return (low,high,rho,power,budget)


def visible(lo,hi,left,length):
    return 1-((t.minimum(hi,left+length)-t.maximum(lo,left)).clamp_min(0)/length).clamp(0,1)


def propagate(b):
    # Three synchronous stages: image = b + A b + A^2 b.
    y=b
    for _ in range(2):
        y=b+t.stack((.24*y[:,1],.31*y[:,0]),dim=1)
    return y


@t.no_grad()
def teacher(batch):
    lo,hi,rho,power,_=batch
    starts=t.arange(4,device=lo.device)*.25
    v=visible(lo[:,:,None],hi[:,:,None],starts,.25)
    return propagate((power*v).sum(-1)*rho),v


class Model(nn.Module):
    def __init__(self,width=64,depth=2):
        super().__init__()
        self.embed=nn.Linear(6,width)
        self.blocks=nn.ModuleList([LocalBlock(width) for _ in range(depth)])
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,1))
        def route_mlp():
            return nn.Sequential(nn.Linear(15,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),
                                 nn.Linear(96,16))
        self.actor=route_mlp()
        self.critic=route_mlp()
        a=t.arange(16)
        actions=t.stack((a//4,a%4),dim=1)
        self.register_buffer("choice",actions)
        self.register_buffer("cost",t.tensor(PRICE)[actions].sum(1))

    def policy(self,batch):
        lo,hi,rho,power,budget=batch
        info=t.cat(((lo*8).round()/8,(hi*8).round()/8,rho,power.flatten(1),
                    budget[:,None].float()/10),dim=1)
        logits=self.actor(info)
        q=self.critic(info)
        allowed=self.cost[None,:]<=budget[:,None]
        logp=logits.masked_fill(~allowed,-t.inf).log_softmax(1)
        return logp,q,allowed

    def forward(self,batch,action,target,bf16=True,remat=False):
        lo,hi,rho,power,_=batch
        yref,vref=target
        which=self.choice[action]
        n=len(action)
        # One compact row per chosen token, with its parent and child number.
        split=which>=2
        checked=(which%2)==1
        count=1+split.long()*3
        step=t.arange(4,device=action.device)
        sample,parent,child=(step[None,None,:]<count[:,:,None]).nonzero(as_tuple=True)
        size=1./count[sample,parent].float()
        left=child*size
        a=lo[sample,parent]
        b=hi[sample,parent]
        r=rho[sample,parent]
        geom=t.stack(((a*8).round()/8,(b*8).round()/8,r,left,size,
                      (left+size*.5)-((a*8).round()+(b*8).round())/16),dim=-1)
        # One transformer call for each nonempty length bucket. No padded
        # hidden states, no all-branch attention. The group order is preserved.
        lengths=count.sum(1)[sample]
        predictions=[]
        indices=[]
        for length in (2,5,8):
            ids=(lengths==length).nonzero().flatten()
            if len(ids)==0:
                continue
            with t.autocast("cuda",dtype=t.bfloat16,enabled=bf16):
                h=self.embed(geom[ids].reshape(-1,length,6))
                for block in self.blocks:
                    h=checkpoint(block,h,use_reentrant=False,preserve_rng_state=False) if remat else block(h)
                predictions.append(self.head(h).reshape(-1).float())
            indices.append(ids)
        idx=t.cat(indices)
        raw=t.zeros_like(a).scatter(0,idx,t.cat(predictions)).sigmoid()
        # Exact test on selected strips only. Never propagate derivatives
        # through the contact decisions themselves. -1 means unknown.
        with t.no_grad():
            ids=(checked[sample,parent]).nonzero().flatten()
            l,h=left[ids],left[ids]+size[ids]
            covered=(a[ids]<=l)&(b[ids]>=h)
            clear=(a[ids]>=h)|(b[ids]<=l)
            cert=t.full_like(a,-1.)
            cert[ids]=t.where(covered,0.,t.where(clear,1.,-1.))
        v=t.where(cert<0,raw,cert)
        split_tok=split[sample,parent]
        energy=t.where(split_tok,power[sample,parent,child],power.sum(2)[sample,parent])
        # Accumulate FP32 flux. Teacher coefficients affect only the loss.
        parent_id=2*sample+parent
        source=t.zeros(2*n,device=DEV).scatter_add(0,parent_id,energy*r*v).view(n,2)
        image=propagate(source)
        mse=(image-yref).square().mean(1)
        vstar=t.where(split_tok,vref[sample,parent,child],vref.mean(2)[sample,parent])
        aux=t.zeros_like(mse).scatter_add(0,sample,.5*size*(raw-vstar).square())
        rates=t.stack((split.float().mean(1),checked.float().mean(1),
                       count.sum(1).float(),(count*checked).sum(1).float()),dim=1)
        return mse,aux,rates


def objective(model,batch,gen,bf16=True,remat=False,forced=None,entropy=.012):
    target=teacher(batch)
    logp,q,allowed=model.policy(batch)
    prob=logp.exp()
    if forced is None:
        action=t.multinomial(prob.detach(),1,generator=gen).squeeze(1)
    else:
        action=forced
    mse,aux,rates=model(batch,action,target,bf16,remat)
    value=100.*(mse+.04*aux)
    choose=lambda a:a.gather(1,action[:,None]).squeeze(1)
    # Action-dependent control variate. The expectation correction is mandatory.
    estimate=choose(logp)*(value.detach()-choose(q).detach())+(prob*q.detach()).sum(1)
    neg_ent=(prob*logp.masked_fill(~allowed,0)).sum(1)
    critic=F.smooth_l1_loss(choose(q),value.detach(),reduction="none")
    if forced is not None:
        # Stress only, for the maximum active shape. Keep all three
        # optimizer states live. Not a sample from the training distribution.
        estimate=-choose(logp)
    total=(value+estimate+entropy*neg_ent+critic).mean()
    return total, t.cat((mse[:,None],aux[:,None],rates,model.cost[action,None].float()),1).detach()

@t.no_grad()
def evaluate(net,batch):
    logp,q,allowed=net.policy(batch)
    n=len(logp)
    result=[]
    # Offline only. Serial evaluation avoids retaining multiple activation graphs.
    for k in range(16):
        p=t.full((n,),k,dtype=t.long,device=DEV)
        mse,aux,rates=net(batch,p,teacher(batch))
        result.append(t.cat((mse[:,None],rates),dim=1))
    all_out=t.stack(result,dim=1)
    all_loss=all_out[:,:,0]
    ids=t.arange(n,device=DEV)
    best_each=all_loss.masked_fill(~allowed,t.inf).argmin(1)
    chosen=logp.argmax(1)
    assert allowed[ids,chosen].all()
    def summary(labels):
        avg=all_out[ids,labels].mean(0).tolist()
        return dict(zip(('mse','split_fraction','check_fraction','tokens','queries'),avg),
                    avg_cost=net.cost[labels].float().mean().item(),
                    action_counts=t.bincount(labels,minlength=16).tolist())
    best_fixed=t.zeros_like(chosen)
    by_budget={}
    for b in BUDGETS:
        mask=batch[-1]==b
        losses=all_loss[mask].mean(0)
        idx=losses.masked_fill(net.cost>b,t.inf).argmin()
        best_fixed[mask]=idx
        by_budget[b]=dict(chosen_mse=all_loss[ids,chosen][mask].mean().item(),
                          hindsight_fixed_id=int(idx),hindsight_fixed_mse=float(losses[idx]))
    uniform=((all_loss*allowed).sum(1)/allowed.sum(1)).mean()
    return dict(n=n,chosen=summary(chosen),frozen_net_uniform_mse=uniform.item(),
                best_fixed_by_budget_hindsight=summary(best_fixed),
                best_per_example_hindsight=summary(best_each),by_budget=by_budget)


def memory():
    return dict(peak_alloc_mib=t.cuda.max_memory_allocated()/MIB,
                peak_reserved_mib=t.cuda.max_memory_reserved()/MIB,
                current_alloc_mib=t.cuda.memory_allocated()/MIB)


def gen(seed):
    return t.Generator(device=DEV).manual_seed(seed)


def fit(steps=900,n=384):
    t.manual_seed(5080)
    net=Model().to(DEV)
    params=list(net.actor.parameters())+list(net.critic.parameters())
    base=[v for k,v in net.named_parameters() if not k.startswith(('actor.','critic.'))]
    opt=t.optim.AdamW([dict(params=base,lr=.001),dict(params=params,lr=.003)],fused=True)
    data_rng,route_rng=gen(8108),gen(1701)
    val=dataset(4096,gen(982))
    initial=evaluate(net,val)
    trace=[]
    print("random",initial["chosen"]["mse"],flush=True)
    sync=t.cuda.synchronize
    sync()
    t.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    for step in range(steps):
        batch=dataset(n,data_rng)
        opt.zero_grad(set_to_none=True)
        loss,stats=objective(net,batch,route_rng,entropy=.025*(1-step/steps)+.002)
        loss.backward()
        gbase=nn.utils.clip_grad_norm_(base,2.)
        ga=nn.utils.clip_grad_norm_(net.actor.parameters(),1.)
        gc=nn.utils.clip_grad_norm_(net.critic.parameters(),2.)
        opt.step()
        if step in (0,19,99) or (step+1)%150==0 or step+1==steps:
            avg=stats.mean(0).tolist()
            rec=dict(step=step+1,metrics=avg,actor_grad=float(ga),render_grad=float(gbase),
                     critic_grad=float(gc),memory=memory())
            trace.append(rec)
            print('step',step+1,'stats',[round(v,6) for v in avg],
                  'grads',round(float(ga),6),round(float(gbase),6),flush=True)
    sync()
    elapsed=time.perf_counter()-start
    peaks=memory()
    final=evaluate(net,val)
    assert math.isfinite(final["chosen"]["mse"])
    print('chosen',final["chosen"], 'baselines',final["frozen_net_uniform_mse"],
          final["best_fixed_by_budget_hindsight"]["mse"],final["best_per_example_hindsight"]["mse"],
          'elapsed',elapsed,'memory',peaks,flush=True)
    return dict(parameters=sum(p.numel() for p in net.parameters()),steps=steps,batch_size=n,
                train_seconds=elapsed,peak=peaks,initial=initial,final=final,trace=trace),net


def describe():
    free,total=t.cuda.mem_get_info()
    return dict(device=t.cuda.get_device_name(),torch=t.__version__,cuda=t.version.cuda,
                free_mib=free/MIB,total_mib=total/MIB)


def run_fit():
    info=describe()
    result,model=fit()
    t.save(model.state_dict(),ROOT/'route_toy.pt')
    (ROOT/'route_train.json').write_text(json.dumps(dict(env=info,run=result),indent=2,
                                                       allow_nan=False)+'\n',encoding='utf8')

def stress(n,bf16,remat,reps=4,width=256,depth=6,force_max=True):
    # Heavy workload: all eight slots active, checker called for all eight.
    # The forced action is feasible at the separate pressure-test budget 16.
    t.manual_seed(88)
    net=Model(width,depth).to(DEV)
    opt=t.optim.AdamW(net.parameters(),lr=.0001,fused=True)
    data=gen(89)
    action=t.full((n,),15,device=DEV,dtype=t.long) if force_max else None
    out=[]
    for i in range(reps):
        opt.zero_grad(set_to_none=True)
        batch=dataset(n,data)
        if force_max:
            batch[-1].fill_(16)
        t.cuda.synchronize()
        t.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        loss,stats=objective(net,batch,data,bf16,remat,action)
        forward=memory()
        loss.backward()
        backward=memory()
        norm=nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        t.cuda.synchronize()
        step_ms=1000*(time.perf_counter()-start)
        end=memory()
        assert t.isfinite(norm) and (stats[:,6]<=batch[-1]).all()
        if force_max:
            assert (stats[:,4]==8).all() and (stats[:,5]==8).all()
        out.append(dict(ms=step_ms,forward=forward,backward=backward,step=end,loss=float(loss.detach()),
                        tokens=int(stats[:,4].sum()),queries=int(stats[:,5].sum())))
        del loss,stats,batch,norm
    return dict(parameters=sum(p.numel() for p in net.parameters()),tokens=max(s["tokens"] for s in out),
                width=width,depth=depth,forced=force_max,
                bf16=bf16,checkpoint=remat,steps=out,
                peak_alloc_mib=max(s['step']['peak_alloc_mib'] for s in out),
                peak_reserved_mib=max(s['step']['peak_reserved_mib'] for s in out),
                median_warm_ms=sorted(s['ms'] for s in out[1:])[1])


def parity():
    t.manual_seed(901)
    net=Model().to(DEV)
    x=dataset(128,gen(3))
    force=t.tensor([0,2,8,10],device=DEV).repeat(32)
    x[-1].fill_(16)
    result=[]
    for remat in (False,True):
        net.zero_grad(set_to_none=True)
        mse,aux,_=net(x,force,teacher(x),False,remat)
        (mse+.04*aux).sum().backward()
        result.append(t.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None]))
    diff=float((result[0]-result[1]).abs().max())
    assert diff<1e-4
    return diff


def run_pressure():
    print('environment',describe(),flush=True)
    result=dict(env=describe(),max_fp32_remat_gradient_diff=parity(),tests=[])
    for n,bf16,ckpt in [(4096,False,False),(4096,True,False),(4096,True,True),
                         (16384,True,True)]:
        gc.collect()
        t.cuda.empty_cache()
        free=t.cuda.mem_get_info()[0]/MIB
        if free<6400:
            raise RuntimeError(f'{free:.0f} MiB free during microbenchmark')
        record=stress(n,bf16,ckpt)
        result['tests'].append(record)
        print({k:v for k,v in record.items() if k!='steps'},flush=True)
        (ROOT/'route_memory.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')


def wide_pressure():
    results=dict(env=describe(),tests=[])
    for force in (False,True):
        gc.collect()
        t.cuda.empty_cache()
        rec=stress(8192,True,True,width=512,depth=12,force_max=force)
        print({k:v for k,v in rec.items() if k!='steps'},flush=True)
        results['tests'].append(rec)
    (ROOT/'route_wide.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    modes={'fit':run_fit,'memory':run_pressure,'wide':wide_pressure}
    if len(sys.argv)!=2 or sys.argv[1] not in modes:
        raise SystemExit("python train_proxy_route.py fit | memory | wide")
    modes[sys.argv[1]]()

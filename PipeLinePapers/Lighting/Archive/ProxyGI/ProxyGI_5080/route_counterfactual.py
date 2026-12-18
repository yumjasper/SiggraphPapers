"""Frozen-renderer route comparison and joint refinement with a soft teacher."""
from train_proxy_route import (t, nn, DEV, ROOT, gen, Model, dataset, teacher,
                               evaluate, objective, time, json, memory, describe)


@t.no_grad()
def action_targets(net,x,tau):
    y=teacher(x)
    feasible=net.policy(x)[2]
    table=[]
    for k in range(16):
        a=t.full((len(x[0]),),k,dtype=t.long,device=DEV)
        mse,aux,_=net(x,a,y)
        table.append(mse+.04*aux)
    loss=t.stack(table,1).masked_fill(~feasible,t.inf)
    return (-loss/tau).softmax(1)


def imitation(net,x,probs):
    logp,_,legal=net.policy(x)
    return -(probs*logp.masked_fill(~legal,0.)).sum(1).mean()


@t.no_grad()
def fixed_topology_test(net,val):
    y=teacher(val)
    logp,_,legal=net.policy(val)
    base=logp.argmax(1)
    topo=net.choice>=2
    compat=(topo[None,:,:]==topo[base,None,:]).all(-1)&legal
    scores=[]
    for k in range(16):
        a=t.full((len(val[0]),),k,dtype=t.long,device=DEV)
        mse,_,_=net(val,a,y)
        scores.append(mse)
    scores=t.stack(scores,1).masked_fill(~compat,t.inf)
    orig=scores.gather(1,base[:,None]).flatten()
    best=scores.min(1).values
    return dict(kept_plan_mse=orig.mean().item(),same_splits_best_check_mse=best.mean().item(),
                improved_cases=int((best+1.e-9<orig).sum()))


def train():
    t.manual_seed(90)
    net=Model().to(DEV)
    net.load_state_dict(t.load(ROOT/'route_toy.pt',map_location=DEV,weights_only=True))
    val=dataset(4096,gen(982))
    labels=gen(5102)
    initial=evaluate(net,val)
    same=fixed_topology_test(net,val)
    print("Original greedy and best checker at fixed split",same,flush=True)
    start=time.perf_counter()
    t.cuda.reset_peak_memory_stats()
    # Fresh disjoint training examples. Only a 16-number target per example.
    xs=[]
    ps=[]
    tau=1.e-5
    for i in range(8):
        x=dataset(4096,labels)
        xs.append(x)
        ps.append(action_targets(net,x,tau))
    data=tuple(t.cat(items) for items in zip(*xs))
    targets=t.cat(ps)
    t.cuda.synchronize()
    setup=dict(seconds=time.perf_counter()-start,peak=memory())
    print("counterfactuals",setup,flush=True)
    actor_opt=t.optim.AdamW(net.actor.parameters(),lr=.003,fused=True)
    def draw():
        idx=t.randint(len(targets),(512,),device=DEV,generator=labels)
        return tuple(a[idx] for a in data), targets[idx]
    t.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    for step in range(750):
        x,p=draw()
        actor_opt.zero_grad(set_to_none=True)
        loss=imitation(net,x,p)
        loss.backward()
        nn.utils.clip_grad_norm_(net.actor.parameters(),2.)
        actor_opt.step()
    t.cuda.synchronize()
    fit_actor=dict(seconds=time.perf_counter()-start,peak=memory(),steps=750)
    frozen=evaluate(net,val)
    print("frozen renderer",frozen['chosen'],flush=True)
    t.save(net.state_dict(),ROOT/'route_calibrated.pt')
    # Selected branch only. Teacher snapshot stays detached. New samples for
    # the policy and path gradients, older counterfactuals for the KL term.
    actor=list(net.actor.parameters())
    critic=list(net.critic.parameters())
    base=[v for k,v in net.named_parameters() if not k.startswith(('actor.','critic.'))]
    opt=t.optim.AdamW([dict(params=base,lr=.00015),dict(params=actor,lr=.0006),
                       dict(params=critic,lr=.001)],fused=True)
    train_gen=gen(5104)
    route_gen=gen(5105)
    t.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    for step in range(300):
        x,p=draw()
        opt.zero_grad(set_to_none=True)
        main,stats=objective(net,dataset(384,train_gen),route_gen,entropy=.001)
        total=main+.15*imitation(net,x,p)
        total.backward()
        for group in (actor,critic,base):
            nn.utils.clip_grad_norm_(group,1.)
        opt.step()
    t.cuda.synchronize()
    finetune=dict(seconds=time.perf_counter()-start,peak=memory(),steps=300)
    joint=evaluate(net,val)
    print("joint renderer",joint['chosen'],flush=True)
    t.save(net.state_dict(),ROOT/'route_joint.pt')
    return dict(env=describe(),nlabels=len(targets),tau=tau,same_topology=same,
                teacher_setup=setup,actor_fit=fit_actor,joint_fit=finetune,
                initial=initial,frozen=frozen,joint=joint)


if __name__=="__main__":
    result=train()
    (ROOT/'route_counterfactual.json').write_text(json.dumps(result,indent=2,
                                                  allow_nan=False)+'\n',encoding='utf8')

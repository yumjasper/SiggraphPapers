"""Small exact allocation problem. Uses 5080 cost measurements ONLY for prices.

The fine transport coefficients, revealed error modes, downstream mixing
and GPU cost additivity are explicit assumptions, not trained model results.
"""
from pathlib import Path
from itertools import product
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
LEVELS=(1,2,4,8,16)
MODES=('off','cap128','complete')
ACTIONS=list(product(LEVELS,MODES))
NAMES=['flat','gradient','edge','occlusion']
BUDGETS=(.25,.5,1.,1.5,2.,2.6,3.,4.,6.,9.,16.,32.)


def priors():
    # One representative square per region type. Each square has equal-area
    # fine cells. The corresponding GPU price is one batch of 512 parents.
    y,x=(np.indices((16,16))+.5)/16
    a=2*x-1
    b=2*y-1
    step=np.where(x+.45*y>.72,1.,-1.)
    freq=np.sin(4*np.pi*x)*np.cos(4*np.pi*y)
    z=np.ones_like(x)
    flux=np.stack([.7*z, 1.+.82*a, 1.+.78*step+.18*freq, 1.+.30*b])
    base=np.stack([.38*z,.46+.34*a,.44+.26*step+.08*freq,.46+.10*b])
    mode1=np.stack([.004*z,.014*z,.035*z,.17*z])
    mode2=np.stack([.001*z,.005*b,.018*step+.006*z,.115*z+.04*b])
    modes=np.stack([mode1,mode2],axis=1)
    assert flux.min()>=0
    assert (base-abs(modes).sum(1)).min()>=0
    assert (base+abs(modes).sum(1)).max()<1
    # Known multiple reflections among four receiving patches and four readouts.
    F=np.array([[0.,.24,.08,.06],[.22,0.,.15,.08],
                [.06,.13,0.,.25],[.08,.08,.18,0.]])
    C=np.array([[1,.2,.05,0],[.2,1,.30,.02],
                [.03,.2,1,.08],[.05,.2,.12,1.]])
    H=np.linalg.solve((np.eye(4)-F).T,C.T).T
    return flux,base,modes,F,C,H


def pool(field,n):
    # Orthogonal projection onto constants within each n x n tiling.
    h=16//n
    blocks=field.reshape(*field.shape[:-2],n,h,n,h).mean(axis=(-3,-1))
    return blocks.repeat(h,-2).repeat(h,-1)


def price_table(gpu,stat):
    def price(n,m):
        row=gpu['runs'][str(n)]
        return row['attention'][stat] if m=='off' else row[m]['joint'][stat]
    return np.array([price(n,m) for n,m in ACTIONS])


def surrogate(gpu, stat='median_ms'):
    flux,mu,modes,F,C,H=priors()
    bias=[]
    variance=[]
    delta=[]
    for n,m in ACTIONS:
        mask=np.array([m!='off',m=='complete'])[None,:,None,None]
        b=np.mean(flux*(mu-pool(mu,n)),axis=(1,2))
        d=np.mean(flux[:,None]*(modes-mask*pool(modes,n)),axis=(2,3))
        bias.append(b)
        variance.append(np.sum(d*d,axis=1))
        delta.append(d)
        # Verify the within-cell covariance identity.
        np.testing.assert_allclose(b,np.mean((flux-pool(flux,n))*(mu-pool(mu,n)),
                                               axis=(1,2)),atol=1.e-13)
    return (price_table(gpu,stat),np.array(bias).T,np.array(variance).T,
            np.stack(delta,axis=1),H.T@H/4.)


def enumerate_plans():
    return np.array(list(product(range(len(ACTIONS)),repeat=4)),dtype=np.int32)


def loss(plans,bias,var,G):
    b=bias[np.arange(4),plans]
    v=var[np.arange(4),plans]
    diag=np.sum((b*b+v)*np.diag(G),axis=-1)
    exact=np.sum((b@G)*b+v*np.diag(G),axis=-1)
    return exact,diag


def tree_dp(prices, unary, budget, unit=.001):
    # Serial groups, integer microseconds. Partial solutions can leave room unused.
    cap=int(np.floor(budget/unit+1.e-10))
    c=np.ceil(prices/unit).astype(int)
    prev=np.zeros(cap+1)
    choice=[]
    for row in unary:
        nxt=np.full_like(prev,np.inf)
        arg=np.full(cap+1,-1,dtype=int)
        for k,t in enumerate(c):
            if t>cap:
                continue
            values=prev[:cap+1-t]+row[k]
            better=values<nxt[t:]
            arg[t:][better]=k
            np.minimum(nxt[t:],values,out=nxt[t:])
        prev=nxt
        choice.append(arg)
    assert np.isfinite(prev[cap])
    plan=[]
    for row in reversed(choice):
        k=row[cap]
        assert k>=0
        plan.append(k)
        cap-=c[k]
    return np.array(plan[::-1])


def polish(start,prices,bias,var,G,budget):
    # Exact rescoring of one- and two-region changes, all other choices fixed.
    p=start.copy()
    scores=0
    tried=0
    A=np.arange(len(prices))
    uv=np.array(list(product(A,repeat=2)))
    while True:
        blocks=[p[None,:]]
        for i in range(4):
            for j in range(i):
                block=np.tile(p,(len(uv),1))
                block[:,[i,j]]=uv
                blocks.append(block)
        options=np.vstack(blocks)
        options=options[prices[options].sum(1)<=budget+1.e-10]
        s,_=loss(options,bias,var,G)
        k=np.argmin(s)
        tried+=len(s)
        if s[k]>=s[0]-1.e-16:
            break
        p=options[k]
        scores+=1
    return p,scores,tried


def validate(plan,analytic):
    # Evaluation only: explicitly form each possible fine transfer. No selected
    # action can depend on the eight true signs before its measurement.
    flux,mu,modes,_,_,H=priors()
    signs=np.array(list(product([-1.,1.],repeat=8))).reshape(-1,4,2,1,1)
    fine=mu+(signs*modes).sum(2)
    y=np.mean(flux*fine,axis=(2,3))@H.T
    coarse=[]
    for r,k in enumerate(plan):
        n,m=ACTIONS[k]
        measured=mu[r]+(signs[:,r]*modes[r]*np.array([m!='off',m=='complete'])[None,:,None,None]).sum(1)
        coarse.append(np.mean(flux[r]*pool(measured,n),axis=(1,2)))
    approx=np.stack(coarse,axis=1)@H.T
    observed=np.mean((y-approx)**2)
    assert abs(observed-analytic)<1.e-12
    return abs(observed-analytic)


def label(plan):
    return [str(ACTIONS[k][0])+('N','P','F')[MODES.index(ACTIONS[k][1])] for k in plan]


def sweep(plans,times,risk,diagonal,prices,b,v,G):
    # No microsecond quantization here. Isolate loss coupling from rounding.
    budget=np.arange(20,801)/100.
    budget=budget[budget>=times.min()]
    ix=np.argsort(times,kind='stable')
    def best(values):
        ordered=values[ix]
        improves=np.r_[True,ordered[1:]<np.minimum.accumulate(ordered)[:-1]]
        ids=ix[improves]
        return ids[np.searchsorted(times[ids],budget+1.e-10,'right')-1]
    opt=best(risk)
    diag=best(diagonal)
    repaired=[]
    for k,limit in zip(diag,budget):
        p,_,_=polish(plans[k],prices,b,v,G,limit)
        repaired.append(p)
    r,_=loss(np.asarray(repaired),b,v,G)
    assert np.all(r>=risk[opt]-1.e-12) and np.all(r<=risk[diag]+1.e-12)
    gap=(risk[diag]-risk[opt])/np.maximum(1.e-12,risk[opt])
    after=(r-risk[opt])/np.maximum(1.e-12,risk[opt])
    worst=np.argmax(gap)
    case=np.argmax(after)
    return dict(step_ms=.01,first=budget[0],last=budget[-1],total=len(budget),
                worse=int(sum(risk[diag]>risk[opt]+1.e-12)),max_relative_gap=gap[worst],
                worst_example_ms=budget[worst],local_worse=int(sum(r>risk[opt]+1.e-12)),
                max_local_gap=after[case],local_example_ms=budget[case],
                local_vs_best=[label(repaired[case]),label(plans[opt[case]])])


def report(gpu):
    prices,b,v,delta,G=surrogate(gpu)
    plans=enumerate_plans()
    times=prices[plans].sum(axis=1)
    risk,diagonal=loss(plans,b,v,G)
    same_scale=(plans//3==plans[:,0,None]//3).all(1)
    unary=(b*b+v)*np.diag(G)[:,None]
    results=[]
    discrepancy=[]
    for budget in BUDGETS:
        allowed=times<=budget+1.e-10
        joint=np.argmin(np.where(allowed,risk,np.inf))
        uniform=np.argmin(np.where(allowed&same_scale,risk,np.inf))
        start=tree_dp(prices,unary,budget)
        discrete=(np.ceil(prices[plans]*1000).sum(1)<=round(budget*1000))
        dp=loss(start,b,v,G)
        np.testing.assert_allclose(dp[1],np.min(diagonal[discrete]),atol=1.e-13)
        improved,iters,num=polish(start,prices,b,v,G,budget)
        row=dict(budget=budget,polish_steps=iters,polish_scored=num)
        for name,p in [('joint',plans[joint]),('uniform',plans[uniform]),('dp',start),('local',improved)]:
            mse=float(loss(p,b,v,G)[0])
            assert prices[p].sum()<=budget+1.e-10
            assert mse>=risk[joint]-1.e-13
            discrepancy.append(validate(p,mse))
            row[name]=dict(plan=label(p),mse=mse,time_ms=float(prices[p].sum()))
        results.append(row)
    flux,mu,modes,F,C,H=priors()
    return dict(scope='Synthetic conditional MSE. GPU medians used as additive price assumptions, not measured end-to-end frames.',
                sweep=sweep(plans,times,risk,diagonal,prices,b,v,G),
                names=NAMES,labels=label(np.arange(len(prices))),prices_ms=prices.tolist(),
                matrix_F=F.tolist(),matrix_C=C.tolist(),matrix_G=G.tolist(),
                count=len(plans),cases=results,max_sign_check=float(max(discrepancy)))


if __name__=='__main__':
    gpu=json.loads((ROOT/'grain_gpu.json').read_text(encoding='utf8'))
    result=report(gpu)
    for row in result['cases']:
        print(row['budget'],*(row[k]['plan'] for k in ('joint','dp')),
              *(f"{row[k]['mse']:.7g}" for k in ('joint','uniform','dp','local')),round(row['joint']['time_ms'],4))
    print(result['max_sign_check'])
    (ROOT/'grain_math.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')

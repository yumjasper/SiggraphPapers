"""Exact differentiation, finite differences, estimator variance and a failure case.
Uses a tiny joint budgeted stochastic computation graph. CPU NumPy float64.
"""
from pathlib import Path
import numpy as np
import json


def check():
    rng=np.random.default_rng(5080)
    price=np.array([1,2,4,8])
    plans=np.array([(i,j) for i in range(4) for j in range(4) if price[i]+price[j]<=9])
    k=len(plans)
    # Joint logits and conditionally continuous predictions share parameters.
    w=rng.normal(size=(k,5))
    theta=rng.normal(size=5)*.35
    x=rng.normal(size=(k,5))
    verify=plans%2==1
    fixed=np.where(verify[:,0], .1, .9)
    def state(z):
        logits=w@z
        p=np.exp(logits-logits.max());p/=sum(p)
        raw=1/(1+np.exp(-x@z))
        output=np.where(verify[:,0],fixed,raw)
        loss=(output-.8)**2+.04*(raw-.8)**2
        return p,raw,output,loss
    p,raw,out,L=state(theta)
    score=w-p@w
    dL=(2*(out-.8)*(~verify[:,0])+.08*(raw-.8))*raw*(1-raw)
    path=dL[:,None]*x
    true=p@path+p@(score*L[:,None])
    h=1.e-5
    def cost(z):
        a,_,_,b=state(z)
        return a@b
    diff=np.array([(cost(theta+h*e)-cost(theta-h*e))/(2*h) for e in np.eye(5)])
    q=L+.025*rng.normal(size=k)  # a fixed, approximate action critic at this point
    def estimate(q,correct=True):
        samples=path+score*(L-q)[:,None]
        if correct:
            samples+=p@(score*q[:,None])
        mean=p@samples
        return dict(error_l2=float(np.linalg.norm(mean-true)),
                    variance_trace=float(p@np.sum((samples-mean)**2,axis=1)))
    free=np.zeros_like(p)
    data=dict(valid_plans=k,example_gradient=true.tolist(),
              max_finite_diff_error=float(max(abs(true-diff))),
              path_only_error_l2=float(np.linalg.norm(p@path-true)),
              no_baseline=estimate(free),state_baseline=estimate(free+p@L),
              uncorrected_action_baseline=estimate(q,False),corrected_action_baseline=estimate(q))
    # Second identity: derivative through a fixed shared propagation operator.
    A=rng.uniform(size=(4,4));A*=.70/A.sum(0)
    b=rng.uniform(size=4)
    y=rng.uniform(size=4)
    z=[np.zeros(4)]
    for _ in range(5):
        z.append(b+A@z[-1])
    adj=z[-1]-y
    dA=np.zeros_like(A)
    db=np.zeros_like(b)
    for old in z[-2::-1]:
        dA+=np.outer(adj,old)
        db+=adj
        adj=A.T@adj
    def forward(T,u):
        z=np.zeros_like(u)
        for _ in range(5):
            z=u+T@z
        return .5*np.sum((z-y)**2)
    eA=rng.normal(size=A.shape)
    eb=rng.normal(size=b.shape)
    ref=(forward(A+h*eA,b+h*eb)-forward(A-h*eA,b-h*eb))/(2*h)
    data['adjoint_directional_error']=float(abs(ref-(np.sum(dA*eA)+db@eb)))
    assert data['max_finite_diff_error']<1.e-8
    assert data['corrected_action_baseline']['error_l2']<1.e-12
    assert data['uncorrected_action_baseline']['error_l2']>.001
    assert data['adjoint_directional_error']<1.e-7
    return data


if __name__=='__main__':
    out=json.dumps(check(),indent=2,allow_nan=False)
    print(out)
    Path(__file__).with_suffix('.json').write_text(out+'\n',encoding='utf-8')

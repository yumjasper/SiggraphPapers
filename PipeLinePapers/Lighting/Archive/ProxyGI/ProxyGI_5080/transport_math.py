"""CPU algebraic checks only. No model, scene training, or GPU required."""
from pathlib import Path
import numpy as np
import json

R=np.array([[1.,1.,0.],[0.,0.,1.]])
P=np.array([[.5,0],[.5,0],[0,1.]])
I=np.eye(3)
def T(u):
    return np.array([[0.,0.,.2],[0.,0.,.2],[.6,u,0.]])
def solve(W,b):
    return np.linalg.solve(np.eye(len(W))-W,b)
def norm(x):
    return np.linalg.norm(x,1)
def record():
    data={'merge':[],'update':[]}
    for u in [.6,.1]:
        W=T(u)
        A=R@W@P
        for b in I[:2]:
            fine=solve(W,b)
            coarse=solve(A,R@b)
            data['merge'].append([u,b.argmax().item(),fine[2],coarse[1],abs(fine[2]-coarse[1])])
            if u==.6:
                np.testing.assert_allclose(R@W,A@R)
                np.testing.assert_allclose(R@fine,coarse)
            else:
                np.testing.assert_allclose(norm(R@W-A@R),.25)
    b=I[0]
    W=T(.1)
    z=solve(T(.6),b)
    truth=solve(W,b)
    for i in range(4):
        r=b+W@z-z
        data['update'].append([i,z[2],norm(truth-z),norm(r)/(1-norm(W))])
        assert norm(truth-z)<=norm(r)/(1-norm(W))+1e-12
        z+=r
    # For random passive linear maps check the error decomposition and
    # partial residual update, including signed residuals and model error.
    rng=np.random.default_rng(5080)
    slack=[];differences=[]
    for _ in range(1000):
        W=rng.random((3,3))
        W*=rng.uniform(.1,.96,3)/W.sum(0)
        A=rng.random((2,2))
        A*=rng.uniform(.1,.96,2)/A.sum(0)
        b=rng.random(3);bh=R@b+.1*rng.random(2)
        C=rng.random((4,3));Ch=rng.random((4,2))
        x=solve(W,b);z=rng.random(2)
        r=bh+A@z-z
        computed=(C-Ch@R)@x+Ch@solve(A,R@b-bh+(R@W-A@R)@x+r)
        err=C@x-Ch@z
        differences.append(norm(computed-err))
        M=np.diag(rng.integers(0,2,2))
        zp=z+M@r
        slack.append(norm(r)-(1-norm(A))*norm(M@r)-norm(bh+A@zp-zp))
        np.testing.assert_allclose(solve(W,2*b+I[0]),2*x+solve(W,I[0]),atol=1e-12)
    assert max(differences)<1e-10 and min(slack)>-1e-12
    data.update(random_checks=1000,max_identity_error=max(differences),worst_bound_slack=min(slack))
    return data
if __name__=='__main__':
    report=json.dumps(record(),indent=2)
    print(report)
    Path(__file__).with_suffix('.json').write_text(report+'\n',encoding='utf8')

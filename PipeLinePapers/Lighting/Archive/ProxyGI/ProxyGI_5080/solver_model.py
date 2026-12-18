"""Budgeted light transport on 144 world-space sources and adaptive screen receivers."""
import torch as t
from torch import nn
from torch.nn.functional import scaled_dot_product_attention as sdpa

def take(x,ids):
    return x.gather(1,ids.reshape(*ids.shape,*([1]*(x.ndim-2))).expand(-1,-1,*x.shape[2:]))
def replace(x,ids,val):
    return x.scatter(1,ids[...,None,None].expand_as(val),val)
def split(x):
    b,k,_,d=x.shape
    return x.reshape(b,k,4,2,4,2,d).transpose(3,4).reshape(b,k,16,4,d)
def join(x):
    b,k,_,_,d=x.shape
    return x.reshape(b,k,4,4,2,2,d).transpose(3,4).reshape(b,k,64,d)
def stats(x):
    m=x.mean(-2)
    return t.cat((m,((x-m.unsqueeze(-2))**2).mean(-2).add(1e-6).sqrt()),-1)
def heads(x):
    return x.reshape(*x.shape[:2],4,16).transpose(1,2)
def seq(x):
    return x.transpose(1,2).flatten(-2)
def mlp(i,d,o):
    return nn.Sequential(nn.Linear(i,d),nn.SiLU(),nn.Linear(d,o))

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.query=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,64))
        self.kv=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,128))
        self.o=nn.Linear(64,64)
        self.ff=nn.Sequential(nn.LayerNorm(64),mlp(64,128,64))
    def forward(self,x,y=None):
        k,v=self.kv(x if y is None else y).chunk(2,-1)
        x=x+self.o(seq(sdpa(heads(self.query(x)),heads(k),heads(v))))
        return x+self.ff(x)

class Transport(nn.Module):
    def __init__(self):
        super().__init__()
        self.q=nn.Linear(64,64)
        self.k=nn.Linear(64,64)
        self.mix=nn.Linear(64,4)
    def forward(self,h,z,steps):
        # Shared, nonnegative transport on physical RGB values, not on signed features.
        q,k=heads(self.q(h)),heads(self.k(h))
        mask=z[...,6:9].sum(-1)>0
        logit=(q@k.transpose(-2,-1)).float()*.25
        weights=logit.masked_fill(~mask[:,None,None,:],-1e4).softmax(-1)
        gate=self.mix(h).float().softmax(-1).transpose(1,2)
        a=(gate[...,None]*weights).sum(1)
        rho=z[...,6:9]
        direct=rho*z[...,9:10]
        l=direct
        for _ in range(steps):
            l=direct+rho*(a@l).float()
        return l,mask

class Gather(nn.Module):
    def __init__(self):
        super().__init__()
        self.query=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,64))
        self.key=nn.Linear(64,64)
        self.values=nn.Linear(64,52)
        self.decode=nn.Linear(52,64)
    def forward(self,h,world):
        src,light,mask=world
        q,k=heads(self.query(h)),heads(self.key(src))
        # Last 3 of 16 channels carry linear RGB. Share QK with the learned values.
        v=self.values(src).reshape(*src.shape[:2],4,13).transpose(1,2)
        v=t.cat((v,light[:,None].expand(-1,4,-1,-1).to(v.dtype)),-1)
        mix=sdpa(q,k,v,attn_mask=mask[:,None,None,:])
        return h+self.decode(seq(mix[...,:13])),mix[...,13:].transpose(1,2).float()

class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.ctx=nn.Linear(64,32)
        self.pos=nn.Linear(16,32)
        self.mix=nn.Sequential(nn.SiLU(),nn.Linear(32,5))
    def forward(self,x,h,values):
        u=self.mix(self.pos(x)+self.ctx(h).unsqueeze(-2)).float()
        g=u[...,:4].softmax(-1)*u[...,4:].sigmoid()
        return x[...,6:9]*(g@values).float()

class Solver(nn.Module):
    def __init__(self):
        super().__init__()
        self.surface=mlp(16,64,64)
        self.parent=mlp(32,64,64)
        self.context=Block()
        self.encoder=Block()
        self.light=Transport()
        self.coarse=Gather()
        self.base=Readout()
        self.policy=mlp(96,64,1)
        self.child=mlp(32,64,64)
        self.local=Block()
        self.refine=Gather()
        self.fine=Readout()
    def start(self,x,z,steps=2):
        s=stats(x)
        p=self.parent(s)
        h=self.encoder(self.context(self.surface(z),p))
        light,mask=self.light(h,z,steps)
        world=h,light,mask
        p,basis=self.coarse(p,world)
        gi=self.base(x,p,basis)
        # Marginal reduction of mean absolute linear HDR error, in asinh units.
        score=self.policy(t.cat((p.float(),s),-1)).squeeze(-1).float()
        return p,world,gi,score
    def detail(self,x,p,world,corrected):
        b,k=x.shape[:2]
        u=split(t.cat([x[...,:9],corrected,x[...,10:]],-1))
        h=self.child(stats(u))+p[:,:,None]
        h=self.local(h.reshape(b*k,16,64)).reshape(b,k*16,64)
        h,values=self.refine(h,world)
        return join(self.fine(u,h.reshape(b,k,16,64),values.reshape(b,k,16,4,3)))
    def render(self,raster,fraction=.25,mode='learn',steps=2):
        assert 0<=fraction<=1
        x,z=raster.base(fraction>0)
        p,world,gi,score=self.start(x,z,steps)
        rgb=gi+x[...,6:9]*x[...,9:10]
        k=round(fraction*x.shape[1])
        if not k:return rgb,gi,score
        if mode=='edge':score=x[...,11].mean(-1)
        if mode=='uniform':
            ids=((t.arange(k,device=x.device)+.5)*x.shape[1]/k).long()[None]
        elif mode=='learn' or mode=='edge':ids=score.topk(k,sorted=False).indices
        else:raise ValueError(mode)
        u=take(x,ids)
        corrected=raster.fine(ids)
        fg=self.detail(u,take(p,ids),world,corrected)
        return replace(rgb,ids,fg+u[...,6:9]*corrected),replace(gi,ids,fg),score

"""Procedural triangle assets, flat diffuse colors, depth-first stackless BVH."""
import numpy as np
from itertools import product

def gallery(seed, export=None, *, varied=False, open_top=False):
    rng=np.random.default_rng(seed)
    tris=[]; colors=[]
    plaster=(.70,.64,.52); clay=(.70,.19,.08); teal=(.055,.36,.34)
    ivory=(.83,.8,.7); yellow=(.86,.46,.085); dark=(.08,.095,.11)
    def quad(a,b,c,d,mat):
        tris.extend([[a,b,c],[a,c,d]])
        colors.extend([mat,mat])
    def box(a,b,mat):
        pts=list(product(*zip(a,b)))
        for ids in [(0,1,3,2),(4,5,7,6),(0,4,5,1),(2,6,7,3),(0,2,6,4),(1,3,7,5)]:
            quad(*(pts[i] for i in ids),mat)
    def surface(pts,mat):
        for row,nxt in zip(pts,pts[1:]):
            for i in range(len(row)-1):
                quad(row[i],nxt[i],nxt[i+1],row[i+1],mat)
    def lathe(x,z,profile,mat,n=40,flute=0):
        phi=np.linspace(0,2*np.pi,n+1)
        rows=[]
        for y,r in profile:
            r=r*(1+flute*np.cos(12*phi))
            rows.append(np.stack([x+r*np.sin(phi),np.full_like(phi,y),z+r*np.cos(phi)],1))
        surface(rows,mat)
    def knot(x,y,z,scale):
        u=np.linspace(0,2*np.pi,145)
        def line(t):
            return np.array([np.sin(t)+2*np.sin(2*t),np.cos(t)-2*np.cos(2*t),-np.sin(3*t)]).T
        tang=line(u+.0001)-line(u-.0001)
        tang/=np.linalg.norm(tang,axis=1,keepdims=True)
        a=np.cross(tang,[0,0,1]);a/=np.linalg.norm(a,axis=1,keepdims=True)
        b=np.cross(tang,a)
        angle=np.linspace(0,2*np.pi,21)[None,:,None]
        surface([x,y,z]+scale*(line(u)[:,None]+.43*(a[:,None]*np.cos(angle)+b[:,None]*np.sin(angle))),yellow)
    # Room opens onto the camera. The analytic area light lies just below ceiling.
    test=seed in (101,102)
    left,right=(clay,teal) if seed%2 else (teal,clay)
    if not test:
        left,right=rng.uniform(.08,.78,(2,3))
    if varied:
        if test or seed==103:
            raise ValueError("Reserved diagnostic scenes use the original gallery")
        plaster=rng.uniform(.44,.8)*rng.uniform(.8,1.12,3)
        ivory=rng.uniform(.53,.86,3)
    quad((-2.5,0,-2),(2.5,0,-2),(2.5,0,3),(-2.5,0,3),plaster)
    quad((-2.5,3.7,-2),(2.5,3.7,-2),(2.5,3.7,3),(-2.5,3.7,3),ivory)
    for x,m in [(-2.5,left),(2.5,right)]:
        quad((x,0,-2),(x,3.7,-2),(x,3.7,3),(x,0,3),m)
    quad((-2.5,0,-2),(-2.5,3.7,-2),(2.5,3.7,-2),(2.5,0,-2),plaster)
    if seed==103:
        for x,m in [(-2.5,clay),(2.5,teal)]:
            colors[4 if x<0 else 6]=colors[5 if x<0 else 7]=m
        box((-1.72,0,-1.27),(-.41,2.35,.02),ivory)
        box((.23,0,-.45),(1.58,.75,.9),ivory)
        lathe(.92,.23,[(1.4-.65*np.cos(t),.65*np.sin(t)) for t in np.linspace(0,np.pi,17)],yellow,32)
    elif varied:
        for _ in range(rng.integers(2,11)):
            x,z=rng.uniform([-2,-1.4],[2,1.42])
            w,h,d=rng.uniform([.09,.26,.1],[.49,2.88,.58])
            mat=rng.uniform(.055,.84,3)
            if rng.random()<.21:
                lathe(x,z,[(0,w*.76),(.38*h,w),(.77*h,w*rng.uniform(.25,1)),(h,w*.45),(h,0)],mat,12)
            else:
                box((x-w,0,z-d),(x+w,h,z+d),mat)
        if rng.random()<.45:
            x,z=rng.uniform([-2.3,-1.87],[.72,.4])
            mat=rng.uniform(.12,.86,3)
            for i in range(rng.integers(3,9)):
                b=x+i*.21
                box((b,0,z),(b+.095,2.9,z+.16),mat)
    elif not test:
        for _ in range(7):
            x,z=rng.uniform([-1.9,-1.5],[1.9,1.0]);w,h=rng.uniform([.1,.3],[.5,2.65])
            box((x-w,0,z-w),(x+w,h,z+w),rng.uniform(.05,.82,3))
        lathe(0,1.35,[(0,.27),(.34,.36),(.65,.14),(.7,.01)],ivory,16)
    elif seed==101:
        for i in range(7):
            box((.33+i*.31,0,-1.98),(.64+i*.31,.24*(i+1),.25),ivory)
        for i in range(10):
            x=-2.47+i*.175
            box((x,.001,-1.97),(x+.073,3.68,-1.65),clay)
        x=-.63
        lathe(x,.3,[(0,.68),(.08,.68),(.11,.60),(.57,.60),(.6,.68),(.71,.68),(.71,0)],ivory,48)
        knot(x,1.48,.3,.31)
        lathe(1.37,.84,[(0,.28),(.06,.32),(.45,.36),(.64,.16),(.86,.13),(.86,.09),(.72,.09),(.64,0)],teal,72,.05)
    else:
        for i in range(11):
            x=.54+i*.182
            box((x,0,-1.34),(x+.066,3.02,-1.13),yellow)
        for i in range(5):
            box((-2.49,0,-1.98+i*.47),(-.58,1.36-i*.26,-1.51+i*.47),teal)
        for x,z,h,r,m in [(-.47,.57,1.75,.49,ivory),(.58,-.02,2.34,.52,clay),(.61,1.05,.84,.33,yellow)]:
            profile=[(0,.61),(.04,.7),(.23,.93),(.4,1),(.58,.94),(.71,.73),(.78,.41),(.87,.32),(.98,.34),(1,.4),(1,.28),(.83,.24),(.7,.05),(.7,0)]
            lathe(x,z,[(h*y,r*w) for y,w in profile],m,84,.058)
    if open_top:
        assert varied
        del tris[2:4],colors[2:4]
    verts=np.array(tris,np.float32)
    if seed==103:
        # V1/V2 need consistent winding and flat vertex normals.
        for group,center,sign in [(slice(0,10),(0,1.85,.5),-1),
                                  (slice(10,22),(-1.065,1.175,-.625),1),
                                  (slice(22,34),(.905,.375,.225),1),
                                  (slice(34,None),(.92,1.4,.23),1)]:
            t=verts[group]
            normal=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
            flip=((t.mean(1)-center)*normal).sum(1)*sign<0
            t[flip]=t[flip][:,[0,2,1]]
        verts=np.delete(verts,[2,3],axis=0)
        del colors[2:4]
        # Split planar faces without changing the surfaces.
        for start,stop,steps in [(8,32,2),(0,8,3)]:
            patch=verts[start:stop]
            for _ in range(steps):
                a,b,c=patch.transpose(1,0,2)
                ab,bc,ca=(a+b)*.5,(b+c)*.5,(c+a)*.5
                patch=np.asarray([[a,ab,ca],[ab,b,bc],[ca,bc,c],[ab,bc,ca]]).transpose(2,0,1,3).reshape(-1,3,3)
            verts=np.concatenate([verts[:start],patch,verts[stop:]])
            colors[start:stop]=np.repeat(colors[start:stop],4**steps,axis=0).tolist()
    color=np.array(colors,np.float32)
    a,b,c=verts.transpose(1,0,2)
    n=np.cross(b-a,c-a);length=np.linalg.norm(n,axis=1)
    keep=length>1e-7
    verts=verts[keep];color=color[keep];n=n[keep]/length[keep,None]
    if export:
        with open(export,'w',encoding='ascii') as f:
            for i,(tri,col) in enumerate(zip(verts,color)):
                for v in tri:
                    f.write('v '+' '.join('%.7g'%x for x in [*v,*col])+'\n')
                f.write('f %d %d %d\n'%(3*i+1,3*i+2,3*i+3))
    a,b,c=verts.transpose(1,0,2)
    packed=np.column_stack([a,b-a,c-a,n,color,np.zeros(len(n))]).astype('f')
    centers=verts.mean(1)
    nodes=[];order=[]
    def split(ids):
        idx=len(nodes);nodes.append(None)
        pts=verts[ids].reshape(-1,3)
        lo=pts.min(0)-.00001;hi=pts.max(0)+.00001
        start=len(order);count=0
        if len(ids)<=4:
            order.extend(ids);count=len(ids)
        else:
            axis=np.ptp(centers[ids],axis=0).argmax()
            ids=ids[np.argsort(centers[ids,axis])]
            split(ids[:len(ids)//2]);split(ids[len(ids)//2:])
        nodes[idx]=[*lo,len(nodes),*hi,start*8+count]
    split(np.arange(len(n)))
    return packed[order],np.array(nodes,'f')

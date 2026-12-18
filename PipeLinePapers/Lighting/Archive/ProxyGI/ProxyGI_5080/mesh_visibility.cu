// Area-to-area tests only. No point-to-point visibility or ray traversal.
// Inputs scaled to unit order. Numerical guard bands are empirical.
typedef unsigned int U;
static __device__ __forceinline__ U spread(U x){
    x=(x|(x<<16))&0x030000ffu; x=(x|(x<<8))&0x0300f00fu;
    x=(x|(x<<4))&0x030c30c3u; x=(x|(x<<2))&0x09249249u; return x;
}
extern "C" __global__ void morton(const float* t, int n, U* key){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n)return;
    const float* a=t+i*9; U code=0;
    #pragma unroll
    for(int d=0;d<3;d++){
        float c=(a[d]+a[d+3]+a[d+6])*(1.f/3.f);
        U q=(U)fmaxf(0,fminf(1023,(c+1.f)*512.f));
        code|=spread(q)<<d;
    }
    key[i]=code;
}
struct Box {float3 l,h;};
__device__ float3 minimum(float3 a,float3 b){return make_float3(fminf(a.x,b.x),fminf(a.y,b.y),fminf(a.z,b.z));}
__device__ float3 maximum(float3 a,float3 b){return make_float3(fmaxf(a.x,b.x),fmaxf(a.y,b.y),fmaxf(a.z,b.z));}
__device__ float3 sub(float3 a,float3 b){return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ float3 xyz(float4 a){return make_float3(a.x,a.y,a.z);}
__device__ float3 cross3(float3 a,float3 b){
    return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}
__device__ float dot(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ float l1(float3 v){return fabsf(v.x)+fabsf(v.y)+fabsf(v.z);}
__device__ Box triBox(const float3* v){
    return {minimum(v[0],minimum(v[1],v[2])),maximum(v[0],maximum(v[1],v[2]))};
}
extern "C" __global__ void reduceBoxes(const float3* vertices,const Box* child,int n,Box* out,int bottom){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    Box t={make_float3(1e20f,1e20f,1e20f),make_float3(-1e20f,-1e20f,-1e20f)};
    if(i<n) t=bottom ? triBox(vertices+3*i) : child[i];
    #pragma unroll
    for(int step=16;step>0;step>>=1){
        #define AGG(a,f) a=f(a,__shfl_down_sync(0xffffffffu,a,step))
        AGG(t.l.x,fminf);AGG(t.l.y,fminf);AGG(t.l.z,fminf);
        AGG(t.h.x,fmaxf);AGG(t.h.y,fmaxf);AGG(t.h.z,fmaxf);
        #undef AGG
    }
    if(!(i&31) && i<n)out[i>>5]=t;
}
struct Region {float3 x,y,d,lo,hi; float r;};
__device__ Region region(const float4* q){
    Region a; a.x=xyz(q[0]); a.y=xyz(q[1]); a.d=sub(a.y,a.x);
    a.r=fmaxf(q[0].w,q[1].w)+2e-6f;
    float3 pad=make_float3(a.r,a.r,a.r);
    a.lo=sub(minimum(a.x,a.y),pad);
    a.hi=sub(maximum(a.x,a.y),make_float3(-a.r,-a.r,-a.r));
    return a;
}
__device__ bool overlap(Box b,Region a,int tight){
    if(b.h.x<a.lo.x||b.h.y<a.lo.y||b.h.z<a.lo.z||
       b.l.x>a.hi.x||b.l.y>a.hi.y||b.l.z>a.hi.z)return false;
    if(!tight)return true;
    // Support intervals along three directions perpendicular to both
    // the endpoint-center difference and one world axis. No normalization.
    const float3 w=sub(b.h,b.l);
    const float3 p=sub(b.l,a.x);
    const float3 v=make_float3(2*p.x+w.x,2*p.y+w.y,2*p.z+w.z);
    const float3 e=make_float3(w.x+2*a.r,w.y+2*a.r,w.z+2*a.r);
    const float3 r=cross3(v,a.d);
    const float x=fabsf(a.d.x),y=fabsf(a.d.y),z=fabsf(a.d.z);
    const float tol=2e-6f*(x+y+z)+1e-12f;
    return fabsf(r.x)<=y*e.z+z*e.y+tol && fabsf(r.y)<=z*e.x+x*e.z+tol &&
           fabsf(r.z)<=x*e.y+y*e.x+tol;
}
__device__ float divlow(float edge,float d,float w){return edge/(edge<0?d-w:d+w);}
__device__ float divhigh(float edge,float d,float w){return edge/(edge<0?d+w:d-w);}
// 0 excludes this triangle, 1 unresolved, 2 single triangle certifies a full block.
__device__ int classify(const float3* v,Region a){
    float3 u=sub(v[1],v[0]),t=sub(v[2],v[0]);
    float3 n=cross3(u,t);
    if(l1(n)<1e-12f || l1(n)<2.e-5f*l1(u)*l1(t))return 1;
    float p=dot(n,sub(a.x,v[0])),q=dot(n,sub(a.y,v[0]));
    const float w=l1(n)*(a.r+3e-6f);
    if((p>w&&q>w)||(p<-w&&q<-w))return 0;
    if(fabsf(p)<=w||fabsf(q)<=w)return 1;
    p=fabsf(p);q=fabsf(q);bool all=true;
    #pragma unroll
    for(int k=0;k<3;k++){
        const float3 inward=cross3(n,sub(v[(k+1)%3],v[k]));
        const float x=dot(inward,sub(a.x,v[k])),y=dot(inward,sub(a.y,v[k]));
        const float s=(a.r+3e-6f)*l1(inward);
        const float lo=divlow(x-s,p,w)+divlow(y-s,q,w);
        const float hi=divhigh(x+s,p,w)+divhigh(y+s,q,w);
        if(hi<-1e-9f)return 0;
        if(lo<=1e-9f)all=false;
    }
    return all?2:1;
}
// A triangle is selected only if its plane strictly separates the entire
// endpoint boxes. Positive/negative orientations are checked independently.
__device__ int facing(const float3* v,Region a){
    float3 u=sub(v[1],v[0]),t=sub(v[2],v[0]);
    float3 n=cross3(u,t);
    if(l1(n)<1e-12f || l1(n)<2.e-5f*l1(u)*l1(t))return 0;
    float p=dot(n,sub(a.x,v[0])),q=dot(n,sub(a.y,v[0]));
    const float w=l1(n)*(a.r+3e-6f);
    if(p>w && q<-w)return 1;
    if(p<-w && q>w)return 2;
    return 0;
}
// Point strictly interior to the convex hull of two equal enlarged cubes.
// For unequal cubes use the common OUTER radius throughout the proof.
__device__ bool inside(float3 p,Region a){
    const float3 v=sub(p,a.x),d=a.d;
    const float w=a.r-1.e-5f;
    if(w<=0.f || l1(d)<1.e-5f)return false;
    if(v.x<=fminf(0.f,d.x)-w || v.x>=fmaxf(0.f,d.x)+w ||
       v.y<=fminf(0.f,d.y)-w || v.y>=fmaxf(0.f,d.y)+w ||
       v.z<=fminf(0.f,d.z)-w || v.z>=fmaxf(0.f,d.z)+w)return false;
    const float3 r=cross3(v,d);
    const float x=fabsf(d.x),y=fabsf(d.y),z=fabsf(d.z);
    return (y+z==0 || fabsf(r.x)<w*(y+z)) &&
           (x+z==0 || fabsf(r.y)<w*(x+z)) &&
           (x+y==0 || fabsf(r.z)<w*(x+y));
}
__device__ int sheet(const float3* vert,const int3* adj,int i,Region a){
    const float3* v=vert+3*i;
    int side=facing(v,a);
    if(!side)return 0;
    int3 links=adj[i];
    int mark=0;
    #pragma unroll
    for(int k=0;k<3;k++){
        const float3 p=v[k],q=v[(k+1)%3];
        if(inside(p,a)) mark|=side;
        const Box box={minimum(p,q),maximum(p,q)};
        if(overlap(box,a,1)){
            const int j=(k==0?links.x:(k==1?links.y:links.z));
            if(j<0 || facing(vert+3*j,a)!=side) mark|=(side<<2);
        }
    }
    return mark;
}
#ifdef SURFACE_CHECK
// Optional second pass over ambiguous pairs of actual triangular patches.
// A plane through any three endpoint vertices can separate the open
// connecting family from a nearby triangle touching one of its ends.
// Equality is used only for exactly shared vertices. Uncertain -> keep.
__device__ bool equal3(float3 a,float3 b){return a.x==b.x && a.y==b.y && a.z==b.z;}
__device__ bool endSeparates(const float3* p,const float3* v){
    for(int i=0;i<4;i++)for(int j=i+1;j<5;j++)for(int k=j+1;k<6;k++){
        const float3 edge1=sub(p[j],p[i]),edge2=sub(p[k],p[i]);
        const float3 n=cross3(edge1,edge2);
        if(l1(n)<1e-13f)continue;
        const float tol=4e-6f*(l1(n)+l1(edge1)*l1(edge2));
        int side=0;
        #pragma unroll
        for(int h=0;h<6;h++){
            if(h==i || h==j || h==k)continue;
            const float dotval=dot(n,sub(p[h],p[i]));
            if(fabsf(dotval)<=tol || dotval*side<0){side=0;break;}
            side=(dotval>0)?1:-1;
        }
        if(!side)continue;
        bool outside=true;
        #pragma unroll
        for(int h=0;h<3;h++){
            if(equal3(v[h],p[i]) || equal3(v[h],p[j]) || equal3(v[h],p[k]))continue;
            if(dot(n,sub(v[h],p[i]))*side>=-tol)outside=false;
        }
        if(outside)return true;
    }
    return false;
}
#endif
// One warp owns one region pair. Level 0 contains individual triangles.
// mode 0 = enclosing box only, 1 = add three axes, 2 = also test polygons,
// mode 3 = identical to mode 2 but stop as soon as a blocker is proved.
extern "C" __global__ void checkPairs(const float3* vert,const Box* tree,const int2* meta,
    int top,const float4* query,int nq,int mode,int cap,int* stats,U* bits,int verify,
    const int3* adj
#ifdef SURFACE_CHECK
    ,const float3* actual
#endif
    ){
    const int id=blockIdx.x*blockDim.x+threadIdx.x,lane=id&31,idx=id>>5;
    if(idx>=nq)return;
    Region a=region(query+2*idx);
    int level=top, group=0, visits=0,leaves=0, possible=0,uncertain=0,solid=0,truncated=0;
    U todo[7];int flags=0;
    while(true){
        if(cap && visits>=cap){truncated=1;break;}
        ++visits;
        const int2 m=meta[level]; const int i=group*32+lane;
        bool keep=false;
        if(i<m.y){
            const Box b=(level==0)?triBox(vert+3*i):tree[m.x+i];
            keep=overlap(b,a,mode!=0);
        }
        U hit=__ballot_sync(0xffffffffu,keep);
        if(level==0){
            leaves++;possible+=__popc(hit);
            if(verify && !lane)bits[idx*((m.y+31)/32)+group]=hit;
            if(hit && mode>=2){
                int status=keep?classify(vert+3*i,a):0;
#ifdef SURFACE_CHECK
                if(status==1 && endSeparates(actual+6*idx,vert+3*i))status=0;
#endif
                uncertain+=__popc(__ballot_sync(0xffffffffu,status==1));
                solid+=__popc(__ballot_sync(0xffffffffu,status==2));
                if(mode>=3 && solid)break;
                if(mode==4 && ((flags&12)!=12)){
                    int mark=keep?sheet(vert,adj,i,a):0;
                    #pragma unroll
                    for(int k=1;k<=8;k*=2){
                        if(__any_sync(0xffffffffu,mark&k))flags|=k;
                    }
                }
            }
        }
        if(level>0 && hit){
            todo[level]=hit&(hit-1);
            group=group*32+(__ffs(hit)-1); --level;continue;
        }
        do {++level; group>>=5;} while(level<=top && !todo[level]);
        if(level>top)break;
        const U rest=todo[level];todo[level]=rest&(rest-1);
        group=group*32+(__ffs(rest)-1); --level;
    }
    if(mode==4 && !solid && !truncated && (flags & ~(flags>>2) & 3))solid=1;
    if(!lane){
        int* s=stats+6*idx;
        s[0]=visits;s[1]=leaves;s[2]=possible;s[3]=uncertain;s[4]=solid;s[5]=truncated;
    }
}
// Independent of the hierarchy. Materializes candidate bits for small audit subsets.
extern "C" __global__ void flat(const float3* vert,int n,const float4* query,U* bits,int tight){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    Region a=region(query+blockIdx.y*2);
    const U hit=__ballot_sync(0xffffffffu,i<n && overlap(triBox(vert+3*i),a,tight));
    if(!(i&31)&&i<n)bits[blockIdx.y*((n+31)/32)+(i>>5)]=hit;
}

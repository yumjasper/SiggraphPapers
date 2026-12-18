// Flat, two-sided Lambert triangles. All radiometry and estimator math in FP32.
typedef float3 V;
#define D __device__ __forceinline__
D V v(float x,float y,float z){return make_float3(x,y,z);}
D V operator+(V a,V b){return v(a.x+b.x,a.y+b.y,a.z+b.z);}
D V operator-(V a,V b){return v(a.x-b.x,a.y-b.y,a.z-b.z);}
D V operator*(V a,float b){return v(a.x*b,a.y*b,a.z*b);}
D V operator*(V a,V b){return v(a.x*b.x,a.y*b.y,a.z*b.z);}
D float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
D V cross(V a,V b){return v(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
D V unit(V a){return a*rsqrtf(dot(a,a));}
D float lum(V a){return dot(a,v(.2126f,.7152f,.0722f));}
D float sat(float x){return fmaxf(0.f,fminf(1.f,x));}
D V get(const float *p){return v(p[0],p[1],p[2]);}
D unsigned hash32(unsigned x){
 x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);
}
D float rnd(unsigned &s){s+=0x9e3779b9u;return (hash32(s)>>8)*0x1p-24f;}
struct Tri {V a,e,f,n,r;float pad;};
struct Node {V lo;float skip;V hi;float code;};
struct Scene {const Tri* tri;const Node* tree;int size;};
template<bool shadow>
D int intersect(Scene g,V o,V d,float &best){
 V inv=v(1.f/(d.x+1e-30f),1.f/(d.y+1e-30f),1.f/(d.z+1e-30f));
 int hit=-1,i=0;
 while(i<g.size){
    Node b=g.tree[i];
    V a=(b.lo-o)*inv,c=(b.hi-o)*inv;
    float t0=fmaxf(0.f,fmaxf(fminf(a.x,c.x),fmaxf(fminf(a.y,c.y),fminf(a.z,c.z))));
    float t1=fminf(best,fminf(fmaxf(a.x,c.x),fminf(fmaxf(a.y,c.y),fmaxf(a.z,c.z))));
    if(t0>t1){i=int(b.skip);continue;}
    ++i;
    int code=int(b.code),base=code>>3;
    for(int j=base;j<base+(code&7);j++){
        Tri t=g.tri[j]; V p=cross(d,t.f); float det=dot(t.e,p);
        if(fabsf(det)<1e-10f)continue;
        V s=o-t.a;float u=dot(s,p)/det;
        if(u<0.f||u>1.f)continue;
        V q=cross(s,t.e);float w=dot(d,q)/det;
        if(w<0.f||u+w>1.f)continue;
        float dist=dot(t.f,q)/det;
        if(dist>1e-5f&&dist<best){best=dist;hit=j;if(shadow)return j;}
    }
 }
 return hit;
}
D float direct(Scene g,V o,V n,float lx,float lz,float power,unsigned &s){
 V dir=v(lx+1.3f*(rnd(s)-.5f),3.61f,lz+1.1f*(rnd(s)-.5f))-o;
 float d2=dot(dir,dir),len=sqrtf(d2);dir=dir*(1.f/len);
 float geom=sat(dot(dir,n))*sat(dir.y);
 if(geom==0||intersect<true>(g,o,dir,len)>=0)return 0.f;
 return power*1.43f*.318309886f*geom/d2;
}
struct Band {V l,h;};
extern "C" __global__ void render(const Tri* tri,const Node* tree,int nn,int W,int H,
 unsigned seed,int spp,int extra,float lx,float lz,float power,int mode,
 const Band* band,const float2* weights,float4* fresh,V* img,V* indirect,V* pairs){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=W*H)return;
 int tile=i/16,k=i%16,px=(tile%(W/4))*4+k%4,py=(tile/(W/4))*4+k/4;
 int pix=py*W+px;
 Scene g={tri,tree,nn};
 V o=v(0,1.77f,5.68f),d=unit(v((px+.5f-W*.5f)/(.99f*W),(H*.5f-py-.5f)/(.99f*W)-.038f,-1));
 float dist=100.f;int id=intersect<false>(g,o,d,dist);
 V zero=v(0,0,0);
 if(id<0){img[pix]=indirect[pix]=zero;if(mode)fresh[i]=make_float4(0,0,0,-1);return;}
 Tri t=tri[id];V n=t.n*(dot(t.n,d)<0?1.f:-1.f);V x=o+d*dist+n*.00015f;
 V axis=unit(cross(n,fabsf(n.y)<.95f?v(0,1,0):v(1,0,0))), other=cross(n,axis);
 unsigned s=hash32(i^hash32(seed));int ns=spp+int((((tile/8)*4051)*8+tile%8+int(hash32(seed)%(W*H/16)))%(W*H/16)<extra);
 V gi=zero;float dl=0;float2 a=mode?weights[tile]:make_float2(0,0);
 for(int r=0;r<ns;r++){
    dl+=direct(g,x,n,lx,lz,power,s);
    float u=rnd(s),w=rnd(s),si,co;sincosf(6.2831853f*w,&si,&co);
    V ray=(axis*co+other*si)*sqrtf(u)+n*sqrtf(1.f-u);
    float far=100.f;int hit=intersect<false>(g,x,ray,far);V y=zero;
    if(hit>=0){
        Tri q=tri[hit];V m=q.n*(dot(q.n,ray)<0?1.f:-1.f);
        y=q.r*direct(g,x+ray*far+m*.00015f,m,lx,lz,power,s);
    }
    if(mode){
        int j=int(u*4)*4+int(w*4);Band b=band[tile*16+j];
        if(r==0)fresh[i]=make_float4(y.x,y.y,y.z,j);
        if(mode==3){
            V *p=pairs+i*3;float sign=r==0?1.f:-1.f;
            if(!r)p[0]=p[1]=p[2]=zero;
            p[0]=p[0]+t.r*y*sign;p[1]=p[1]+t.r*b.l*sign;p[2]=p[2]+t.r*b.h*sign;
        }
        y=y-b.l*a.x-b.h*a.y;
    }
    gi=gi+y;
 }
 indirect[pix]=t.r*gi*(1.f/ns);
 img[pix]=indirect[pix]+t.r*(dl/ns);
}
// One thread per tile updates the previous snapshot, before any new paths.
extern "C" __global__ void prepare(int count,int first,float motion,float power,float change,
 float4* history,const float4* fresh,Band* band,float* feat){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=count)return;
 V zero=v(0,0,0),sum=zero,values[16];int hits[16]={};
 for(int j=0;j<16;j++)values[j]=zero;
 if(!first)for(int j=0;j<16;j++){
    float4 a=fresh[16*i+j];int bin=int(a.w);
    if(bin>=0){values[bin]=values[bin]+v(a.x,a.y,a.z);hits[bin]++;}
 }
 float age=0,valid=0,peak=0;V means[4]={};
 for(int j=0;j<16;j++){
    float4 prev=first?make_float4(0,0,0,-1):history[16*i+j];
    float life=hits[j]?0:(prev.w<0?-1:prev.w+1);
    V b=hits[j]?values[j]*(1.f/hits[j]):v(prev.x,prev.y,prev.z);
    history[16*i+j]=make_float4(b.x,b.y,b.z,life);
    hits[j]=life>=0;values[j]=b;sum=sum+b;valid+=hits[j];age+=fmaxf(life,0);peak=fmaxf(peak,lum(b));
 }
 V avg=sum*(1.f/fmaxf(valid,1.f));
 for(int j=0;j<16;j++){
    if(!hits[j])values[j]=avg;
    int g=(j/8)*2+(j%4)/2;means[g]=means[g]+values[j]*.25f;
 }
 float lo=0,hi=0;
 for(int j=0;j<16;j++){
    V m=means[(j/8)*2+(j%4)/2];Band b={m-avg,values[j]-m};band[16*i+j]=b;
    lo+=lum(b.l)*lum(b.l);hi+=lum(b.h)*lum(b.h);
 }
 float *f=feat+10*i;float scale=lum(avg)+1e-5f;
 f[0]=sqrtf(lo/16)/scale;f[1]=sqrtf(hi/16)/scale;f[2]=peak/scale;
 f[3]=valid/16;f[4]=age/128;f[5]=motion;f[6]=lum(avg);f[7]=power;f[8]=change;f[9]=1;
}
extern "C" __global__ void gate(int count,int mode,const float* f,const float* w,float2* out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(mode!=2){
    if(i>=count)return;
    float a=0,b=0;
    for(int j=0;j<10;j++){a+=f[i*10+j]*w[j];b+=f[i*10+j]*w[10+j];}
    out[i]=make_float2(sat(a),sat(b));return;
 }
 int row=i/32,lane=i%32;if(row>=count)return;
 float a=w[288+lane];
 for(int j=0;j<9;j++)a+=w[lane*9+j]*f[row*10+j];
 a=a/(1+expf(-a));
 float b=w[1344+lane];
 for(int j=0;j<32;j++)b+=w[320+lane*32+j]*__shfl_sync(0xffffffff,a,j);
 b=b/(1+expf(-b));
 float p=b*w[1376+lane],q=b*w[1408+lane];
 for(int j=16;j>0;j/=2){p+=__shfl_down_sync(0xffffffff,p,j);q+=__shfl_down_sync(0xffffffff,q,j);}
 if(!lane)out[row]=make_float2(1/(1+expf(-p-w[1440])),1/(1+expf(-q-w[1441])));
}

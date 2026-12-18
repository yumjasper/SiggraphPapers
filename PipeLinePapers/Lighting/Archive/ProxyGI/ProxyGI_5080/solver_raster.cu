// Camera and light depth maps only. No BVH, ray queries or path labels.
typedef float3 V;
typedef unsigned long long U;
#define F __device__ __forceinline__
F V v(float x,float y,float z){return make_float3(x,y,z);}
F V operator+(V a,V b){return v(a.x+b.x,a.y+b.y,a.z+b.z);}
F V operator-(V a,V b){return v(a.x-b.x,a.y-b.y,a.z-b.z);}
F V operator*(V a,float k){return v(a.x*k,a.y*k,a.z*k);}
F float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
F float sat(float a){return fminf(1,fmaxf(0,a));}
struct Tri { V a,e,f,n,r; float pad; };
F V lamp(float x,float z,int k,int diag){
 int m=k<4?2:4,j=k<4?k:k-4;
 float u=(j%m+.5f)/m,w=(j/m+.5f)/m;
 if(diag){
    // Equal-area square-to-triangle mapping.
    float t=sqrtf(u);u=t*(1-w);w*=t;
    return v(x-.38890873f+.77781746f*u+.38890873f*w,diag*.001f,z-.22453656f+.67360968f*w);
 }
 return v(x+1.3f*(u-.5f),3.61f,z+1.1f*(w-.5f));
}
F float extent(int diag){return diag?6007.5f/diag:2.65f;}
F float focal(int W,int diag){return (diag?1.7f:.99f)*W;}
F V camera(int diag){return v(0,1.77f,diag?8.5f:5.68f);}
F float edge(V a,V b,V p){return (b.x-a.x)*(p.y-a.y)-(b.y-a.y)*(p.x-a.x);}
F void triangle(V a,V b,V c,int W,int H,int id,U* buf){
 float area=edge(a,b,c);
 if(fabsf(area)<1e-9f)return;
 int x0=max(0,int(floorf(fminf(a.x,fminf(b.x,c.x)))));
 int y0=max(0,int(floorf(fminf(a.y,fminf(b.y,c.y)))));
 int x1=min(W-1,int(ceilf(fmaxf(a.x,fmaxf(b.x,c.x)))));
 int y1=min(H-1,int(ceilf(fmaxf(a.y,fmaxf(b.y,c.y)))));
 if(x0>x1||y0>y1)return;
 int w=x1-x0+1;
 for(int j=threadIdx.x;j<w*(y1-y0+1);j+=blockDim.x){
   int x=x0+j%w,y=y0+j/w;V p=v(x+.5f,y+.5f,0);
   float s=edge(b,c,p)/area,t=edge(c,a,p)/area,r=edge(a,b,p)/area;
   if(fminf(s,fminf(t,r))>=-1e-6f){
     float depth=1/(s*a.z+t*b.z+r*c.z);
     atomicMin(buf+y*W+x, (U(__float_as_uint(depth))<<32)|unsigned(id));
   }
 }
}
extern "C" __global__ void depth(const Tri* tri,U* cam,U* atlas,int W,int H,int R,float lx,float lz,int diag){
 int k=int(blockIdx.y)-1,id=blockIdx.x;
 Tri t=tri[id]; V a[3]={t.a,t.a+t.e,t.a+t.f},p[4];int n=0;
 V o=k<0?camera(diag):lamp(lx,lz,k,diag);
 float f=k<0?focal(W,diag):R/(2*extent(diag));
 if(k>=0){W=H=R;cam=atlas+k*R*R;}
 #pragma unroll
 for(int i=0;i<3;i++){
    V d=a[i]-o;
    a[i]=k<0?v(d.x,-d.y,-d.z):v(d.x,d.z,-d.y);
 }
 for(int i=0;i<3;i++){
    V u=a[i],b=a[(i+1)%3];
    bool j=u.z>=.03f,l=b.z>=.03f;
    if(j)p[n++]=u;
    if(j!=l)p[n++]=u+(b-u)*((.03f-u.z)/(b.z-u.z));
 }
 if(n<3)return;
 for(int i=0;i<n;i++){
    V u=p[i];p[i]=v(W*.5f+f*u.x/u.z,H*.5f+f*(u.y/u.z-((k<0&&!diag)?.038f:0.f)),1/u.z);
 }
 triangle(p[0],p[1],p[2],W,H,id,cam);
 if(n==4)triangle(p[0],p[2],p[3],W,H,id,cam);
}
F V uvdir(int i,int R,int diag){
 float d=extent(diag)*2/R;
 return v((i%R+.5f-R*.5f)*d,-1,(i/R+.5f-R*.5f)*d);
}
F float irradiance(V x,V n,V light,int k,const U* atlas,int R,int diag,float& open){
 V d=light-x;
 float inv=1/fmaxf(1e-6f,dot(d,d));
 float g=(diag?3200.f*.26197268f*(diag/13350.f)*(diag/13350.f):20.f*1.43f)*.318309886f*inv*inv*fmaxf(0,dot(n,d))*fmaxf(0,d.y);
 open=g;
 if(g<=0||d.y<=.0001f)return 0;
 float s=R/(2*extent(diag)*d.y);
 int u=int(floorf(R*.5f-d.x*s)),w=int(floorf(R*.5f-d.z*s));
 // A missing light frustum has no evidence of occlusion.
 if(u<0||u>=R||w<0||w>=R)return g;
 U z=atlas[(k*R+w)*R+u];if(unsigned(z)==0xffffffffu)return g;
 float depth=__uint_as_float(unsigned(z>>32));
 V q=uvdir(w*R+u,R,diag);
 // Compare at the texel centre using a receiver-plane correction.
 float dn=dot(n,q);
 float expected=dn<-.001f?fminf(d.y+.15f,fmaxf(d.y-.15f,-dot(n,d)/dn)):d.y;
 return depth+.004f>=expected?g:0;
}
F void put(float* a,V b){a[0]=b.x;a[1]=b.y;a[2]=b.z;}
F void record(float* a,V x,V n,V rho,V d,float lit,float un,float stddev){
 put(a,x*(1.f/3));put(a+3,n);put(a+6,rho);
 a[9]=lit;a[10]=un;a[11]=stddev;
 float len=sqrtf(dot(d,d)+1e-9f);
 put(a+12,d*(1/len));a[15]=len*.2f;
}
extern "C" __global__ void features(const Tri *tri,const U* cam,const U* atlas,int W,int H,int R,float lx,float lz,int diag,int P,float* base,float* surf){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 V centre=v(lx,diag?diag*.001f:3.61f,lz);
 if(i<P*P){
    float span=diag?4539.f/diag:1.85f;
    int u=int(R*(.5f+((i%P+.5f)/P-.5f)*span/extent(diag)));
    int w=int(R*(.5f+((i/P+.5f)/P-.5f)*span/extent(diag)));
    int j=u+w*R,k=(u+3*w+i)%4;
    U z=atlas[k*R*R+j];
    if(unsigned(z)!=0xffffffffu){
      Tri t=tri[unsigned(z)];V q=uvdir(j,R,diag);
      V x=lamp(lx,lz,k,diag)+q*__uint_as_float(unsigned(z>>32)),n=t.n*(dot(q,t.n)<0?1.f:-1.f);
      float raw=0,lit=0;
      for(int a=0;a<4;a++){
        float r;lit+=.25f*irradiance(x,n,lamp(lx,lz,a,diag),a,atlas,R,diag,r);raw+=r*.25f;
      }
      record(surf+i*16,x,n,t.r,centre-x,lit,raw,0);
    }
 }
 if(i>=W*H)return;
 int b=i/64,p=i%64;
 int u=b%(W/8)*8+p%8,w=b/(W/8)*8+p/8;
 U z=cam[w*W+u];if(unsigned(z)==0xffffffffu)return;
 V q=v((u+.5f-W*.5f)/focal(W,diag),(H*.5f-w-.5f)/focal(W,diag)-(diag?0.f:.038f),-1);
 V x=camera(diag)+q*__uint_as_float(unsigned(z>>32));
 Tri t=tri[unsigned(z)];V n=t.n*(dot(t.n,q)<0?1.f:-1.f);
 float lit=0,un=0,sq=0;
 for(int a=0;a<4;a++){
    float r,g=irradiance(x,n,lamp(lx,lz,a,diag),a,atlas,R,diag,r);
    lit+=g*.25f;un+=r*.25f;sq+=g*g*.25f;
 }
 record(base+16*i,x,n,t.r,centre-x,lit,un,sqrtf(fmaxf(0,sq-lit*lit)));
}
extern "C" __global__ void check(const float* base,const U* atlas,int R,float lx,float lz,int diag,const long long* ids,int count,float* corrected){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=count*64)return;
 const float* a=base+16*(ids[i/64]*64+i%64);
 V x=v(a[0],a[1],a[2])*3.f,n=v(a[3],a[4],a[5]);
 float lit=0;
 for(int k=4;k<20;k++){
    float r;lit+=irradiance(x,n,lamp(lx,lz,k,diag),k,atlas,R,diag,r)*.0625f;
 }
 corrected[i]=lit;
}

// Compiled after solver_raster.cu, so the original geometry helpers are shared.
extern "C" __global__ void depth_extra_v1(const Tri* tri,U* atlas,int R,float lx,float lz,int diag){
    int k=4+int(blockIdx.y), id=int(blockIdx.x);
    Tri t=tri[id];
    V a[3]={t.a,t.a+t.e,t.a+t.f},p[4];
    V o=lamp(lx,lz,k,diag);
    float f=R/(2*extent(diag));
    int n=0;
    #pragma unroll
    for(int i=0;i<3;i++){
        V d=a[i]-o;
        a[i]=v(d.x,d.z,-d.y);
    }
    for(int i=0;i<3;i++){
        V u=a[i],b=a[(i+1)%3];
        bool j=u.z>=.03f,l=b.z>=.03f;
        if(j)p[n++]=u;
        if(j!=l)p[n++]=u+(b-u)*((.03f-u.z)/(b.z-u.z));
    }
    if(n<3)return;
    for(int i=0;i<n;i++){
        V u=p[i];
        p[i]=v(R*.5f+f*u.x/u.z,R*.5f+f*(u.y/u.z),1/u.z);
    }
    U* out=atlas+k*R*R;
    triangle(p[0],p[1],p[2],R,R,id,out);
    if(n==4)triangle(p[0],p[2],p[3],R,R,id,out);
}

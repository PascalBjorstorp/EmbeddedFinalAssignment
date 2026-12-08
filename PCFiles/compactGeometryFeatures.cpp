// CPU reference for the 25-descriptor compact geometry classifier.
// Input: 147 reconstructed 3D points in metres. Not an HLS resource estimate.
#include <algorithm>
#include <array>
#include <cmath>

namespace {
using V=std::array<double,3>;
V sub(const V&a,const V&b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
double dot(const V&a,const V&b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
double norm(const V&a){return std::sqrt(dot(a,a));}
V cross(const V&a,const V&b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
void stats(const double*v,int n,float*out){
 double s=0,sq=0,lo=v[0],hi=v[0];
 for(int i=0;i<n;++i){s+=v[i];sq+=v[i]*v[i];lo=std::min(lo,v[i]);hi=std::max(hi,v[i]);}
 double m=s/n;
 out[0]=m;out[1]=std::sqrt(std::max(0.,sq/n-m*m));out[2]=lo;out[3]=hi;
}
constexpr int W=147,N=16;
const std::array<double,9> kernel=[](){
 std::array<double,9> k{};double sum=0;
 for(int i=-4;i<=4;++i){k[i+4]=std::exp(-.5*i*i);sum+=k[i+4];}
 for(auto&v:k)v/=sum;return k;
}();
}
extern "C" void compact_geometry_25(const double*raw,float*out){
 V smooth[W]{}; double arc[W]{};
 for(int i=0;i<W;++i){
  for(int j=-4;j<=4;++j){
   int k=i+j;if(k<0)k=-1-k;if(k>=W)k=2*W-1-k;
   for(int a=0;a<3;++a)smooth[i][a]+=kernel[j+4]*raw[3*k+a];
  }
  if(i)arc[i]=arc[i-1]+norm(sub(smooth[i],smooth[i-1]));
 }
 const double length=arc[W-1], scale=std::max(length,.015);
 V p[N]{},mean{};int k=0;
 for(int i=0;i<N;++i){
  double q=length*i/(N-1);
  while(k<W-2 && arc[k+1]<=q)++k;
  double den=arc[k+1]-arc[k],f=den>0?std::clamp((q-arc[k])/den,0.,1.):1.;
  for(int a=0;a<3;++a){p[i][a]=smooth[k][a]+f*(smooth[k+1][a]-smooth[k][a]);mean[a]+=p[i][a]/N;}
 }
 for(auto&v:p)for(int a=0;a<3;++a)v[a]=(v[a]-mean[a])/scale;
 out[0]=std::log1p(length*10);V close=sub(p[N-1],p[0]);out[1]=dot(close,close);
 int j=2;double v[N]{};
 for(int lag:{2,4,8}){
  for(int i=0;i<N-lag;++i){V a=sub(p[i+lag],p[i]);v[i]=dot(a,a);}
  stats(v,N-lag,out+j);j+=4;
 }
 for(int lag:{1,2}){
  for(int i=0;i<N-2*lag;++i){
   V a=sub(p[i+lag],p[i]),b=sub(p[i+2*lag],p[i+lag]);
   v[i]=std::clamp(dot(a,b)/std::max(norm(a)*norm(b),1e-8),-1.,1.);
  }
  stats(v,N-2*lag,out+j);j+=4;
 }
 double cov[3][3]{},tr=0,tr2=0;V area{};
 for(int i=0;i<N;++i){
  for(int a=0;a<3;++a)for(int b=0;b<3;++b)cov[a][b]+=p[i][a]*p[i][b]/N;
  V z=cross(p[i],p[(i+1)%N]);for(int a=0;a<3;++a)area[a]+=z[a];
 }
 for(int a=0;a<3;++a){tr+=cov[a][a];for(int b=0;b<3;++b)tr2+=cov[a][b]*cov[a][b];}
 out[22]=tr;out[23]=tr2/std::max(tr*tr,1e-12);out[24]=.5*norm(area);
}

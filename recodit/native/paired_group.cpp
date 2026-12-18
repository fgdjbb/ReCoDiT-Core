// AP under multinomial recording weights, with detections in fixed stable score order.
// All cutoffs belonging to one hit run can use the backwards precision envelope.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <limits>
extern "C" void paired_ap(int n,int groups,int draws,const uint16_t* gid,const int32_t* ng,
 const int32_t* weights,const int32_t* off,const int32_t* hits,const double* recall,double* result) {
 #pragma omp parallel for schedule(static)
 for(int u=0;u<draws;u++) {
  const int32_t* w=weights+u*groups;
  std::vector<int> rank(n),tps;std::vector<double> prec;
  int denom=0,total=0;
  for(int g=0;g<groups;++g)denom+=ng[g]*w[g];
  if(!denom){for(int m=0;m<3;m++)result[3*u+m]=std::numeric_limits<double>::quiet_NaN();continue;}
  for(int j=0;j<n;++j){total+=w[gid[j]];rank[j]=total;}
  double sum=0;
  for(int t=0;t<10;t++){
   tps.clear();prec.clear();int nt=0;
   for(int k=off[t];k<off[t+1];k++){
    int j=hits[k],m=w[gid[j]];if(m==0)continue;
    nt+=m;tps.push_back(nt);prec.push_back(double(nt)/rank[j]);
   }
   for(int j=int(prec.size())-2;j>=0;--j)prec[j]=std::max(prec[j],prec[j+1]);
   double ap=0;size_t j=0;
   for(int l=0;l<=100;l++){while(j<tps.size() && double(tps[j])/denom<recall[l])++j;if(j<tps.size())ap+=prec[j];}
   ap*=100./101.;sum+=ap;
   if(t==0)result[3*u+1]=ap;
   if(t==5)result[3*u+2]=ap;
  }
  result[3*u]=sum/10;
 }
}

#include <random>
#include <algorithm>
#include <numeric>
#include <vector>
#include <cstdint>
#include <cassert>
using namespace std;
extern "C" void pick(int n, const uint32_t *base,const uint32_t *cand,const uint8_t *quota, uint32_t *out){
 mt19937_64 g(0xc139d85);
 for(int i=0;i<n;i++){
  auto m=cand[i]?cand[i]:base[i];
  int a=__builtin_popcount(m),b=quota[i];
  assert(b>0&&b<=a);
  while(a>b){
   unsigned w=m; int r=uniform_int_distribution<int>(0,a-1)(g);
   while(r--) w&=w-1;
   m&=~(w&-w);a--;
  }
  out[i]=m;
 }
}
// Keep shuffled packs intact whenever a compatible pack fits the remaining local slots.
extern "C" int order_packs(int n,const uint8_t *counts,uint32_t *out){
 mt19937 g(0xc139d86);vector<uint32_t> perm(n);iota(perm.begin(),perm.end(),0);
 shuffle(perm.begin(),perm.end(),g);vector<vector<uint32_t>> bins(33);
 for(int j=n-1;j>=0;--j)bins[counts[perm[j]]].push_back(perm[j]);
 vector<bool> used(n);int pos=0,room=32,splits=0;
 for(int j=0;j<n;j++){
  while(used[perm[pos]])++pos;
  int v=perm[pos];
  if(counts[v]>room){
   for(int s=room;s>=1;--s){
    auto& b=bins[s];while(!b.empty()&&used[b.back()])b.pop_back();
    if(!b.empty()){v=b.back();break;}
   }
  }
  assert(!used[v]);used[v]=true;out[j]=v;room-=counts[v];
  if(room<0)++splits;
  if(room<=0)room+=32;
 }
 return splits;
}

// RiT-MTP contributions. Copyright (c) 2026 BaireDon (yunjingyu)
// https://github.com/yunjingyu/RiT-MTP
// SPDX-License-Identifier: MIT
// Full R8 head. GPU selects addresses once, before any proxy logits are computed.
namespace vi {
constexpr int V=248320,G=1024,B=248,D=2048,H=256,W=64,F=512;
struct Index {
 half center[G][D];
 int row[G][B];
 int hot[F];
};
struct Feedback {
 int epoch,n,confirmed[16],recent[F];
 float small,medium;
 float prior[G];
};
struct Stats {
 int probes,groups,narrow,medium,learned,verified,hit,first,vector_first,recalled,recalled_ok;
 int distinct,shifted;
};
static bool common[V];
struct LongProfile {
 char magic[8];
 uint64_t base,observations;
 uint32_t groups,dimensions;
 float small,medium;
 half weight[G][D];
 int frequent[256];
 float mass[G];
};
static LongProfile* active_profile=nullptr;
struct State {
 float score[G],sim[H];
 half history[H][D];
 int label[H],first[H],raw[H],matched[H],n[H],chosen[H][W];
 int pos,epoch,start,active;
 int picked[G],starts[G],cache[F];
 Stats counts;
};
static Feedback *host,*device;
static State *state;
static Index *index_;
static int encode(int token);
static int owner[V],freq_ids[F],used_,age_,count_,kept_,errors_;
static float freq[F],groupmass[G];


#include "online.cuh"
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(std::string("Vocab: ")+cudaGetErrorString(e));}
static void reset(){
 if(count_){
  Stats out{};
  check(cudaMemcpy(&out,&state->counts,sizeof(out),cudaMemcpyDeviceToHost));
  fprintf(stderr,"RIT observed keep=%d correction=%d checked=%d\n",kept_,errors_,kept_+errors_);
  fprintf(stderr,"VINDEX probes=%d groups=%d narrow=%d medium=%d learned=%d verified=%d hit=%d first=%d vector_first=%d recalled=%d recalled_ok=%d distinct=%d shifted=%d\n",
   out.probes,out.groups,out.narrow,out.medium,out.learned,out.verified,out.hit,out.first,out.vector_first,out.recalled,out.recalled_ok,out.distinct,out.shifted);
 }
 check(cudaMemset(state,0,sizeof(State)));
 *host=Feedback{};
 host->epoch=1;
 std::fill_n(host->recent,F,-1);
 std::fill_n(groupmass,G,0.f);
 used_=age_=count_=kept_=errors_=0;
 host->small=host->medium=100.f;
 if(active_profile){
  host->small=active_profile->small;host->medium=active_profile->medium;
  for(int tok:active_profile->frequent)if(tok>=0){
    freq_ids[used_]=tok;freq[used_]=1.f;host->recent[used_++]=encode(tok);
  }
  const float scale=64.f/std::max(1.f,std::accumulate(active_profile->mass,active_profile->mass+G,0.f));
  for(int g=0;g<G;g++){
   groupmass[g]=scale*active_profile->mass[g];host->prior[g]=.008f*log1pf(groupmass[g]);
  }
 }
}
static int encode(int token){return token|(owner[token]<<18);}
static void learn(int tok){
 if(unsigned(tok)>=V)throw std::runtime_error("invalid feedback ID");
 ++count_;
 if((++age_&31)==0){
  for(int i=0;i<used_;i++)freq[i]*=.8f;
  for(int i=0;i<G;i++){groupmass[i]*=.8f;host->prior[i]=.008f*log1pf(groupmass[i]);}
 }
 const int g=owner[tok];
 host->prior[g]=.008f*log1pf(++groupmass[g]);
 if(common[tok])return;
 int i=0;
 while(i<used_&&freq_ids[i]!=tok)++i;
 if(i==used_){
  if(used_==F)i=int(std::min_element(freq,freq+F)-freq);
  else ++used_;
  freq_ids[i]=tok;freq[i]=0;host->recent[i]=encode(tok);
 }
 freq[i]+=1.f;
}
static void feedback(const int* out,int keep,int width,bool own,int anchor,bool initial){
 int k=own?keep-1:0;
 if(k<0||k>15)throw std::runtime_error("unsupported MTP depth");
 host->n=own?k+(keep<width):0;
 kept_+=k;errors_+=own&&keep<width;
 for(int j=0;j<host->n;j++)host->confirmed[j]=owner[j<k?out[j]:anchor];
 if(own||!initial)for(int j=0;j<keep-1;j++)learn(out[j]);
 learn(anchor);
 ++host->epoch;
}
static void init(const void* head,int type,int n,const int* map){
 if(n!=V||(type!=14&&type!=-1)||map)throw std::runtime_error("RM_INDEX requires mtp_head2=1 and a Q6_K or native INT8 head");
 auto h=new Index;
 FILE* f=fopen("full.idx","rb");
 int desc[4];unsigned char sig[(V+1023)/1024][32],test[(V+1023)/1024][32];
 if(!f||fread(desc,4,4,f)!=4||desc[0]!=V||desc[1]!=G||desc[2]!=B||desc[3]!=D||
    fread(sig,1,sizeof(sig),f)!=sizeof(sig)||fread(h,1,sizeof(*h),f)!=sizeof(*h)||fgetc(f)!=EOF)
    throw std::runtime_error("missing/incompatible full.idx");
 fclose(f);
 check(cudaMemcpy2D(test,32,head,1024*(type==-1?2048:1680),32,(V+1023)/1024,cudaMemcpyDeviceToHost));
 if(memcmp(sig,test,sizeof(sig)))throw std::runtime_error("Q6_K signature differs from index");
 std::fill_n(owner,V,-1);std::fill_n(common,V,false);
 for(int g=0;g<G;g++)for(int tok:h->row[g]){
  if(tok==-1)continue;
  if(unsigned(tok)>=V||owner[tok]>=0)throw std::runtime_error("invalid group assignment");
  owner[tok]=g;
 }
 if(std::find(owner,owner+V,-1)!=owner+V)throw std::runtime_error("index incomplete");
 for(int& tok:h->hot){
  if(unsigned(tok)>=V||common[tok])throw std::runtime_error("bad hot list");
  common[tok]=true;tok=encode(tok);
 }
 open_online(h);
 check(cudaMalloc(&index_,sizeof(Index)));check(cudaMalloc(&state,sizeof(State)));
 check(cudaMemcpy(index_,h,sizeof(Index),cudaMemcpyHostToDevice));delete h;
 check(cudaHostAlloc(&host,sizeof(Feedback),cudaHostAllocMapped));
 check(cudaHostGetDevicePointer(&device,host,0));
 reset();
 fprintf(stderr,"VINDEX ready full=%d groups=%d bytes=%zu\n",V,G,sizeof(Index)+sizeof(State));
}
// Graph replay sees only verified targets, up to and including the first rejection.
// All depths of the next chain share one epoch. Invalid speculative suffixes get no label.
__global__ void query(const float* x,const Index* r,State* s,const Feedback* fb){
 int i=blockIdx.x,t=threadIdx.x;
 const bool fresh=s->epoch!=fb->epoch;
 if(i>=G+H){
  if(fresh){int j=(i-G-H)*256+t;s->cache[j]=fb->recent[j];}
  return;
 }
 bool hist=i>=G;
 int j=i-G;
 if(hist){
  int label=s->label[j];
  int depth=(j-s->start)&255;
  if(fresh && depth<min(fb->n,(s->pos-s->start)&255)){
   label=fb->confirmed[depth]+1;
   if(!t){
    s->label[j]=label;
    int g=label-1;
    bool hit=false;
    for(int z=0;z<s->n[j];z++)hit|=s->chosen[j][z]==g;
    atomicAdd(&s->counts.verified,1);atomicAdd(&s->counts.hit,int(hit));
    atomicAdd(&s->counts.first,int(s->first[j]==g));
    atomicAdd(&s->counts.vector_first,int(s->raw[j]==g));
    if(s->matched[j]){
      atomicAdd(&s->counts.recalled,1);
      atomicAdd(&s->counts.recalled_ok,int(s->first[j]==g));
    }
   }
  }
  if(!label){if(!t)s->sim[j]=-2.f;return;}
 }
 float a=0,b=0;
 const half* w=hist?s->history[j]:r->center[i];
 #pragma unroll
 for(int k=t;k<D;k+=256){
  float v=x[k];a=fmaf(v,__half2float(w[k]),a);b=fmaf(v,v,b);
 }
 __shared__ float red[16];
 a=warp_sum(a);b=warp_sum(b);
 if(!(t&31)){red[t/32]=a;red[t/32+8]=b;}
 __syncthreads();
 if(t<32){
  a=warp_sum(t<8?red[t]:0.f);
  b=warp_sum(t<8?red[t+8]:0.f);
  if(!t){
   float score=a*rsqrtf(b+1.e-20f);
   if(hist)s->sim[j]=score;else s->score[i]=score;
  }
 }
}

__global__ void select_start(const float* x,State* s,const Feedback* fb,Window* batch){
 using Pair=cub::KeyValuePair<int,float>;
 using Max=cub::BlockReduce<Pair,256>;
 using Sort=cub::BlockRadixSort<float,256,4,int>;
 __shared__ union {typename Max::TempStorage mx;typename Sort::TempStorage sort;} work;
 __shared__ int choice,raw,agree,slot,learned,span;
 __shared__ float best,inv;
 const int i=threadIdx.x;
 Pair win=Max(work.mx).Reduce(Pair(i,s->sim[i]),cub::ArgMax());
 if(!i){
  best=win.value;choice=s->label[win.key]-1;agree=0;
  slot=s->pos&255;
  learned=best>=.72f&&choice>=0;
 }
 __syncthreads();
 if(learned && s->sim[i]>=fmaxf(.72f,best-.04f) && s->label[i]==choice+1)atomicAdd(&agree,1);
 float values[4];int ids[4];
 Pair base(-1,-INFINITY);
 #pragma unroll
 for(int k=0;k<4;k++){
  int g=i+256*k;
  float value=s->score[g];
  if(value>base.value)base=Pair(g,value);
  values[k]=value+fb->prior[g]+(learned&&choice==g?4.f:0.f);ids[k]=g;
  s->picked[g]=0;
 }
 Pair vec=Max(work.mx).Reduce(base,cub::ArgMax());
 if(!i)raw=vec.key;
 __syncthreads();
 Sort(work.sort).SortDescendingBlockedToStriped(values,ids);
 if(!i){
  span=learned&&agree>=2&&best>=.94f?4:learned&&agree>=2&&best>=.84f?16:W;
  // Decide once before addressing the 2-bit rows. A conflicting recent
  // memory cannot certify a narrower list than its own local evidence.
  int g=ids[0];
  if(g==raw){
   const float peak=s->score[g];
   if(peak>=fb->small)span=4;
   else if(peak>=fb->medium)span=min(span,16);
  }
  if(!s->starts[g]++)s->counts.distinct++;
  s->counts.probes++;s->counts.groups+=span;s->counts.learned+=learned;
  s->counts.narrow+=span==4;s->counts.medium+=span==16;s->counts.shifted+=raw!=g;
  s->n[slot]=span;s->first[slot]=g;s->raw[slot]=raw;s->matched[slot]=learned;
  s->active=span;s->label[slot]=0;
  if(s->epoch!=fb->epoch){s->epoch=fb->epoch;s->start=slot;}
  ++s->pos;
 }
 __syncthreads();
 if(i<span){int g=ids[0];s->chosen[slot][i]=g;s->picked[g]=1;}
 const int depth=(slot-s->start)&255;
 if(depth<8){
   if(i<16)batch->top[depth][i]=ids[0];
   if(i==0){
     batch->epoch[depth]=s->epoch;
     batch->raw[depth]=raw;
     batch->peak[depth]=s->score[raw];
   }
 }
 float len=0.f;
 #pragma unroll
 for(int k=i;k<D;k+=256)len=fmaf(x[k],x[k],len);
 __shared__ float norms[8];
 len=warp_sum(len);
 if(!(i&31))norms[i/32]=len;
 __syncthreads();
 if(i<32){
  len=warp_sum(i<8?norms[i]:0.f);
  if(!i)inv=rsqrtf(len+1.e-20f);
 }
 __syncthreads();
 #pragma unroll
 for(int k=i;k<D;k+=256){
  float value=x[k]*inv;
  s->history[slot][k]=__float2half(value);
  if(depth<8)batch->x[depth][k]=value;
 }
}
// 64 rows per CTA. Four CTAs per selected list, plus two disjoint sets of
// common and session-specific candidates. Row IDs stay global for exact scoring.
__device__ __forceinline__ int lookup(const State* s,const Index* r,int address){
 int group=address>>8,offset=address&255;
 if(group<s->active){
  int g=s->chosen[(s->pos-1)&255][group];
  return offset<B?r->row[g][offset]:-1;
 }
 int j=address-(s->active<<8);
 int v=j<F?r->hot[j]:s->cache[j-F];
 return v<0||s->picked[v>>18]?-1:v&262143;
}
} // namespace vi

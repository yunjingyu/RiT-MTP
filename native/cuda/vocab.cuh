// Full R8 head. GPU selects addresses once, before any proxy logits are computed.
namespace vi {
constexpr int V=248320,G=1024,B=248,D=2048,H=256,W=64,F=512;
struct Index {
 half center[G][D];
 int row[G][B];
 int hot[F];
};
struct State;
struct Window;
struct Feedback {
 State* memory;
 Window* target;
 int epoch,n,anchor,accepted,confirmed[16],recent[F];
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
// One tile per query CTA. The existing selector reduces the tile winners.
constexpr int Lanes=256,Tiles=256,Pairs=Lanes*Tiles,Words=D/32;
struct PairTile {
 unsigned sign[Words][Lanes];
 int positive[Lanes],negative[Lanes];
};
struct Contrast {
 int size,cursor;
 PairTile tile[Tiles];
};
// Compiled at EOS. A raw winner indexes just its own learned competitors.
constexpr int MaxFits=Pairs/2;
struct alignas(16) Axis {
 int a,b,miss,hit;
 signed char q[D];
};
struct Ranked {
 int start[V+1];
 // Sorted compact destination ids: avoid probing one 2064-byte row per id.
 int target[MaxFits];
 // One reference for each end of a verified error. Values below Pairs
 // support keeping the current token, the other half support changing it.
 int offsets[V+1],cases[2*Pairs];
 Axis rows[MaxFits];
};
#include "route_types.cuh"
#include "success.cuh"
struct State {
 // Keep frozen per-answer priors on the device. The two cache CTAs
 // refresh the short label header for the following selector.
 Feedback view;
 RouteCache memo;
 PolicyRow route;
 // Epoch tags avoid reinitializing the proxy table between proposals.
 uint2 finalist[V];
 float proxy_score[(W+4)*256];
 int raw_id;
 unsigned long long picked_key,mag_key;
 float inv_abs;
 int alternatives;
 float2 adjusted[64]; // sign and magnitude logits for confidence normalization
 int begin,end,direct,choice;
 float best,chance,mx,total;
 unsigned best_pair[Tiles];
 int positive,negative,match;
 float affinity,proxy;
 float score[G],sim[H];
 half history[H][D];
 int label[H],first[H],raw[H],matched[H],n[H],chosen[H][W];
 int pos,epoch,start,active;
 int picked[G],starts[G],cache[F];
 Stats counts;
};
static Feedback *host,*device;
static State *state;
static State *slot_state;
static Window *slot_window;
// The shared graph runs on the drafter stream, one sequence at a time.
// query publishes the slot pointers for the later kernels of this step.
static __device__ State* run_state[8];
static __device__ Window* run_window[8];
static Index *index_;
static int encode(int token);
static int owner[V],freq_ids[F],used_,age_,count_,kept_,errors_;
static float freq[F],groupmass[G];


#include "online.cuh"
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(std::string("Vocab: ")+cudaGetErrorString(e));}
static void reset(){
 if(count_){
  Stats out{};
  check(cudaMemcpy(&out,&slot_state->counts,sizeof(out),cudaMemcpyDeviceToHost));
  fprintf(stderr,"RIT observed keep=%d correction=%d checked=%d\n",kept_,errors_,kept_+errors_);
  fprintf(stderr,"VINDEX probes=%d groups=%d narrow=%d medium=%d learned=%d verified=%d hit=%d first=%d vector_first=%d recalled=%d recalled_ok=%d distinct=%d shifted=%d\n",
   out.probes,out.groups,out.narrow,out.medium,out.learned,out.verified,out.hit,out.first,out.vector_first,out.recalled,out.recalled_ok,out.distinct,out.shifted);
 }
 check(cudaMemset(slot_state,0,sizeof(State)));
 *host=Feedback{};
 host->memory=slot_state;
 host->target=slot_window;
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
 check(cudaMemcpy(&slot_state->view,host,sizeof(Feedback),cudaMemcpyHostToDevice));
}
static int encode(int token){return token|(owner[token]<<18);}
static void remember(int tok){
 if(unsigned(tok)>=V)throw std::runtime_error("invalid feedback ID");
 ++count_;
 if(common[tok])return;
 // Per-slot context cache. Only the recent IDs move. Priors and scores
 // are the EOS snapshot for this entire answer.
 int i=0;
 while(i<used_ && freq_ids[i]!=tok)++i;
 if(i==used_){
  if(i==F)i=(age_++)%F;else ++used_;
  freq_ids[i]=tok;host->recent[i]=encode(tok);
 }
}
static void feedback(const int* out,int keep,int width,bool own,int anchor,bool initial){
 // keep includes committed lookup rows. Label only the neural prefix,
 // but still learn every real token below for the recent vocabulary.
 int k=own?std::min(keep,width)-1:0;
 if(k<0||k>15)throw std::runtime_error("unsupported MTP depth");
 host->anchor=anchor;host->accepted=k;
 host->n=own?k+(keep<width):0;
 kept_+=k;errors_+=own&&keep<width;
 for(int j=0;j<host->n;j++)host->confirmed[j]=owner[j<k?out[j]:anchor];
 if(own||!initial)for(int j=0;j<keep-1;j++)remember(out[j]);
 remember(anchor);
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
 slot_state=state;slot_window=window_gpu;
 reset();
 fprintf(stderr,"VINDEX ready full=%d groups=%d bytes=%zu\n",V,G,sizeof(Index)+sizeof(State));
}
// Graph replay sees only verified targets, up to and including the first rejection.
// All depths of the next chain share one epoch. Invalid speculative suffixes get no label.
__global__ void query(const float* x,const Index* r,State* s,const Feedback* fb,const Contrast* pairs){
 int i=blockIdx.x,t=threadIdx.x;
 fb+=blockIdx.y; x+=blockIdx.y*D;
 if(!s)s=fb->memory;
 if(!i&&!t){run_state[blockIdx.y]=s;run_window[blockIdx.y]=fb->target;}
 // Every CTA reads contiguous bit planes. Unused tiles never read signatures.
 // Distance then global row id, preserving the original tie break.
 if(i>=G+H+2){
  const int page=i-(G+H+2),id=page*Lanes+t;
  if(!pairs||page*Lanes>=pairs->size)return;
  __shared__ unsigned bits[Words],winner;
  if(!t)winner=0xffffffffu;
  #pragma unroll
  for(int k=t;k<D;k+=Lanes){
   unsigned word=__ballot_sync(0xffffffffu,x[k]>0.f);
   if(!(t&31))bits[k>>5]=word;
  }
  __syncthreads();
  const PairTile& bank=pairs->tile[page];
  if(id<pairs->size && bank.positive[t]>=0){
   unsigned dist=0;
   #pragma unroll 4
   for(int k=0;k<Words;k+=4){
    #pragma unroll
    for(int w=0;w<4;w++)dist+=__popc(bits[k+w]^bank.sign[k+w][t]);
    if(dist>=D/8)break;
   }
   if(dist<D/8)atomicMin(&winner,dist*Pairs+unsigned(id));
  }
  __syncthreads();
  if(!t)s->best_pair[page]=winner;
  return;
 }
 const bool fresh=s->epoch!=fb->epoch;
 if(i>=G+H){
  if(fresh){
   int j=(i-G-H)*256+t;
   s->cache[j]=fb->recent[j];
   if(j<16)s->view.confirmed[j]=fb->confirmed[j];
   if(j==0){
    s->view.epoch=fb->epoch;s->view.n=fb->n;
    s->view.anchor=fb->anchor;s->view.accepted=fb->accepted;
   }
  }
  return;
 }
 // Every center CTA tests the same immutable entry before fetching weights.
 // Feedback upload above, history and contrast pages must still run on a hit.
 if(i<G && cached_route(x,s->memo,fresh?fb->anchor:s->memo.next,s->pos,i==0)>=0)return;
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

__global__ void select_start(const float* x,State* s,const Feedback* fb,Window* batch,const Contrast* pairs,const RouteBook* model){
 x+=blockIdx.y*D;
 s=run_state[blockIdx.y];batch=run_window[blockIdx.y];fb=&s->view;
 using Pair=cub::KeyValuePair<int,float>;
 using Max=cub::BlockReduce<Pair,256>;
 using Sort=cub::BlockRadixSort<float,256,4,int>;
 __shared__ union {typename Max::TempStorage mx;typename Sort::TempStorage sort;} work;
 __shared__ int choice,raw,agree,slot,learned,span;
 __shared__ float best,inv;
 const int i=threadIdx.x;
 auto& memo=s->memo;
 const int ref=memo.source;
 const bool reuse=ref>=0;
 const bool fresh=s->epoch!=fb->epoch;
 const int current=fresh?fb->anchor:memo.next;
 const uint4 fingerprint=context_stamp(x);
 int selected=-1,band=0;
 float runner=0.f;
 // The history ring is private to this slot. Only previous committed rows
 // become cache entries, and a subsequent error invalidates the matching tag.
 if(!i){
  slot=s->pos&(H-1);
  if(fresh){
   int n=min(fb->n,(s->pos-s->start)&255);
   for(int z=0;z<n;z++){
    int q=(s->start+z)&255,token=memo.anchor[q];
    auto& e=memo.ways[cache_set(token)];
    if(z<fb->accepted){
      memo.winner[q]=fb->confirmed[z];
      e={token,s->pos-((s->pos-q)&255)+1,memo.signs[q]};
      ++memo.stats.admitted;
    }else if(e.stamp && e.tag==token && distance_bits(memo.signs[q],e.sign)<=24){
      e.stamp=0;++memo.stats.revoked;
    }
   }
  }
 }
 #pragma unroll
 for(int k=0;k<4;k++)s->picked[i+256*k]=0;
 __syncthreads();
 if(reuse){
  // Move the confirmed group to the front. Replace it at its previous
  // position with the previous leader, preserving uniqueness.
  if(i<W){
   int g=s->chosen[ref][i],hit=memo.winner[ref];
   selected=i==0?hit:g==hit?s->chosen[ref][0]:g;
  }
  if(!i){
   ++memo.stats.sort_skipped;
   raw=selected;band=memo.band[ref];span=s->n[ref];learned=1;
  }
 }else{
  Pair win=Max(work.mx).Reduce(Pair(i,s->sim[i]),cub::ArgMax());
  if(!i){
   best=win.value;choice=s->label[win.key]-1;agree=0;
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
  }
  Pair vec=Max(work.mx).Reduce(base,cub::ArgMax());
  if(!i)raw=vec.key;
  __syncthreads();
  Sort(work.sort).SortDescendingBlockedToStriped(values,ids);
  selected=ids[0];
  runner=__shfl_sync(0xffffffffu,values[0],1);
  __syncthreads();
  if(!i){
   span=learned&&agree>=2&&best>=.94f?4:learned&&agree>=2&&best>=.84f?16:W;
   if(selected==raw){
    const float peak=s->score[selected];
    if(peak>=fb->small)span=4;
    else if(peak>=fb->medium)span=min(span,16);
   }
   const float gap=values[0]-runner;
   band=learned?(agree>=2&&best>=.94f?11:agree>=2&&best>=.84f?10:9):
      selected!=raw?8:(gap>=.15f?3:gap>=.06f?2:gap>=.02f?1:0)+(s->score[selected]>=.50f?4:0);
  }
 }
 if(!i){
  int g=selected;
  memo.anchor[slot]=current; memo.signs[slot]=fingerprint; memo.band[slot]=band;
  const PolicyRow rule=model->policy[band][g];
  s->route=rule;
  if(rule.width)span=rule.width;
  const int dep=fresh?0:((slot-s->start)&255);
  if(dep<8){
    auto& sample=batch->routing[dep];
    sample.reused=reuse;sample.band=band;sample.width=span;sample.bucket=rule.bucket;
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
 if(i<W)s->chosen[slot][i]=selected;
 if(i<span)s->picked[selected]=1;
 const int depth=(slot-s->start)&255;
 if(depth<8){
   if(i<W)batch->routing[depth].groups[i]=(unsigned short)selected;
   if(i<16)batch->top[depth][i]=selected;
   if(i==0){
     batch->epoch[depth]=s->epoch;
     batch->raw[depth]=raw;
     batch->peak[depth]=reuse?-INFINITY:s->score[raw];
   }
 }
 __shared__ unsigned nearest;
 if(!i)nearest=0xffffffffu;
 float len=0.f;
 #pragma unroll
 for(int k=i;k<D;k+=256)len=fmaf(x[k],x[k],len);
 __shared__ float norms[8];
 len=warp_sum(len);
 if(!(i&31))norms[i/32]=len;
 __syncthreads();
 if(pairs && i*Lanes<pairs->size && s->best_pair[i]!=0xffffffffu)
  atomicMin(&nearest,s->best_pair[i]);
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
 if(!i){
  int id=nearest==0xffffffffu?-1:int(nearest%Pairs);
  s->match=id;
  s->positive=id<0?-1:pairs->tile[id/Lanes].positive[id%Lanes];
  s->negative=id<0?-1:pairs->tile[id/Lanes].negative[id%Lanes];
  s->affinity=id<0?0.f:1.f-float(nearest/Pairs)*(8.f/D);
  s->proxy=-INFINITY;
 }
}
// Conditional correction at publication. All existing consumers (GPU
// chain_compute, wave and single-request submit) share this probability.
__device__ __forceinline__ float joint_confidence(State* state,Window* w,int depth,int token,float raw,const RouteBook* table){
 state->memo.next=token;
 const auto row=state->route;
 float corrected=raw;
 // Match chain_acc and the original online learner: never demote a
 // near-certain draft into the trainable regime. A missing group is not
 // necessarily a missing token (hot/recent rows also participate).
 if(row.width && raw<.99f){
   float residual=table->calibration[row.bucket][route_bin(raw)];
   float risk=raw*float(row.removed)*(1.f/65535.f);
   corrected=fminf(.989999f,fmaxf(0.f,raw+4.f*raw*(1.f-raw)*(residual-risk)));
 }
 if(depth<8){
   w->routing[depth].probability=raw;
   w->routing[depth].adjusted=corrected;
 }
 return corrected;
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

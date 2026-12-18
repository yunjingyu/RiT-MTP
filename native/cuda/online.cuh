// Per-engine, single MTP slot. The graph writes only one speculative window
// into mapped memory. The CPU consumes it after verification, before reuse.
static bool shared_sessions;
static Contrast contrast;
static Contrast *contrast_device;
static int revised,improved,trained,revoked;
static bool replaced[Pairs],dirty[Tiles],from_disk[Pairs];
static int reused_pairs,reused_hits;
struct Window {
 RankedRoute routing[8];
 // Same ordering as the immutable GPU rank table during this answer.
 float2 extra[8][MaxFits];
 int correction[8],original[8],count[8],ids[8][64],used_fit[8],weighted[8];
 float logits[8][64],maximum[8];
 float x[8][D];
 int epoch[8],token[8],raw[8],top[8][16];
 float peak[8];
};
static Window *window_host,*window_gpu;
static int drafted_count;
struct Saved {
 LongProfile profile;
 float freq[V];
 double trials[2],misses[2];
};
static Saved *saved;
static LongProfile *prior;
static int pending,merged,invalid;
static uint64_t index_hash;
static void check(cudaError_t e);
#include "route_fit.cuh"
static Ranked *rank_device,*rank_cpu;
using AxisKey=std::pair<int,int>;
static std::map<AxisKey,Axis> axes;
static std::map<AxisKey,int> first_error;
struct RankAudit {
 unsigned omitted,scored,omit_ok,omit_lost,omit_third,large,large_ok,shortfall,plastic,attained,unreachable,first;
};
static RankAudit audit;
static unsigned expanded,expanded_hit,expanded_loss,expanded_third;
static unsigned changed_winner,good_change,lost_change,fit_trials;
static unsigned fit_steps,fit_right,raw_misses,rank_size;
static uint64_t weight_hash(const Axis* values,unsigned n){
 uint64_t h=14695981039346656037ull;
 for(unsigned i=0;i<n;i++){
  const auto& r=values[i];
  for(int v:{r.a,r.b,r.miss,r.hit})h=(h^unsigned(v))*1099511628211ull;
  for(int j=0;j<D;j+=8){
   uint64_t v;memcpy(&v,r.q+j,8);h=(h^v)*1099511628211ull;
  }
 }
 return h;
}
struct FitHeader {
 char magic[8];uint64_t base,observations,hash;unsigned count,dim;
};
static bool write_axes(FILE* f){
 FitHeader h{};memcpy(h.magic,"RITAXIS1",8);
 h.base=index_hash;h.observations=saved->profile.observations;
 h.count=rank_size;h.dim=D;h.hash=weight_hash(rank_cpu->rows,rank_size);
 return fwrite(&h,sizeof(h),1,f)==1&&fwrite(rank_cpu->rows,sizeof(Axis),rank_size,f)==rank_size;
}
static bool read_axes(FILE* f){
 FitHeader h{};
 auto n=fread(&h,1,sizeof(h),f);
 if(!n&&feof(f)&&!ferror(f))return true;
 if(n!=sizeof(h)||memcmp(h.magic,"RITAXIS1",8)||h.base!=index_hash||
    h.observations!=saved->profile.observations||h.count>MaxFits||h.dim!=D)return false;
 if(fread(rank_cpu->rows,sizeof(Axis),h.count,f)!=h.count || fgetc(f)!=EOF||ferror(f)||
    h.hash!=weight_hash(rank_cpu->rows,h.count))return false;
 for(unsigned i=0;i<h.count;i++){
  const auto& r=rank_cpu->rows[i];
  if(unsigned(r.a)>=V||unsigned(r.b)>=V||r.a==r.b||r.miss<2||r.hit<0||
     r.miss>100000000||r.hit>100000000||!axes.emplace(AxisKey{r.a,r.b},r).second)return false;
 }
 return true;
}
static void compile_axes(){
 // Build the two-sided index at checkpoint boundaries. Keep one copy of
 // each signed context in the existing bank. Skip revoked and invalid pairs.
 auto* off=rank_cpu->offsets;
 std::fill_n(off,V+1,0);
 auto visit=[](int id,auto emit){
  const auto& t=contrast.tile[id/Lanes];
  const int from=t.negative[id%Lanes],to=t.positive[id%Lanes];
  if(unsigned(from)>=V || unsigned(to)>=V || from==to)return;
  emit(from,Pairs+id);
  emit(to,id);
 };
 for(int id=0;id<contrast.size;id++)
  visit(id,[&](int a,int){++off[a];});
 for(int a=1;a<=V;a++)off[a]+=off[a-1];
 for(int id=contrast.size-1;id>=0;--id)
  visit(id,[&](int a,int ref){rank_cpu->cases[--off[a]]=ref;});
 rank_size=0;
 int next=0;
 for(const auto& item:axes){
  const auto& r=item.second;
  while(next<=r.a)rank_cpu->start[next++]=int(rank_size);
  rank_cpu->target[rank_size]=r.b;
  rank_cpu->rows[rank_size++]=r;
 }
 std::fill(rank_cpu->start+next,rank_cpu->start+V+1,int(rank_size));
 check(cudaMemcpy(rank_device,rank_cpu,offsetof(Ranked,rows)+rank_size*sizeof(Axis),cudaMemcpyHostToDevice));
}
static unsigned direct_loss,third_loss,penalties,missing_penalty,below_margin;
static void train_axis(Axis& r,const float* x,float gap,bool wrong,bool rejected=false){
 // Residual binary logistic regression. The exact head supplies the prior
 // log odds of B vs A. Signed features and integer weights match the GPU.
 int dot=0;
 for(int k=0;k<D;k++)dot+=x[k]>0.f?r.q[k]:-int(r.q[k]);
 const float logit=float(dot)/(16.f*D)-gap;
 const float p=1.f/(1.f+expf(-logit));
 const float eta=2.f/sqrtf(1.f+float(r.miss+r.hit)/16.f);
 int step=int(roundf(16.f*eta*(float(wrong)-p)));
 if(rejected){
  // The verifier ruled B out whether the correct answer was A or C.
  // Project away any remaining positive margin on this direction.
  // An update of -1 in every signed coordinate changes the logit by -1/16.
  const int remove=std::max(1,int(ceilf((logit+.25f)*16.f)));
  step=std::min(step,-remove);
  ++penalties;
 }
 // A fixed-size logistic update often leaves a verified error losing by
 // several logits. Project this training example to a positive margin,
 // accounting for saturating int8 weights. Never extrapolate past 127/16.
 if(wrong && logit<0.f){
  ++audit.shortfall;
  if(gap<127.f/16.f){
   int need=int(ceilf(std::min(gap+.25f,127.f/16.f)*float(16*D)))-dot;
   const int amount=(need+D-1)/D;
   if(amount>step){step=amount;++audit.plastic;}
  }else ++audit.unreachable;
 }
 if(wrong)r.miss=std::min(r.miss+1,100000000);
 else r.hit=std::min(r.hit+1,100000000);
 if(!step)return;
 int after=0;
 for(int k=0;k<D;k++){
  int v=int(r.q[k])+(x[k]>0.f?step:-step);
  r.q[k]=static_cast<signed char>(std::max(-127,std::min(127,v)));
  after+=x[k]>0.f?r.q[k]:-int(r.q[k]);
 }
 if(wrong && logit<0.f && gap<127.f/16.f){
  // A saturated coordinate cannot take its share. Use the smallest
  // remaining common increment which crosses the observed gap.
  if(float(after)<=gap*float(16*D)){
   int lo=1,hi=254;
   while(lo<hi){
    int mid=(lo+hi)/2,s=0;
    for(int k=0;k<D;++k)s+=std::min(127,(x[k]>0.f?int(r.q[k]):-int(r.q[k]))+mid);
    if(float(s)>gap*float(16*D))hi=mid;else lo=mid+1;
   }
   after=0;
   for(int k=0;k<D;++k){
    int sign=x[k]>0.f?1:-1,v=std::min(127,sign*int(r.q[k])+lo);
    r.q[k]=static_cast<signed char>(sign*v);after+=v;
   }
  }
  audit.attained+=float(after)>gap*float(16*D);
 }
 if(rejected){
  below_margin+=float(after)/(16.f*D)<=gap;
 }
 ++fit_steps;fit_right+=!wrong&&!rejected;
}
static void fit_observation(const Window& w,int j,int target,int prediction){
 int a=w.original[j];
 if(shared_sessions||unsigned(a)>=V||w.count[j]<1||w.count[j]>64)return;
 const int lo=rank_cpu->start[a],hi=rank_cpu->start[a+1];
 auto score=[&](int id,float& gap)->int{
  for(int i=0;i<w.count[j];++i)if(w.ids[j][i]==id){
   gap=w.maximum[j]-w.logits[j][i];return 1;
  }
  auto it=std::lower_bound(rank_cpu->target+lo,rank_cpu->target+hi,id);
  int p=it==rank_cpu->target+hi||*it!=id?-1:int(it-rank_cpu->target);
  if(p<0||p>=int(rank_size))return 0;
  gap=w.maximum[j]-w.extra[j][p].x;
  return 2;
 };
 float gap=0.f,pred_gap=0.f;
 int path=a==target?0:score(target,gap);
 int chosen=w.weighted[j]?score(prediction,pred_gap):0;
 if(a!=target && axes.count({a,target})){
  if(path!=1)++audit.omitted;
  if(path==2)++audit.scored;
  if(path==1 && gap>=2.f){++audit.large;audit.large_ok+=prediction==target;}
 }
 fit_trials+=hi>lo;
 if(w.weighted[j]){
  if(chosen==2){
   audit.omit_ok+=prediction==target;audit.omit_lost+=target==a;
   audit.omit_third+=target!=a&&target!=prediction;
  }
  if(pred_gap>=2.f){
   ++expanded;expanded_hit+=target==prediction;expanded_loss+=target==a;
   expanded_third+=target!=a&&target!=prediction;
  }
  ++changed_winner;good_change+=target==prediction;lost_change+=a==target;
 }
 const float* x=w.x[j];
 const bool rejected=w.weighted[j] && target!=prediction;
 if(rejected){
  direct_loss+=a==target;
  third_loss+=a!=target;
  // Use the raw head winner as the index. Never invent a B -> C
  // observation: B came from our override, not the unmodified head.
  auto bad=axes.find({a,prediction});
  if(bad==axes.end()||!chosen)++missing_penalty;
  else {train_axis(bad->second,x,pred_gap,false,true);}
 }
 if(a==target){
  // Train against every competing exact candidate, not just the runner-up.
  for(int i=0;i<w.count[j];i++){
   int b=w.ids[j][i];
   float gap=w.maximum[j]-w.logits[j][i];
   if(a==b||gap>8.f||(rejected&&b==prediction))continue;
   auto f=axes.find({a,b});
   if(f!=axes.end())train_axis(f->second,x,gap,false);
  }
  return;
 }
 ++raw_misses;
 AxisKey key{a,target};
 auto f=axes.find(key);
 if(f==axes.end()){
  auto it=first_error.find(key);
  if(it==first_error.end())return;
  const int id=it->second;const auto& t=contrast.tile[id/Lanes];int lane=id%Lanes;
  if(t.negative[lane]!=a||t.positive[lane]!=target)return;
  // Only repeated errors earn a dense classifier. The first signed example
  // supplies a unit prior. Retire the least-supported model when at capacity.
  if(axes.size()==MaxFits){
   auto victim=std::min_element(axes.begin(),axes.end(),[](const auto& l,const auto& r){return l.second.miss<r.second.miss;});
   axes.erase(victim);
  }
  f=axes.try_emplace(key).first;
  auto& r=f->second;r.a=a;r.b=target;r.hit=0;r.miss=1;
  for(int k=0;k<D;k++)r.q[k]=(t.sign[k/32][lane]>>(k%32))&1u?16:-16;
 }
 if(path)train_axis(f->second,x,gap,true);
 else {
  // New axis after dispatch: no measured logit yet. Update its sign
  // prototype, not a fabricated eight-logit target.
  ++audit.first;
  auto& r=f->second;
  for(int k=0;k<D;++k)r.q[k]=static_cast<signed char>(std::clamp(int(r.q[k])+(x[k]>0.f?16:-16),-127,127));
  ++r.miss;++fit_steps;
 }

}

// long.bin keeps the exact legacy prefix. Save the used transposed pages and
// their ring cursor in the same atomic rename, never in the immutable seed.
struct PairHeader {
 char magic[8];
 uint64_t base,observations,checksum;
 unsigned size,cursor,lanes,words;
};
static int pages(){return (contrast.size+Lanes-1)/Lanes;}
static uint64_t pair_hash(){
 uint64_t h=14695981039346656037ull;
 auto fold=[&](unsigned v){h=(h^v)*1099511628211ull;};
 fold(contrast.size);fold(contrast.cursor);
 for(int p=0;p<pages();p++){
  const auto& t=contrast.tile[p];
  for(const auto& plane:t.sign)for(unsigned x:plane)fold(x);
  for(int x:t.positive)fold(x);
  for(int x:t.negative)fold(x);
 }
 return h;
}
static bool save_pairs(FILE* f){
 PairHeader h{};
 memcpy(h.magic,"RITPAIR1",8);
 h.base=index_hash;h.observations=saved->profile.observations;
 h.size=contrast.size;h.cursor=contrast.cursor;h.lanes=Lanes;h.words=Words;
 h.checksum=pair_hash();
 return fwrite(&h,sizeof(h),1,f)==1 &&
        fwrite(contrast.tile,sizeof(PairTile),pages(),f)==size_t(pages())&&write_axes(f);
}
static bool load_pairs(FILE* f){
 PairHeader h{};
 size_t got=fread(&h,1,sizeof(h),f);
 if(!got && feof(f) && !ferror(f))return true; // pre-extension profile
 if(got!=sizeof(h)||memcmp(h.magic,"RITPAIR1",8)||h.base!=index_hash||
    h.observations!=saved->profile.observations||h.lanes!=Lanes||h.words!=Words||
    h.size>Pairs||h.cursor>=Pairs||(h.size<Pairs&&h.cursor!=h.size))return false;
 contrast.size=int(h.size);contrast.cursor=int(h.cursor);
 if(fread(contrast.tile,sizeof(PairTile),pages(),f)!=size_t(pages())||
    h.checksum!=pair_hash()||!read_axes(f))return false;
 for(int id=0;id<contrast.size;id++){
  const auto& t=contrast.tile[id/Lanes];
  int a=t.positive[id%Lanes],b=t.negative[id%Lanes];
  if((a!=-1&&unsigned(a)>=V)||unsigned(b)>=V||a==b)return false;
  from_disk[id]=a>=0;
  if(a>=0)first_error[{b,a}]=id;
 }
 return true;
}
static void upload_pairs(){
 check(cudaMemcpy(contrast_device,&contrast,2*sizeof(int),cudaMemcpyHostToDevice));
 for(int i=0;i<pages();){
  if(!dirty[i]){++i;continue;}
  int begin=i;
  while(i<pages()&&dirty[i])dirty[i++]=false;
  check(cudaMemcpy(contrast_device->tile+begin,contrast.tile+begin,
   size_t(i-begin)*sizeof(PairTile),cudaMemcpyHostToDevice));
 }
}
static bool frozen=false;
static unsigned held_count=0;
static FILE* vectors=nullptr;
static FILE* choices=nullptr;
static void open_online(Index* h) {
 const char* mode=std::getenv("RIT_EVAL_ONLY");
 frozen=mode && std::string(mode)=="1";
 if(frozen){
  fprintf(stderr,"RiT eval read-only\n");
  if(const char* path=std::getenv("RIT_EVAL_VECTORS")){
   vectors=fopen(path,"wb");
   choices=fopen((std::string(path)+".choices").c_str(),"wb");
   if(!choices)throw std::runtime_error("choice open");
   if(!vectors)throw std::runtime_error("cannot open evaluation trace");
  }
 }
 axes.clear();first_error.clear();
 rank_cpu=new Ranked;
 check(cudaMalloc(&rank_device,sizeof(Ranked)));
 memset(&contrast,0,sizeof(contrast));
 std::fill_n(from_disk,Pairs,false);
 std::fill_n(dirty,Tiles,false);
 check(cudaMalloc(&contrast_device,sizeof(Contrast)));
 check(cudaMemset(contrast_device,0,sizeof(Contrast)));
 auto p=new Saved;
 memset(p,0,sizeof(*p));
 saved=p;
 prior=new LongProfile;
 memset(prior,0,sizeof(*prior));
 auto &seed=*prior;
 memcpy(seed.magic,"RITLONG1",8); seed.groups=G;seed.dimensions=D;
 seed.small=seed.medium=100.f;
 std::fill_n(seed.frequent,256,-1);
 memcpy(seed.weight,h->center,sizeof(seed.weight));
 FILE *f=fopen("full.idx","rb");
 if(!f)throw std::runtime_error("missing full.idx");
 index_hash=14695981039346656037ull;
 unsigned char buf[16384];size_t n;
 while((n=fread(buf,1,sizeof(buf),f)))for(size_t i=0;i<n;i++)index_hash=(index_hash^buf[i])*1099511628211ull;
 fclose(f);seed.base=index_hash;
 start_routes(index_hash);
 auto load=[](const char* file,void* ptr,size_t bytes){
  FILE *in=fopen(file,"rb");
  if(!in){if(errno==ENOENT)return false;throw std::runtime_error("RiT profile read failed");}
  bool good=fread(ptr,1,bytes,in)==bytes &&
      (ptr==saved ? load_pairs(in) : (fgetc(in)==EOF&&!ferror(in)));
  fclose(in);
  if(!good)throw std::runtime_error("RiT profile length, identity or checksum mismatch");
  return true;
 };
 auto validate=[](const LongProfile& q){
  if(memcmp(q.magic,"RITLONG1",8)||q.base!=index_hash||q.groups!=G||q.dimensions!=D||
     !std::isfinite(q.small)||!std::isfinite(q.medium))throw std::runtime_error("RiT profile index mismatch");
  for(int tok:q.frequent)if(tok!=-1&&(unsigned(tok)>=V||common[tok]))throw std::runtime_error("invalid frequent token");
  for(int g=0;g<G;g++){
   if(!std::isfinite(q.mass[g])||q.mass[g]<0)throw std::runtime_error("invalid mass");
   for(auto z:q.weight[g])if(!std::isfinite(__half2float(z)))throw std::runtime_error("invalid vector");
  }
 };
 load("seed.bin",&seed,sizeof(seed));
 validate(seed);
 if(!load("long.bin",p,sizeof(*p))){
  memcpy(&p->profile,&seed,sizeof(seed));
  for(int t:seed.frequent)if(t>=0)p->freq[t]=1.f;
 } else {
  validate(p->profile);
  for(float x:p->freq)if(!std::isfinite(x)||x<0)throw std::runtime_error("invalid RiT frequencies");
  for(int i=0;i<2;i++)if(!(p->trials[i]>=p->misses[i]&&p->misses[i]>=0&&std::isfinite(p->trials[i])))
      throw std::runtime_error("invalid RiT calibration");
 }
 compile_axes();
 fprintf(stderr,"RiT axes loaded=%u hash=%016llx\n",rank_size,(unsigned long long)weight_hash(rank_cpu->rows,rank_size));
 std::fill_n(dirty,pages(),true);
 upload_pairs();
 fprintf(stderr,"RiT pairs loaded=%d cursor=%d hash=%016llx\n",contrast.size,contrast.cursor,(unsigned long long)pair_hash());
 active_profile=&p->profile;
 memcpy(h->center,active_profile->weight,sizeof(h->center));
 check(cudaHostAlloc(&window_host,sizeof(Window),cudaHostAllocMapped));
 check(cudaHostGetDevicePointer(&window_gpu,window_host,0));
 memset(window_host,0,sizeof(Window));
 fprintf(stderr,"RIT online loaded=%llu initial=%llu\n",(unsigned long long)active_profile->observations,(unsigned long long)seed.observations);
}
// Merge a run of near-identical examples for the same target; keep its first
// direction as an anchor. Only the fitted projection, not examples, persists.
struct Cluster {float anchor[D],mean[D];int n;};
static Cluster clusters[G];
static float changes[G][D];
static bool touched[G];
static float dot(const float* a,const float* b){
 float v=0;for(int i=0;i<D;i++)v+=a[i]*b[i];return v;
}
// Retain only the verified prefix and its first rejection. The pinned
// window is reused by the very next graph. Never keep pointers into it.
struct Verified {
 RankedRoute route;
 int target,proposal,correction,original,count,raw,weighted,used_fit;
 int top[16],ids[64];
 float peak,maximum,logits[64],x[D];
 size_t extra;
};
static std::deque<Verified> delayed;
static std::vector<float2> delayed_gaps;
static void observe(int n,int keep,const int* targets,const int* proposals){
 if(!saved||n<1||keep<1)return;
 Window& w=*window_host;
 if(frozen && choices){
  for(int j=0;j<n;j++){
   int m=w.count[j];
   if(j>=drafted_count||j>=8||w.epoch[j]!=host->epoch||w.token[j]!=proposals[j]||m<1||m>64)
     throw std::runtime_error("unaligned choices");
   auto emit=[](const void* p,size_t n){if(fwrite(p,1,n,choices)!=n)throw std::runtime_error("choice write");};
   int meta[]={w.epoch[j],j,w.original[j],w.token[j],w.correction[j],m};
   emit(meta,sizeof(meta));emit(&w.maximum[j],sizeof(float));
   emit(w.ids[j],m*sizeof(int));emit(w.logits[j],m*sizeof(float));emit(w.x[j],D*sizeof(float));
  }
 }
 for(int j=0;j<std::min(n,keep);j++){
  int tok=targets[j];
  if(j>=drafted_count||j>=8||w.epoch[j]!=host->epoch||w.token[j]!=proposals[j]||
    (j<keep-1&&tok!=proposals[j])||unsigned(tok)>=V||unsigned(w.raw[j])>=G){
    if(invalid<10)fprintf(stderr,"RiT invalid depth %d of %d epoch %d/%d token %d/%d target %d kept %d raw %d\n",j,drafted_count,w.epoch[j],host->epoch,w.token[j],proposals[j],tok,keep,w.raw[j]);
    ++invalid;break;
  }
  const float* x=w.x[j];
  if(frozen){
   ++held_count;
   if(vectors){
    int a=w.original[j],lo=rank_cpu->start[a],hi=rank_cpu->start[a+1];
    int meta[]={w.epoch[j],j,a,tok,proposals[j],w.correction[j],lo,hi,w.count[j]};
    auto emit=[](const void* p,size_t n){if(fwrite(p,1,n,vectors)!=n)throw std::runtime_error("RiT trace write");};
    emit(meta,sizeof(meta));emit(&w.maximum[j],sizeof(float));emit(x,sizeof(float)*D);
    for(int p=lo;p<hi;++p){
     int b=rank_cpu->target[p],i=0;
     while(i<w.count[j]&&w.ids[j][i]!=b)++i;
     const bool listed=i<w.count[j];
     float fields[]={listed?w.logits[j][i]:w.extra[j][p].x,listed?1.f:0.f};
     emit(fields,sizeof(fields));
    }
   }
   continue;
  }
  int a=w.original[j],m=w.count[j];
  if(unsigned(a)>=V||m<1||m>64){++invalid;continue;}
  auto& v=delayed.emplace_back();
  v.route=w.routing[j];v.target=tok;v.proposal=proposals[j];v.correction=w.correction[j];
  v.original=a;v.count=m;v.raw=w.raw[j];v.weighted=w.weighted[j];v.used_fit=w.used_fit[j];
  v.maximum=w.maximum[j];v.peak=w.peak[j];
  memcpy(v.top,w.top[j],sizeof(v.top));memcpy(v.ids,w.ids[j],sizeof(int)*m);
  memcpy(v.logits,w.logits[j],sizeof(float)*m);memcpy(v.x,x,sizeof(v.x));
  v.extra=delayed_gaps.size();
  if(!shared_sessions && (tok!=a||v.weighted)){
   const int lo=rank_cpu->start[a],hi=rank_cpu->start[a+1];
   delayed_gaps.insert(delayed_gaps.end(),w.extra[j]+lo,w.extra[j]+hi);
  }
 }
 drafted_count=0;
}
static void fit_pending(){
 if(delayed.empty())return;
 // Replay in original commit order. GPU-visible rows stay immutable up to EOS.
 static Window w{};
 constexpr int j=0;
 for(const auto& v:delayed){
  int tok=v.target,proposals[1]={v.proposal};
  w.routing[0]=v.route;w.correction[0]=v.correction;w.original[0]=v.original;
  w.count[0]=v.count;w.raw[0]=v.raw;w.weighted[0]=v.weighted;w.used_fit[0]=v.used_fit;
  w.maximum[0]=v.maximum;w.peak[0]=v.peak;
  memcpy(w.top[0],v.top,sizeof(v.top));memcpy(w.ids[0],v.ids,sizeof(int)*v.count);
  memcpy(w.logits[0],v.logits,sizeof(float)*v.count);memcpy(w.x[0],v.x,sizeof(v.x));
  if(!shared_sessions && (tok!=v.original||v.weighted)){
   int lo=rank_cpu->start[v.original],hi=rank_cpu->start[v.original+1];
   if(hi>lo)memcpy(w.extra[0]+lo,delayed_gaps.data()+v.extra,sizeof(float2)*(hi-lo));
  }
  const float* x=w.x[0];
  float norm=dot(x,x);
  if(!(norm>.98f&&norm<1.02f)){++invalid;continue;}
  observe_route(w.routing[j],owner[tok],tok==proposals[j]);
  fit_observation(w,j,tok,proposals[j]);
  // Only the first rejected proposal has a valid counterexample. A bad
  // correction retires its support instead of training the inverse error.
  // Never label an unverified suffix or a prompt-lookup continuation.
  if(w.correction[j]>=0){
   ++revised;
   if(w.correction[j]<Pairs && from_disk[w.correction[j]] && !replaced[w.correction[j]]){
    ++reused_pairs;
    if(tok==proposals[j])++reused_hits;
   }
   if(tok==proposals[j])++improved;
   else {
    int id=w.correction[j];
    if(id<contrast.size && !replaced[id] && contrast.tile[id/Lanes].positive[id%Lanes]==proposals[j]){
     auto it=first_error.find({contrast.tile[id/Lanes].negative[id%Lanes],proposals[j]});
     if(it!=first_error.end() && it->second==id)first_error.erase(it);
     contrast.tile[id/Lanes].positive[id%Lanes]=-1;dirty[id/Lanes]=true;from_disk[id]=false;++revoked;
    }
   }
  }
  // Keep A -> C even if a recalled example or a learned override chose B.
  // A correct recalled proposal already has its own support in the ring.
  if(!shared_sessions && tok!=w.original[j] && (w.correction[j]<0 || tok!=proposals[j])){
   int id=contrast.cursor;
   contrast.cursor=(id+1)%Pairs;
   contrast.size=std::min(contrast.size+1,Pairs);
   replaced[id]=true;dirty[id/Lanes]=true;from_disk[id]=false;
   const int old_target=contrast.tile[id/Lanes].positive[id%Lanes];
   contrast.tile[id/Lanes].positive[id%Lanes]=tok;
   if(contrast.size==Pairs){
    auto it=first_error.find({contrast.tile[id/Lanes].negative[id%Lanes],old_target});
    if(it!=first_error.end()&&it->second==id)first_error.erase(it);
   }
   contrast.tile[id/Lanes].negative[id%Lanes]=w.original[j];
   first_error[{w.original[j],tok}]=id;
   for(int k=0;k<Words;k++){
    unsigned bits=0;
    for(int b=0;b<32;b++)bits|=unsigned(x[32*k+b]>0.f)<<b;
    contrast.tile[id/Lanes].sign[k][id%Lanes]=bits;
   }
   ++trained;
  }
  int g=owner[tok], rival=w.routing[j].reused?g:w.raw[j];
  auto& c=clusters[g];
  bool same=c.n && dot(c.mean,x)>=.80f && dot(c.anchor,x)>=.50f;
  if(same){
   float len=0;
   for(int k=0;k<D;k++){float v=c.mean[k]*c.n+x[k];c.mean[k]=v;len+=v*v;}
   float scale=1.f/sqrtf(len);
   for(auto& v:c.mean)v*=scale;
   ++merged;
  }else{
   memcpy(c.anchor,x,sizeof(c.anchor));memcpy(c.mean,x,sizeof(c.mean));c.n=0;
  }
  ++c.n;
  // Bounded online ranking correction. Repetitions have diminishing influence.
  float rate=(rival==g?.001f:.014f)/sqrtf(float(c.n));
  for(int k=0;k<D;k++)changes[g][k]+=rate*c.mean[k];
  touched[g]=true;
  if(rival!=g){
    for(int k=0;k<D;k++)changes[rival][k]-=.5f*rate*c.mean[k];
    touched[rival]=true;
  }
  if(!w.routing[j].reused && w.top[j][0]==rival){
   for(int i=0;i<2;i++){
    float threshold=i?active_profile->medium:active_profile->small;
    if(w.peak[j]<(threshold==100.f?(i?.50f:.75f):threshold))continue;
    int k=i?16:4;
    saved->trials[i]+=1;
    if(std::find(w.top[j],w.top[j]+k,g)==w.top[j]+k)saved->misses[i]+=1;
   }
  }
  ++pending;
  if(!common[tok])saved->freq[tok]+=1.f;
  active_profile->mass[g]+=1.f;
 }
 delayed.clear();delayed_gaps.clear();
}
static void flush_online(){
 const auto start_fit=std::chrono::steady_clock::now();
 fit_pending();
 if(frozen){
  if(invalid)throw std::runtime_error("Invalid RiT evaluation feedback");
  if(held_count){
   if(choices && fflush(choices))throw std::runtime_error("choice flush");
   if(vectors && fflush(vectors))throw std::runtime_error("RiT trace flush");
   fprintf(stderr,"RiT eval verified=%u\n",held_count);
  }
  held_count=0;
  return;
 }
 if(!saved||(!pending&&!invalid))return;
 auto start=start_fit;
 auto& p=*active_profile;
 if(pending){
  if(!shared_sessions){
   compile_axes();
   fprintf(stderr,"RiT axes rows=%u trials=%u flips=%u saved=%u lost=%u updates=%u correct_updates=%u misses=%u\n",rank_size,fit_trials,changed_winner,good_change,lost_change,fit_steps,fit_right,raw_misses);
   fprintf(stderr,"RiT retrain raw_correct=%u third=%u penalized=%u below=%u absent=%u\n",direct_loss,third_loss,penalties,below_margin,missing_penalty);
   fprintf(stderr,"RiT expanded choices=%u saved=%u lost=%u third=%u\n",expanded,expanded_hit,expanded_loss,expanded_third);
   fprintf(stderr,"RiT rank omitted=%u scored=%u omit_ok=%u omit_lost=%u omit_third=%u large=%u large_ok=%u shortfall=%u projected=%u attained=%u unreachable=%u first=%u\n",
    audit.omitted,audit.scored,audit.omit_ok,audit.omit_lost,audit.omit_third,audit.large,audit.large_ok,audit.shortfall,audit.plastic,audit.attained,audit.unreachable,audit.first);
   audit={};
   expanded=expanded_hit=expanded_loss=expanded_third=0;
   direct_loss=third_loss=penalties=below_margin=missing_penalty=0;
   changed_winner=good_change=lost_change=fit_trials=fit_steps=fit_right=raw_misses=0;
  }
  if(trained||revoked)upload_pairs();
  if(!shared_sessions)fprintf(stderr,"RiT contrast verified=%d accepted=%d added=%d revoked=%d\n",revised,improved,trained,revoked);
  if(!shared_sessions)fprintf(stderr,"RiT disk verified=%d accepted=%d size=%d\n",reused_pairs,reused_hits,contrast.size);
  reused_pairs=reused_hits=0;
  std::fill_n(replaced,Pairs,false);
  revised=improved=trained=revoked=0;
  publish_routes();
  p.observations+=pending;
  float decay=exp2f(-float(pending)/32768.f);
  float delta[D];
  for(int g=0;g<G;g++){
   p.mass[g]*=decay;
   if(!touched[g])continue;
   float len=0;
   for(int k=0;k<D;k++){
    float d=__half2float(p.weight[g][k])-__half2float(prior->weight[g][k]);
    delta[k]=decay*d+changes[g][k];len+=delta[k]*delta[k];
   }
   const float factor=.25f/sqrtf(std::max(.0625f,len));
   for(int k=0;k<D;k++)p.weight[g][k]=__float2half(__half2float(prior->weight[g][k])+factor*delta[k]);
   std::fill_n(changes[g],D,0.f);
   clusters[g].n=0;touched[g]=false;
  }
  static int ranked[V];
  int used=0;
  for(int i=0;i<V;i++)if(saved->freq[i]>0){
   saved->freq[i]*=decay;
   if(saved->freq[i]<.001f)saved->freq[i]=0;
   else ranked[used++]=i;
  }
  int top=std::min(used,256);
  std::partial_sort(ranked,ranked+top,ranked+used,[](int a,int b){
   return saved->freq[a]==saved->freq[b]?a<b:saved->freq[a]>saved->freq[b];
  });
  std::fill_n(p.frequent,256,-1);
  std::copy_n(ranked,top,p.frequent);
  for(int i=0;i<2;i++){
   float& t=i?p.medium:p.small;
   if(saved->trials[i]<100)continue;
   double miss=saved->misses[i]/saved->trials[i],limit=i?.05:.025;
   if(t==100.f){if(miss<limit*.5)t=i?.50f:.75f;}
   else if(miss>limit)t=std::min(100.f,t+.04f);
   else if(miss<limit*.5)t=std::max(.1f,t-.01f);
   saved->trials[i]=saved->misses[i]=0;
  }
  check(cudaMemcpy(index_->center,p.weight,sizeof(p.weight),cudaMemcpyHostToDevice));
  FILE* f=fopen("long.next","wb");
  bool ok=f&&fwrite(saved,1,sizeof(*saved),f)==sizeof(*saved)&&save_pairs(f);
  if(f&&fclose(f)!=0)ok=false;
  std::error_code ec;
  if(ok)std::filesystem::rename("long.next","long.bin",ec);
  if(!ok||ec)fprintf(stderr,"RIT ERROR failed to replace long.bin %d\n",ec.value());
  else fprintf(stderr,"RIT saved total=%llu verified=%d merged=%d invalid=%d elapsed_ms=%.3f\n",
   (unsigned long long)p.observations,pending,merged,invalid,
   std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
 }else fprintf(stderr,"RIT no verified samples, invalid=%d\n",invalid);
 pending=merged=invalid=0;
}

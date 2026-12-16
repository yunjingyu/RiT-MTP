// RiT-MTP contributions. Copyright (c) 2026 BaireDon (yunjingyu)
// https://github.com/yunjingyu/RiT-MTP
// SPDX-License-Identifier: MIT
// Per-engine, single MTP slot. The graph writes only one speculative window
// into mapped memory. The CPU consumes it after verification, before reuse.
struct Window {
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
static void open_online(Index* h) {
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
 auto load=[](const char* file,void* ptr,size_t bytes){
  FILE *in=fopen(file,"rb");
  if(!in){if(errno==ENOENT)return false;throw std::runtime_error("RiT profile read failed");}
  bool good=fread(ptr,1,bytes,in)==bytes && fgetc(in)==EOF;
  fclose(in);
  if(!good)throw std::runtime_error("RiT profile size mismatch");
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
static void observe(int n,int keep,const int* targets,const int* proposals){
 if(!saved||n<1||keep<1)return;
 Window& w=*window_host;
 for(int j=0;j<std::min(n,keep);j++){
  int tok=targets[j];
  if(j>=drafted_count||j>=8||w.epoch[j]!=host->epoch||w.token[j]!=proposals[j]||
    (j<keep-1&&tok!=proposals[j])||unsigned(tok)>=V||unsigned(w.raw[j])>=G){
    ++invalid;break;
  }
  const float* x=w.x[j];
  float norm=dot(x,x);
  if(!(norm>.98f&&norm<1.02f)){++invalid;continue;}
  int g=owner[tok], rival=w.raw[j];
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
  if(w.top[j][0]==rival){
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
 drafted_count=0;
}
static void flush_online(){
 if(!saved||(!pending&&!invalid))return;
 auto start=std::chrono::steady_clock::now();
 auto& p=*active_profile;
 if(pending){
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
  bool ok=f&&fwrite(saved,1,sizeof(*saved),f)==sizeof(*saved);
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

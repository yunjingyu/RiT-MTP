// SPDX-License-Identifier: LicenseRef-RiT-MTP-Noncommercial-1.0
// BaireDon. Only committed neural prefixes train the router.
// The graph reads an immutable, packed table for the entire turn.
static RouteHistory routes;
static RouteBook book,*gpu_book;
struct RouteReport {
 int count[Widths],inside[Widths],accepted[Widths],cdf[Widths];
 int cells[Widths][Widths+1],changed,cached,cache_hit,cache_ok;
};
static RouteReport report;
static unsigned rsum(const RankHistory& r){
 unsigned n=0;for(auto k:r.bins)n+=k;return n;
}
static void fit_routes(){
 for(int b=0;b<Bands;b++){
  uint64_t all[Widths+1]={},total=0;
  for(auto& h:routes.group[b])for(int i=0;i<=Widths;i++){
   all[i]+=h.bins[i];total+=h.bins[i];
  }
  for(int g=0;g<G;g++){
   auto& h=routes.group[b][g];
   auto& row=book.policy[b][g];
   const unsigned n=rsum(h);
   // Shrink sparse per-group estimates toward other routes with the same
   // memory support and score separation. Keep out-of-list errors distinct.
   const double weight=16.0/double(total+1);
   double first=(h.bins[0]+weight*all[0])/(n+16.);
   row.bucket=(unsigned char)std::min(7,int(first*8.));
   row.width=0;row.removed=0;
   if(total<16)continue;
   const double reach=n-h.bins[Widths]+weight*(total-all[Widths]);
   if(reach<1.)continue;
   double captured=0;
   for(int i=0;i<Widths;i++){
    captured+=h.bins[i]+weight*all[i];
    // Charge only the incremental misses vs the 64-group search. One
    // pseudo-miss protects small samples, especially 1/2/4-group routes.
    double extra=(reach-captured+16./(total+1.))/(reach+16./(total+1.));
    if(extra<=(i<=2?.025:.05)||i==Widths-1){
      row.width=(unsigned char)(1<<i);
      row.removed=(unsigned short)(65535.*std::clamp((reach-captured)/(n+16.),0.,1.));
      break;
    }
   }
  }
 }
 // Learn residual token accuracy conditional on the first group's hit
 // probability, holding the original confidence bin fixed.
 for(int t=0;t<ConfBins;t++){
  double n=0,k=0;
  for(int b=0;b<ConfBins;b++){auto r=routes.outcome[b][t];n+=r.n;k+=r.ok;}
  double prior=(k+1)/(n+2);
  for(int b=0;b<ConfBins;b++){
   auto r=routes.outcome[b][t];
   book.calibration[b][t]=float((r.ok-r.n*prior)/(r.n+32.));
  }
 }
 check(cudaMemcpy(gpu_book,&book,sizeof(book),cudaMemcpyHostToDevice));
}
static constexpr uint64_t route_version=0x5249545749440001ull;
static void start_routes(uint64_t identity){
 routes={};routes.identity=identity;routes.version=route_version;
 FILE* f=fopen("widths.bin","rb");
 if(f){
  bool ok=fread(&routes,1,sizeof(routes),f)==sizeof(routes)&&fgetc(f)==EOF&&!ferror(f);
  fclose(f);
  if(!ok||routes.version!=route_version||routes.identity!=identity)
   throw std::runtime_error("RiT width profile incompatible");
  for(auto& a:routes.outcome)for(auto r:a)if(r.ok>r.n)throw std::runtime_error("RiT width histogram corrupt");
 }else if(errno!=ENOENT)throw std::runtime_error("RiT width read failed");
 check(cudaMalloc(&gpu_book,sizeof(book)));
 fit_routes();
 fprintf(stderr,"RIT widths loaded=%llu\n",(unsigned long long)routes.seen);
}
static void observe_route(const RankedRoute& r,int correct,bool accepted){
 if(unsigned(r.band)>=Bands||unsigned(r.bucket)>=ConfBins||r.width<1||r.width>W||
   (r.width&(r.width-1))||r.groups[0]>=G||!std::isfinite(r.probability)||!std::isfinite(r.adjusted))
     throw std::runtime_error("unpaired RiT width sample");
 int rank=1;
 while(rank<=W&&r.groups[rank-1]!=correct)++rank;
 int i=0,j=0;
 while((1<<i)<rank)++i;
 while((1<<j)<r.width)++j;
 if(r.reused){
  ++report.cached;report.cache_hit+=rank<=r.width;report.cache_ok+=accepted;
 }
 // Replayed order is not a new observation of the full vector ranking.
 if(!r.reused){
 auto& h=routes.group[r.band][r.groups[0]];
 if(rsum(h)>=65536)for(auto& x:h.bins)x/=2;
 ++h.bins[i];
 }
 ++routes.seen;
 auto& t=routes.outcome[r.bucket][route_bin(r.probability)];
 if(t.n>=65536){t.n/=2;t.ok/=2;}
 ++t.n;t.ok+=accepted;
 ++report.count[j];report.inside[j]+=rank<=r.width;report.accepted[j]+=accepted;
 ++report.cells[j][i];report.changed+=r.adjusted!=r.probability;
 for(int z=i;z<Widths;z++)++report.cdf[z];
}
static void publish_routes(){
 RecallStats rs{};
 check(cudaMemcpy(&rs,&slot_state->memo.stats,sizeof(rs),cudaMemcpyDeviceToHost));
 if(rs.sort_skipped!=rs.skipped || rs.skipped>rs.probed || rs.probed>rs.queries)
    throw std::runtime_error("RiT cache counter mismatch");
 fprintf(stderr,"RCACHE queries=%d probed=%d skipped=%d sort_skipped=%d admitted=%d revoked=%d verified=%d hit=%d ok=%d\n",
  rs.queries,rs.probed,rs.skipped,rs.sort_skipped,rs.admitted,rs.revoked,report.cached,report.cache_hit,report.cache_ok);
 for(int i=0;i<Widths;i++){
  fprintf(stderr,"WIDTH w=%d tested=%d hit=%d ok=%d shadow=%d bins=",1<<i,
          report.count[i],report.inside[i],report.accepted[i],report.cdf[i]);
  for(int k=0;k<=Widths;k++)fprintf(stderr,"%s%d",k?",":"",report.cells[i][k]);
  fprintf(stderr,"\n");
 }
 fprintf(stderr,"WIDTH changed=%d seen=%llu\n",report.changed,(unsigned long long)routes.seen);
 report={};
 fit_routes();
 FILE* f=fopen("widths.next","wb");
 if(!f)throw std::runtime_error("RiT width write failed");
 bool ok=fwrite(&routes,1,sizeof(routes),f)==sizeof(routes);
 if(fclose(f)!=0||!ok)throw std::runtime_error("RiT width flush failed");
 std::filesystem::rename("widths.next","widths.bin");
}

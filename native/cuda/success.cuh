// Per-sequence RiT routing cache. The probe never consumes tentative labels.
// Both lookup and publication run in existing graph nodes.
constexpr int CacheSets=2048;
struct Recall {
 int tag,stamp;
 uint4 sign;
};
struct RecallStats {
 int queries,probed,skipped,sort_skipped,admitted,revoked;
};
struct RouteCache {
 Recall ways[CacheSets];
 int anchor[H],band[H],winner[H],next;
 uint4 signs[H];
 int source;
 RecallStats stats;
};
__device__ __forceinline__ unsigned cache_set(int token){
 return (unsigned(token)*2654435761u)>>(32-11);
}
// Four 32-element stripes of the current, pre-head hidden vector.
// Same instructions in each warp, no block ballot or inter-CTA waits.
__device__ __forceinline__ uint4 context_stamp(const float* x){
 int q=threadIdx.x&31;
 return make_uint4(__ballot_sync(0xffffffffu,x[q]>0.f),
                   __ballot_sync(0xffffffffu,x[512+q]>0.f),
                   __ballot_sync(0xffffffffu,x[1024+q]>0.f),
                   __ballot_sync(0xffffffffu,x[1536+q]>0.f));
}
__device__ __forceinline__ int distance_bits(uint4 a,uint4 b){
 return __popc(a.x^b.x)+__popc(a.y^b.y)+__popc(a.z^b.z)+__popc(a.w^b.w);
}
__device__ __forceinline__ int cached_route(const float* x,RouteCache& c,int anchor,int cursor,bool count){
 const auto& e=c.ways[cache_set(anchor)];
 int match=-1;
 bool valid=e.stamp>0 && cursor-e.stamp<H-1 && anchor==e.tag;
 if(valid){
    int dist=distance_bits(context_stamp(x),e.sign);
    if(dist<=24)match=(e.stamp-1)&(H-1);
 }
 if(count && threadIdx.x==0){
   ++c.stats.queries;c.stats.probed+=valid;
   c.stats.skipped+=match>=0;c.source=match;
 }
 return match;
}

// SPDX-License-Identifier: LicenseRef-RiT-MTP-Noncommercial-1.0
#include <deque>
#include <filesystem>
#include <algorithm>
#include <numeric>
#include <chrono>
#include "rit_mtp/confidence.hpp"
#include <cerrno>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cstring>
#include "pack.cuh"
// RiT indexed draft head. BaireDon (yunjingyu).
#include "rit_mtp/head.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <map>
#include <vector>
#include <cstdint>

namespace rit_mtp {
namespace {
#include "rit_planes.cuh"
#include "vocab.cuh"
static bool armed=false,first_chain=true;
#include "slot_vocab.cuh"
extern "C" void rm_arm(int slots){
    armed=true;
    // Offline batches under one owner only. The feedback/window bank stays
    // per slot; publish the shared optimizer only when all slots are idle.
    const char* offline=std::getenv("RIT_OFFLINE_TRAIN");
    const bool joint=slots>1 && slots<=8 && offline && std::string(offline)=="1";
    vi::shared_sessions=slots>1 && !joint;

    vi::start_slots(slots);
    if(joint)fprintf(stderr,"RiT offline train slots=%d shared optimizer\n",slots);
}
extern "C" void rm_select(int slot){if(armed && vi::state)vi::activate(slot);}

extern "C" void rm_after(int n){ if(armed)vi::drafted_count=n; }
extern "C" void rm_confirm(const int* out,const int*,int keep,int width,bool own,int anchor){
 if(!armed||!vi::state)return;
 vi::feedback(out,keep,width,own,anchor,first_chain);first_chain=false;
}
extern "C" void rm_observe(int n,int keep,const int* out,const int* drafts){
 if(armed&&vi::state)vi::observe(n,keep,out,drafts);
}
extern "C" void rm_finish(){
 if(armed&&vi::state){vi::flush_online();if(!vi::banks)vi::drafted_count=0;}
}
extern "C" void rm_reset(){
 if(!armed||!vi::state)return;
 if(!vi::banks)rm_finish();vi::reset();vi::drafted_count=0;first_chain=true;
}
extern "C" void rm_end(){rm_finish();if(vi::vectors){fclose(vi::vectors);vi::vectors=nullptr;}vi::stop_slots();if(vi::gpu_book){vi::check(cudaFree(vi::gpu_book));vi::gpu_book=nullptr;}armed=false;}
__device__ __forceinline__ unsigned long long rank_key(float score, unsigned id){
    const unsigned u=__float_as_uint(score);
    const unsigned v=(u&0x80000000u)?~u:u^0x80000000u;
    return (static_cast<unsigned long long>(v)<<32)|(~id);
}
#include "rit_screen.cuh"
// A token absent from the proxy finalists can still have a trained A->B row.
// Revisit only that contiguous slice. Grid-stride keeps graph shape invariant
// across EOS updates. One warp scores the exact row and the signed residual.
__global__ void rank_missing(const uint8_t* head,bool i8,const float* x,const vi::Ranked* index){
    auto* st=vi::run_state[blockIdx.y];
    auto* win=vi::run_window[blockIdx.y];
    const int begin=st->begin,end=st->end,depth=(st->pos-1-st->start)&255;
    const int lane=threadIdx.x&31;
    x+=blockIdx.y*vi::D;
    for(int p=begin+blockIdx.x*8+(threadIdx.x>>5);p<end;p+=gridDim.x*8){
        const int b=index->target[p];
        if(st->finalist[b].x==unsigned(st->pos))continue;
        const auto& r=index->rows[p];
        int dot=0;
        float exact=0.f,weighted=0.f;
        #pragma unroll 4
        for(int k=lane;k<vi::D;k+=32){
            float z=x[k];
            exact=fmaf(h2_read(head,b,k,i8),z,exact);
            weighted=fmaf(z,float(r.q[k]),weighted);
            dot+=z>0.f?int(r.q[k]):-int(r.q[k]);
        }
        weighted=warp_sum(weighted);
        exact=warp_sum(exact);
        dot=__reduce_add_sync(0xffffffffu,dot);
        if(!lane){
            float gain=float(dot)*(1.f/(16.f*vi::D));
            if(depth<8)win->extra[depth][p]=make_float2(exact,gain);
            const float score=exact+fmaxf(gain,0.f);
            if(st->direct<0 && exact+fmaxf(0.f,weighted*st->inv_abs)>=st->best-127.f/16.f)
                atomicMax(&st->mag_key,rank_key(exact+fmaxf(0.f,weighted*st->inv_abs),unsigned(b)));
            if(score>=st->best && st->direct<0)
                atomicMax(&st->picked_key,rank_key(score,unsigned(b)));
        }
    }
}
__global__ void rank_publish(int* token,float* prob,const vi::Index* vocab,
                             const float* input,const vi::Ranked* index,const vi::Contrast* bank,const vi::RouteBook* table){
    auto* st=vi::run_state[blockIdx.x];
    auto* win=vi::run_window[blockIdx.x];
    const int depth=(st->pos-1-st->start)&255;
    const auto base=rank_key(st->best,unsigned(st->choice));
    const auto normal=st->picked_key>base?st->picked_key:base;
    const int proposal=int(~unsigned(st->mag_key));
    bool corroborated=false;
    // Magnitude may rescue an unchanged raw draft. It must not overwrite
    // a direct match or compete against an established signed correction.
    // Compare evidence for A -> B with evidence that A itself was correct
    // (any C -> A) in ONE reduction. Equal similarity keeps A.
    if(bank && st->direct<0 && st->mag_key && proposal!=st->raw_id &&
       int(~unsigned(normal))==st->raw_id){
        const int first=index->offsets[st->raw_id],last=index->offsets[st->raw_id+1];
        if(first<last){
            __shared__ unsigned long long nearest;
            __shared__ float lut[vi::D/4][16];
            const float* x=input+blockIdx.x*vi::D;
            if(!threadIdx.x)nearest=0;
            for(int i=threadIdx.x;i<vi::D*4;i+=blockDim.x){
                const int g=i>>4,mask=i&15;
                const float4 t=reinterpret_cast<const float4*>(x)[g];
                lut[g][mask]=((mask&1?t.x:-t.x)+(mask&2?t.y:-t.y))
                            +((mask&4?t.z:-t.z)+(mask&8?t.w:-t.w));
            }
            __syncthreads();
            unsigned long long best=0;
            for(int i=first+threadIdx.x;i<last;i+=blockDim.x){
                const int ref=index->cases[i];
                const int r=ref%vi::Pairs;
                const auto& t=bank->tile[r/vi::Lanes];
                float dot=0.f;
                #pragma unroll 1
                for(int w=0;w<vi::Words;++w){
                    const unsigned bits=t.sign[w][r%vi::Lanes];
                    #pragma unroll
                    for(int j=0;j<8;++j)dot+=lut[8*w+j][(bits>>(4*j))&15];
                }
                const auto k=rank_key(dot,unsigned(ref));
                if(k>best)best=k;
            }
            if(best)atomicMax(&nearest,best);
            __syncthreads();
            const int ref=int(~unsigned(nearest));
            if(ref>=vi::Pairs){
                const int r=ref-vi::Pairs;
                corroborated=bank->tile[r/vi::Lanes].positive[r%vi::Lanes]==proposal;
            }
        }
    }
    const auto key=corroborated?st->mag_key:normal;
    int id=st->choice;
    float confidence=st->chance;
    if(key!=base || corroborated){
        id=int(~unsigned(key));
        const unsigned v=unsigned(key>>32);
        const float exact=__uint_as_float((v&0x80000000u)?v^0x80000000u:~v);
        const auto entry=st->finalist[id];
        __shared__ float prior;
        if(!threadIdx.x)prior=entry.x==unsigned(st->pos)?__uint_as_float(entry.y):-INFINITY;
        __syncthreads();
        if(entry.x!=unsigned(st->pos)){
            for(int i=threadIdx.x;i<(st->active+4)*256;i+=blockDim.x){
                if(vi::lookup(st,vocab,i)==id)prior=st->proxy_score[i];
            }
        }
        __syncthreads();
        if(threadIdx.x)return;
        const float mx=fmaxf(st->mx,exact);
        float z=st->total*__expf(st->mx-mx);
        // Switch the whole finalist distribution when switching the winner.
        if(corroborated){
            for(int i=0;i<st->alternatives;i++){
                const auto pair=st->adjusted[i];
                if(pair.x!=pair.y)z+=__expf(pair.y-mx)-__expf(pair.x-mx);
            }
        }
        z-=__expf(prior-mx);
        const float top=__expf(exact-mx);
        confidence=rit_mtp::cost_fit::adjust(top/fmaxf(top,z+top),st->active);
        if(depth<8)win->weighted[depth]=1;
    }
    if(threadIdx.x)return;
    if(depth<8)win->token[depth]=id;
    prob[blockIdx.x]=vi::joint_confidence(st,win,depth,id,confidence,table);
    token[blockIdx.x]=id;
}

}  // namespace

size_t q4_head2_bytes(int64_t rows) {return size_t(rows)*64*(sizeof(uint2)+sizeof(half2));}
size_t q4_head2_scratch_bytes(int64_t) {return vi::lane_parts*(sizeof(float2)+4*(sizeof(int)+sizeof(float)))+64;}
bool q4_head2_type_supported(uint32_t type){return type==14u || type==~0u;}
void q4_head2_pack(const void* head,uint32_t type,int cols,int64_t rows,void* copy,void* stream,const int32_t* map){
 if(rows!=vi::V || cols!=vi::D || map || !q4_head2_type_supported(type))
    throw std::invalid_argument("RiT planes require the full Qwen4 Q6_K/native INT8 head");
 auto pairs=static_cast<uint2*>(copy);
 auto lut=reinterpret_cast<half2*>(pairs+rows*64);
 rit_encode_planes<<<rows*8,256,0,static_cast<cudaStream_t>(stream)>>>(static_cast<const uint8_t*>(head),type==~0u,pairs,lut);
 vi::check(cudaGetLastError());
 vi::init(head,int(type),rows,map);
}
extern "C" bool rit_wave_available(){return vi::banks && vi::lane_gpu;}
extern "C" void rit_snapshot(int lane){vi::snapshot[lane]=*vi::host;}
extern "C" void rit_map_lane(int lane,int original){vi::lane_host[lane]=vi::snapshot[original];}

static void indexed_head(const void* copy,const void* head,uint32_t type,const float* x,void* scratch,
                         int* token,float* prob,void* stream,int width,const vi::Feedback* feedback){
        constexpr int cap=(vi::W+4)*4;
        cudaStream_t s=(cudaStream_t)stream;
        auto ms=(float2*)scratch;
        auto pv=(float*)(ms+cap*width);auto pi=(int*)(pv+4*cap*width);
        auto sc=(const half2*)((const uint2*)copy+vi::V*64);
        vi::query<<<dim3(vi::G+vi::H+2+vi::Tiles,width),256,0,s>>>(x,vi::index_,vi::banks?nullptr:vi::state,feedback,vi::shared_sessions?nullptr:vi::contrast_device);
        vi::select_start<<<dim3(1,width),256,0,s>>>(x,vi::state,feedback,vi::window_gpu,vi::shared_sessions?nullptr:vi::contrast_device,vi::gpu_book);
        rit_screen<<<dim3(cap,width),256,0,s>>>((const uint2*)copy,sc,x,vi::index_,pv,pi,ms);
        rit_rescore<<<dim3(1,width),256,0,s>>>(pv,pi,ms,(const uint8_t*)head,type==~0u,x,token,prob,vi::shared_sessions?nullptr:vi::rank_device,vi::gpu_book);
        if(!vi::shared_sessions && vi::rank_device){
            rank_missing<<<dim3(32,width),256,0,s>>>((const uint8_t*)head,type==uint32_t(-1),x,vi::rank_device);
            rank_publish<<<width,256,0,s>>>(token,prob,vi::index_,x,vi::rank_device,vi::contrast_device,vi::gpu_book);
        }
        vi::check(cudaGetLastError());
}
extern "C" void rit_wave_head(const void* copy,const void* head,uint32_t type,const float* x,
                              int* token,float* prob,void* stream,int width){
    indexed_head(copy,head,type,x,vi::lane_scratch,token,prob,stream,width,vi::lane_gpu);
}

void q4_head2_pick(const void* copy, const void* head, uint32_t type, const float* x, int64_t n_rows, void* scratch,
                   const int32_t* row_tokens, int32_t* token, float* prob, void* stream, int64_t packed_rows) {
    if (packed_rows && packed_rows < n_rows) throw std::logic_error("q4_head2_pick: invalid tier");
    if(vi::state){
        indexed_head(copy,head,type,x,scratch,token,prob,stream,1,vi::device);
        return;
    }
    throw std::logic_error("RiT index was not initialized");
}
}  // namespace rit_mtp

#include "step.cuh"

__global__ void single_group_q8_kernel(const float* __restrict__ x, uint8_t* __restrict__ blocks,
                                                 float* __restrict__ scales, long long n_blocks,const int* ids,int k,const unsigned char* base,long long bytes,unsigned long long* ptr,int* starts,int* counts,int* dst,int* slot) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if(i<k){
        ptr[i]=(unsigned long long)(base+(size_t)ids[i]*bytes);
        starts[i]=i;dst[i]=i;slot[i]=0;
    } else if(i==k) { starts[k]=counts[0]=counts[1]=k; }

    const long long b = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const float xv = x[b * 32 + lane];
    float amax = fabsf(xv);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float s = amax > 0.f ? amax / 127.f : 0.f;
    const float inv = s > 0.f ? 1.f / s : 0.f;
    uint8_t* out = blocks + b * 34;
    if (lane == 0) {
        scales[b] = s;
        const uint16_t d16bits = __half_as_ushort(__float2half_rn(s));
        out[0] = (uint8_t) (d16bits & 0xFF);
        out[1] = (uint8_t) (d16bits >> 8);
    }
    const float t = xv * inv;
    const float r = t + (t >= 0.f ? 0.5f : -0.5f);
    int v = (int) r;
    v = v < -127 ? -127 : (v > 127 ? 127 : v);
    out[2 + lane] = (uint8_t) (int8_t) v;
}
extern "C" void single_group(const int* ids,int k,const unsigned char* base,long long bytes,unsigned long long* ptr,int* starts,int* counts,int* dst,int* slot,const float* x,unsigned char* blocks,float* scales,int n,void* stream){
 single_group_q8_kernel<<<(n+255)/256,256,0,(cudaStream_t)stream>>>(x,blocks,scales,n/32,ids,k,base,bytes,ptr,starts,counts,dst,slot);
 rit_mtp::rm_ck(cudaGetLastError());
}

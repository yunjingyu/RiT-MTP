// RiT-MTP contributions. Copyright (c) 2026 BaireDon (yunjingyu)
// https://github.com/yunjingyu/RiT-MTP
// SPDX-License-Identifier: MIT
#include <filesystem>
#include <numeric>
#include <chrono>
#include "../rit/confidence.hpp"
#include <cerrno>
namespace profiler { void begin(); }
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cstring>
#include "pack.cuh"
/* Adapted from PolyStrata engine/src/poly/qwen4.cu
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors
Copyright (c) 2026 VecSzn and the PolyStrata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#include "basalt/models/qwen4exp/kernels/mtp_head2.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
// ---- The MTP draft head screened by a 2-bit copy of the output matrix (q4_head2_*) ----
//
// A guess only has to be the head's most likely token: the window checks it.  The copy holds each row of the
// output matrix (Q6_K, or Q8_0 as Unsloth's files have it) as 2-bit levels (l - 1.5) * s with an FP16 scale s a 32 values, 640 bytes a row of 2,048 where the
// row has 1,680: every row is scored from it, the rows near the best are scored again from the Q6_K rows, and the
// best of those is the guess.  Its probability is the softmax's, with the other rows at their copies' scores.

namespace {
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 32 / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 32);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 32 / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o, 32));
    return v;
}


constexpr int kH2In = 2048;              // the rows' width (a lane takes 64 values)
constexpr int kH2RowCodes = kH2In / 4;   // bytes of 2-bit codes a row
constexpr int kH2RowScales = kH2In / 32; // FP16 scales a row
constexpr int kH2BlockRows = 256;        // rows a score block takes (8 warps of 32)
constexpr int kH2Keep = 4;               // candidates a score block keeps
constexpr int kH2Cand = 64;              // rows scored exactly at most
constexpr float kH2Delta = 5.0f;         // a row is scored exactly when its copy's score is within this of the best

// value i (0 .. 255) of a Q6_K block (210 bytes: ql[128], qh[64], scales[16], d)
__device__ __forceinline__ float h2_q6k(const uint8_t* __restrict__ b, int i) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = (const int8_t*) (b + 192);
    const float d = __half2float(__ushort_as_half(*(const unsigned short*) (b + 208)));
    const int half = i >> 7, r = i & 127, quad = r >> 5, l = r & 31;
    ql += half * 64;
    qh += half * 32;
    sc += half * 8;
    const int lo = (quad & 1) ? ql[l + 32] : ql[l];
    const int q = ((quad & 2) ? (lo >> 4) : (lo & 0xF)) | (((qh[l] >> (2 * quad)) & 3) << 4);
    return d * (float) sc[(l >> 4) + 2 * quad] * (float) (q - 32);
}

// The native head stores one FP32 scale per INT8 row after the codes.
__device__ __forceinline__ float h2_read(const uint8_t* head,int row,int k,bool i8){
 if(i8)return float(((const int8_t*)head)[size_t(row)*2048+k])*
                 ((const float*)(head+248320ull*2048))[row];
 return h2_q6k(head+size_t(row)*1680+(k>>8)*210,k&255);
}
__device__ __forceinline__ int h2_level(float w, float s) { return min(3, max(0, (int) floorf(w / s + 2.0f))); }

// a thread a 32-value group: the row's group to 2-bit codes and a scale of least squared error among a few, then
// stretched so the copy's dot products keep the row's length
__global__ void q4_head2_pack_kernel(const uint8_t* __restrict__ head, bool i8, int64_t n_rows, const int32_t* map,
                                     uint8_t* __restrict__ codes, unsigned short* __restrict__ scales) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * kH2RowScales) return;
    const int64_t row = i / kH2RowScales;
    const int g = (int) (i % kH2RowScales);
    const int hrow=map?map[row]:int(row);
    float w[32];
    float amax = 1e-9f;
    for (int l = 0; l < 32; ++l) {
        w[l] = h2_read(head,hrow,g*32+l,i8);
        amax = fmaxf(amax, fabsf(w[l]));
    }
    float best_s = amax / 1.5f, best_e = INFINITY;
    for (int t = 0; t < 6; ++t) {
        const float sc = __half2float(__float2half(amax / 1.5f * (1.0f - 0.1f * (float) t)));
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) h2_level(w[l], sc) - 1.5f) * sc - w[l];
            e += r * r;
        }
        if (e < best_e) best_e = e, best_s = sc;
    }
    const float sh = __half2float(__float2half(best_s));
    float ww = 0.0f, wr = 0.0f;
    uint32_t c0 = 0, c1 = 0;
    for (int l = 0; l < 32; ++l) {
        const int lv = h2_level(w[l], sh);
        const float r = ((float) lv - 1.5f) * sh;
        ww += w[l] * w[l];
        wr += w[l] * r;
        if (l < 16) c0 |= (uint32_t) lv << (2 * l);
        else c1 |= (uint32_t) lv << (2 * (l - 16));
    }
    uint32_t* out = (uint32_t*) (codes + (size_t) row * kH2RowCodes + (size_t) g * 8);
    out[0] = c0;
    out[1] = c1;
    scales[(size_t) row * kH2RowScales + g] = __half_as_ushort(__float2half(wr > 0.0f ? sh * sqrtf(ww / wr) : sh));
}

// sum over the 16 values of a code word: levels times x
__device__ __forceinline__ float h2_word(uint32_t c, const float* x) {
    float a = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) a = fmaf((float) ((c >> (2 * k)) & 3u), x[k], a);
    return a;
}

// 8 warps of 32 rows: a row's copy score by the whole warp, lane j keeping row j's; then each block's best kH2Keep
// and its rows' max and sum of exp(score - max)
#include "vocab.cuh"
static bool armed=false,first_chain=true;
extern "C" void rm_arm(){armed=true;}
extern "C" void rm_after(int n){ if(armed)vi::drafted_count=n; }
extern "C" void rm_confirm(const int* out,const int*,int keep,int width,bool own,int anchor){
 if(!armed||!vi::state)return;
 vi::feedback(out,keep,width,own,anchor,first_chain);first_chain=false;
}
extern "C" void rm_observe(int n,int keep,const int* out,const int* drafts){
 if(armed&&vi::state)vi::observe(n,keep,out,drafts);
}
extern "C" void rm_finish(){
 if(armed&&vi::state){vi::flush_online();vi::drafted_count=0;}
}
extern "C" void rm_reset(){
 if(!armed||!vi::state)return;
 rm_finish();vi::reset();first_chain=true;
}
extern "C" void rm_end(){rm_finish();armed=false;}
__global__ void __launch_bounds__(256) vi_score(const uint4* __restrict__ codes, const uint32_t* __restrict__ sc2,
                                                             const float* __restrict__ x, const vi::Index* r,
                                                             float* __restrict__ part_val, int32_t* __restrict__ part_idx,
                                                             float2* __restrict__ part_ms, const vi::State* st) {
    if(blockIdx.x >= (st->active+4)*4)return;
    __shared__ float wv[8 * 2];
    __shared__ int wi[8 * 2];
    __shared__ float wm[8], ws[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float xr[64];
#pragma unroll
    for (int k = 0; k < 64; ++k) xr[k] = x[64 * lane + k];
    float gs0 = 0.0f, gs1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 32; ++k) gs0 += xr[k], gs1 += xr[32 + k];
    const int64_t row0 = (int64_t) blockIdx.x * 64 + warp * 8;
    float my = -INFINITY;
    constexpr int U = 4;   // rows whose loads are out at once
    for (int j0 = 0; j0 < 8; j0 += U) {
        
        uint4 c[U];
        uint32_t s[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int row = max(vi::lookup(st,r,row0+j0+u),0);   // (a row past the end: scored, not kept)
            c[u] = codes[(size_t) row * (kH2RowCodes / 16) + lane];
            s[u] = sc2[(size_t) row * (kH2RowScales / 2) + lane];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float s0 = __half2float(__ushort_as_half((unsigned short) (s[u] & 0xFFFFu)));
            const float s1 = __half2float(__ushort_as_half((unsigned short) (s[u] >> 16)));
            const float a0 = h2_word(c[u].x, xr) + h2_word(c[u].y, xr + 16);
            const float a1 = h2_word(c[u].z, xr + 32) + h2_word(c[u].w, xr + 48);
            float d = s0 * (a0 - 1.5f * gs0) + s1 * (a1 - 1.5f * gs1);
            d = warp_sum(d);
            if (lane == j0 + u) my = d;
        }
    }
    const int mine=lane<8?vi::lookup(st,r,row0+lane):-1; if(mine<0)my=-INFINITY;
    const float m = warp_max(my);
    const float e = my > -INFINITY ? __expf(my - m) : 0.0f;
    const float sum = warp_sum(e);
    // the warp's two best (the lower row of a tie)
    float v = my;
    for (int k = 0; k < 2; ++k) {
        float bv = v;
        int bi = v > -INFINITY ? (int) mine : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o, 32);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o, 32);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if (lane == 0) wv[warp * 2 + k] = bv, wi[warp * 2 + k] = bi;
        if (bi == (int) mine) v = -INFINITY;
    }
    if (lane == 0) wm[warp] = m, ws[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float M = -INFINITY;
        for (int w = 0; w < 8; ++w) M = fmaxf(M, wm[w]);
        float S = 0.0f;
        for (int w = 0; w < 8; ++w)
            if (wm[w] > -INFINITY) S += ws[w] * __expf(wm[w] - M);
        part_ms[blockIdx.x] = make_float2(M, S);
        for (int k = 0; k < kH2Keep; ++k) {
            int b = -1;
            for (int c = 0; c < 16; ++c)
                if (wi[c] != 0x7fffffff && (b < 0 || wv[c] > wv[b] || (wv[c] == wv[b] && wi[c] < wi[b]))) b = c;
            part_val[(size_t) blockIdx.x * kH2Keep + k] = b >= 0 ? wv[b] : -INFINITY;
            part_idx[(size_t) blockIdx.x * kH2Keep + k] = b >= 0 ? wi[b] : -1;
            if (b >= 0) wi[b] = 0x7fffffff;
        }
    }
}

// one block of 256: the candidates within kH2Delta of the best copy score (at most kH2Cand, the best of them),
// scored exactly from the head's rows (a warp a row), the best the guess, its probability the softmax's
__global__ void __launch_bounds__(256) q4_head2_final_kernel(const float* __restrict__ part_val,
                                                             const int32_t* __restrict__ part_idx,
                                                             const float2* __restrict__ part_ms, int n_parts,
                                                             const uint8_t* __restrict__ head, bool i8,
                                                             const float* __restrict__ x,
                                                             const int32_t* __restrict__ row_tokens,
                                                             int32_t* __restrict__ token, float* __restrict__ prob, const vi::State* st,vi::Window* batch) {
    if(st)n_parts=4*(st->active+4);
    __shared__ float xs[kH2In];
    __shared__ float red[8];
    __shared__ float cv[kH2Cand], ev[kH2Cand];
    __shared__ int ci[kH2Cand];
    __shared__ int n_c;
    __shared__ float thr;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int k = tid; k < kH2In; k += 256) xs[k] = x[k];
    // the rows' max and sum
    float M = -INFINITY;
    for (int p = tid; p < n_parts; p += 256) M = fmaxf(M, part_ms[p].x);
    M = warp_max(M);
    if (lane == 0) red[warp] = M;
    __syncthreads();
    M = red[0];
    for (int w = 1; w < 8; ++w) M = fmaxf(M, red[w]);
    __syncthreads();
    float S = 0.0f;
    for (int p = tid; p < n_parts; p += 256)
        if (part_ms[p].x > -INFINITY) S += part_ms[p].y * __expf(part_ms[p].x - M);
    S = warp_sum(S);
    if (lane == 0) red[warp] = S;
    __syncthreads();
    S = 0.0f;
    for (int w = 0; w < 8; ++w) S += red[w];
    // candidates: the copy scores within delta of the best, the delta halved until at most kH2Cand are in it
    const int n_all = n_parts * kH2Keep;
    if (tid == 0) thr = M - kH2Delta;
    __syncthreads();
    for (int tries = 0; tries < 12; ++tries) {
        if (tid == 0) n_c = 0;
        __syncthreads();
        int cnt = 0;
        for (int k = tid; k < n_all; k += 256) cnt += part_idx[k] >= 0 && part_val[k] >= thr;
        atomicAdd(&n_c, cnt);
        __syncthreads();
        const bool ok = n_c <= kH2Cand;
        __syncthreads();
        if (ok) break;
        if (tid == 0) thr = M - (M - thr) * 0.5f;
        __syncthreads();
    }
    if (tid == 0) n_c = 0;
    __syncthreads();
    for (int k = tid; k < n_all; k += 256)
        if (part_idx[k] >= 0 && part_val[k] >= thr) {
            const int at = atomicAdd(&n_c, 1);
            if (at < kH2Cand) ci[at] = part_idx[k], cv[at] = part_val[k];
        }
    __syncthreads();
    const int nc = min(n_c, kH2Cand);
    // exact scores
    for (int c = warp; c < nc; c += 8) {
        const int row=row_tokens?row_tokens[ci[c]]:ci[c];
        float a = 0.0f;
        for (int i = lane; i < kH2In; i += 32) a = fmaf(h2_read(head,row,i,i8), xs[i], a);
        a = warp_sum(a);
        if (lane == 0) ev[c] = a;
    }
    __syncthreads();
    if (tid == 0) {
        int b = -1;
        for (int c = 0; c < nc; ++c)
            if (b < 0 || ev[c] > ev[b] || (ev[c] == ev[b] && ci[c] < ci[b])) b = c;
        if (b < 0) {
            *token = 0;
            *prob = 0.0f;
        } else {
            const float Mx = fmaxf(M, ev[b]);
            float Z = S * __expf(M - Mx);
            for (int c = 0; c < nc; ++c) Z += __expf(ev[c] - Mx) - __expf(cv[c] - Mx);
            const float top = __expf(ev[b] - Mx);
            *token = row_tokens ? row_tokens[ci[b]] : ci[b];   // (rising tokens: the lower row is the lower token)
            *prob = top / fmaxf(Z, top);
            if(st)*prob=basalt::cost_fit::adjust(*prob,st->active);
        }
        const int depth=(st->pos-1-st->start)&255;
        if(depth<8)batch->token[depth]=*token;
    }
}

}  // namespace

size_t q4_head2_bytes(int64_t n_rows) { return (size_t) n_rows * (kH2RowCodes + 2 * kH2RowScales); }

size_t q4_head2_scratch_bytes(int64_t n_rows) {
    const size_t nb = (size_t) ((n_rows + kH2BlockRows - 1) / kH2BlockRows);
    return nb * kH2Keep * (sizeof(float) + sizeof(int32_t)) + nb * sizeof(float2) + 64;
}

bool q4_head2_type_supported(uint32_t type) { return type == 14u /* Q6_K */ || type == uint32_t(-1) /* head_i8 */; }


void q4_head2_pack(const void* head, uint32_t type, int n_in, int64_t n_rows, void* copy, void* stream, const int32_t* map) {
    if (n_in != kH2In) throw std::logic_error("q4_head2_pack: rows of 2,048");
    if (!q4_head2_type_supported(type)) throw std::logic_error("q4_head2_pack: a Q6_K or INT8 head");
    uint8_t* codes = (uint8_t*) copy;
    unsigned short* scales = (unsigned short*) (codes + (size_t) n_rows * kH2RowCodes);  // FP16 bits
    const int64_t n = n_rows * kH2RowScales;
    q4_head2_pack_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>((const uint8_t*) head, type == uint32_t(-1), n_rows, map,
                                                                                 codes, scales);
    if (auto e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("q4_head2_pack: ") + cudaGetErrorString(e));
    vi::init(head,int(type),n_rows,map);
}

void q4_head2_pick(const void* copy, const void* head, uint32_t type, const float* x, int64_t n_rows, void* scratch,
                   const int32_t* row_tokens, int32_t* token, float* prob, void* stream, int64_t packed_rows) {
    if (packed_rows && packed_rows < n_rows) throw std::logic_error("q4_head2_pick: invalid tier");
    if(vi::state){
        constexpr int cap=(vi::W+4)*4;
        cudaStream_t s=(cudaStream_t)stream;
        auto ms=(float2*)scratch;
        auto pv=(float*)(ms+cap);auto pi=(int*)(pv+4*cap);
        auto sc=(const uint32_t*)((const uint8_t*)copy+vi::V*kH2RowCodes);
        vi::query<<<vi::G+vi::H+2,256,0,s>>>(x,vi::index_,vi::state,vi::device);
        vi::select_start<<<1,256,0,s>>>(x,vi::state,vi::device,vi::window_gpu);
        vi_score<<<cap,256,0,s>>>((const uint4*)copy,sc,x,vi::index_,pv,pi,ms,vi::state);
        q4_head2_final_kernel<<<1,256,0,s>>>(pv,pi,ms,cap,(const uint8_t*)head,type==uint32_t(-1),x,nullptr,token,prob,vi::state,vi::window_gpu);
        vi::check(cudaGetLastError());
        return;
    }
    throw std::logic_error("RiT index was not initialized");
}
}  // namespace basalt::kernels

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
 basalt::kernels::rm_ck(cudaGetLastError());
}

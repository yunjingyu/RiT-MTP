// RiT-MTP contributions. Copyright (c) 2026 BaireDon (yunjingyu)
// https://github.com/yunjingyu/RiT-MTP
// SPDX-License-Identifier: MIT
// A3B HC8 for SM86. Four nodes in the caller's stream/graph. The stream edges
// publish each shared result without spin-waiting for another block to run.
// xn holds R' * norm and lg64 (unused on A3B without a router) holds two
// half2 words for each pair of low-rank activations. Both are per-read scratch.
static_assert(N == 2048 && HC == 4 && LR == 256 && CN_W == 1024);
static_assert(NE * sizeof(unsigned long long) >= LR * sizeof(float));

__global__ void hc_common_x_kernel(const __grid_constant__ HcLaunch l) {
    const auto& a = l.a;
    const int hs = blockIdx.x, k = blockIdx.y, c = hs >> 1, tid = threadIdx.x;
    const int i = hs * CN_W + 4 * tid, pos = k * D + i;
    float4 r = *reinterpret_cast<const float4*>(a.R + pos);
    const float4 norm = *reinterpret_cast<const float4*>(a.w_norm + i);
    if (a.apply) {
        const float4 b = bo_at4<false>(a, k, (hs & 1) * CN_W + 4 * tid);
        const float gate = 2.f * sigmoidf_(a.inj_prev[k * HC + c] / float(HC));
        r.x = fmaf(b.x, gate, r.x); r.y = fmaf(b.y, gate, r.y);
        r.z = fmaf(b.z, gate, r.z); r.w = fmaf(b.w, gate, r.w);
        *reinterpret_cast<float4*>(a.R_out + pos) = r;
    }
    *reinterpret_cast<float4*>(a.xn + pos) = make_float4(r.x * norm.x, r.y * norm.y, r.z * norm.z, r.w * norm.w);
    __shared__ float sums[WARPS];
    const float sq = warp_sum(r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w);
    if (!(tid & 31)) sums[tid >> 5] = sq;
    __syncthreads();
    if (!tid) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += sums[w];
        l.cns[k * CN_HS + hs] = sum;
    }
}

// Two rows per warp. Keep the original order within an eight-element dot,
// the scale-group chain, and the xor reduction. The last CTA owns inject.
template<int T>
__global__ void __launch_bounds__(128, 2) hc_common_down_kernel(const __grid_constant__ HcLaunch l) {
    const int tid = threadIdx.x, lane = tid & 31, hs = blockIdx.y;
    const int row = 8 * blockIdx.x + 2 * (tid >> 5);
    const bool inj = row >= LR;
    const int8_t* q = inj ? l.a.q_inject : l.a.q_down;
    const uint16_t* sc = inj ? l.a.s_inject : l.a.s_down;
    __shared__ float4 x[T][2][CN_W / 8];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float4* src = reinterpret_cast<const float4*>(l.a.xn + k * D + hs * CN_W);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int i = tid + h * 128;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                "r"(smem_u32(&x[k][i & 1][i >> 1])), "l"(src + i) : "memory");
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    const int off = (inj ? row - LR : row) * D + hs * CN_W;
    float acc[16] = {};
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    if (row >= CN_ROWS || !q) return;
    constexpr int unroll_iters = T<=4 ? 4 : 1;
#pragma unroll unroll_iters
    for (int j = lane; j < CN_W / 8; j += 32) {
        const int p = off + j * 8;
        const uint2 q0 = *reinterpret_cast<const uint2*>(q + p);
        const uint2 q1 = *reinterpret_cast<const uint2*>(q + p + D);
        const float4 a0 = i8x4_f(q0.x), b0 = i8x4_f(q0.y);
        const float4 a1 = i8x4_f(q1.x), b1 = i8x4_f(q1.y);
        const float s0 = h2f(sc[p / G8]), s1 = h2f(sc[(p + D) / G8]);
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float4 x0 = x[k][0][j], x1 = x[k][1][j];
            acc[k] = fmaf(s0, dot8ff(a0, b0, x0, x1), acc[k]);
            acc[T+k] = fmaf(s1, dot8ff(a1, b1, x0, x1), acc[T+k]);
        }
    }
    const float v = warp_sum16(acc, lane);
    const int m = lane >> 1;
    if (!(lane & 1) && m < 2 * T)
        l.cnp[((m % T) * CN_HS + hs) * CN_ROWS + row + m / T] = v;
}

// One block per token computes the common 256-vector. Keep the FP32
// outputs for existing consumers, and pack hi and residual once for all Up tiles.
__global__ void hc_common_lo_kernel(const __grid_constant__ HcLaunch l) {
    const auto& a = l.a;
    const int row = threadIdx.x, k = blockIdx.x;
    const float* p = l.cnp + k * CN_HS * CN_ROWS;
    __shared__ float rs[HC];
    float pairs[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c)
        pairs[c] = p[(2*c)*CN_ROWS + row] + p[(2*c+1)*CN_ROWS + row];
    if (row < HC) {
        const float* sq = l.cns + k * CN_HS + 2 * row;
        rs[row] = rsqrtf((sq[0] + sq[1]) / float(N) + a.eps);
        a.rs[k * HC + row] = rs[row];
    }
    __syncthreads();
    float v = 0.f;
#pragma unroll
    for (int c = 0; c < HC; ++c) v = fmaf(rs[c], pairs[c], v);
    const float x = v / float(HC), lo = x / (1.f + __expf(-x));
    a.lo[k * LR + row] = lo;
    const float odd = __shfl_xor_sync(0xffffffffu, lo, 1);
    if (!(row & 1)) {
        uint32_t hi, rem;
        split_f16(lo, odd, hi, rem);
        reinterpret_cast<uint2*>(l.lg64)[(k * LR + row) / 2] = make_uint2(hi, rem);
    }
    if (row < HC && a.q_inject && a.inject_out) {
        float r = 0.f;
#pragma unroll
        for (int c = 0; c < HC; ++c)
            r = fmaf(rs[c], p[(2*c)*CN_ROWS + LR + row] + p[(2*c+1)*CN_ROWS + LR + row], r);
        a.inject_out[k * HC + row] = r;
    }
}

// One 32-column slice per block. Load the four words in exactly the order
// ldmatrix.x4 supplies to hc_up_main_mma8. No per-CTA SiLU or FP16 splitting.
__global__ void __launch_bounds__(256, 2) hc_common_up_kernel(const __grid_constant__ HcLaunch l) {
    const auto& a = l.a;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int base = blockIdx.x * 32, c = warp >> 1, col = (warp & 1) * 16 + g;
    const int row = c * N + base + col;
    const auto* q = reinterpret_cast<const uint32_t*>(a.q_up + row * LR) + t;
    const auto* sc = a.s_up + row * NG8;
    const auto* packed = reinterpret_cast<const uint4*>(l.lg64) + (g < a.T ? g : 0) * (LR / 4) + t;
    float acc[4] = {};
#pragma unroll 2
    for (int s = 0; s < NG8; ++s) {
        float hi[4] = {}, rem[4] = {};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int j = 8 * s + 4 * h;
            const uint32_t u = q[j], v = q[8 * (LR / 4) + j];
            const uint32_t af[4] = {i8x2_h2<false>(u), i8x2_h2<false>(v), i8x2_h2<true>(u), i8x2_h2<true>(v)};
            const uint4 p = g < a.T ? packed[j] : make_uint4(0,0,0,0);
            mma_f16(hi, af, p.x, p.z);
            mma_f16(rem, af, p.y, p.w);
        }
        const float s0 = h2f(sc[s]), s1 = h2f(sc[8 * NG8 + s]);
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = fmaf(j < 2 ? s0 : s1, hi[j] + rem[j], acc[j]);
    }
    __shared__ float gates[MAXT][HC][32];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int k = 2 * t + (j & 1), dd = col + (j >> 1) * 8;
        if (k < a.T) {
            const float x = a.xn[k * D + c * N + base + dd] * a.rs[k * HC + c];
            gates[k][c][dd] = x * sigmoidf_(acc[j]);
        }
    }
    __syncthreads();
    if (warp < a.T) {
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < HC; ++j) sum += gates[warp][j][lane];
        const float m = sum / float(HC);
        a.mixed[warp * N + base + lane] = m;
        if (a.xq) hc_q8_1_store_native(m, static_cast<HcQ81*>(a.xq), warp * (N / 32) + blockIdx.x, lane);
    }
    if (tid < 32 && a.pf[0]) {
        const char* next = static_cast<const char*>(a.pf[0]);
        for (size_t off = ((size_t)blockIdx.x * 32 + tid) * 32; off < a.pf_bytes[0]; off += (size_t)gridDim.x * 1024)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(next + off) : "memory");
    }
    if (!tid) {
        for (int r = 0; r < 4; ++r) {
            if (!a.pf[r] || a.pf_bytes[r] < 16) continue;
            const size_t n = a.pf_bytes[r] / 16, lo = blockIdx.x * n / gridDim.x, hi = (blockIdx.x + 1) * n / gridDim.x;
            if (hi > lo) prefetch_l2(static_cast<const char*>(a.pf[r]) + lo * 16, (hi - lo) * 16);
        }
    }
}


__global__ void hc_row_down(const __grid_constant__ HcLaunch l){
    const int hs=blockIdx.y,lane=threadIdx.x&31;
    const int row=8*blockIdx.x+2*(threadIdx.x>>5);
    if(row>=CN_ROWS)return;
    const bool inj=row>=LR;
    const auto q=inj?l.a.q_inject:l.a.q_down;
    const auto sc=inj?l.a.s_inject:l.a.s_down;
    if(!q)return;
    const int off=(inj?row-LR:row)*D+hs*CN_W;
    float a=0,b=0;
    #pragma unroll
    for(int j=lane;j<CN_W/8;j+=32){
        const int p=off+j*8;
        const uint2 v=*reinterpret_cast<const uint2*>(q+p);
        const uint2 w=*reinterpret_cast<const uint2*>(q+p+D);
        const auto src=reinterpret_cast<const float4*>(l.a.xn+hs*CN_W+j*8);
        const float4 x=src[0],y=src[1];
        a=fmaf(h2f(sc[p/G8]),dot8ff(i8x4_f(v.x),i8x4_f(v.y),x,y),a);
        b=fmaf(h2f(sc[(p+D)/G8]),dot8ff(i8x4_f(w.x),i8x4_f(w.y),x,y),b);
    }
    a=warp_sum(a);b=warp_sum(b);
    if(!lane){l.cnp[hs*CN_ROWS+row]=a;l.cnp[hs*CN_ROWS+row+1]=b;}
}
void hc_common_read(const HcLaunch& l, cudaStream_t stream) {
    const int t = l.a.T;
    hc_common_x_kernel<<<dim3(CN_HS,t), THREADS, 0, stream>>>(l);
    const dim3 grid(LR / 8 + (l.a.q_inject != nullptr), CN_HS);
    switch (t) {
        case 1: hc_row_down<<<grid,128,0,stream>>>(l); break;
#define HC_DOWN(T) case T: hc_common_down_kernel<T><<<grid,128,0,stream>>>(l); break
        HC_DOWN(2); HC_DOWN(3); HC_DOWN(4); HC_DOWN(5); HC_DOWN(6); HC_DOWN(7); HC_DOWN(8);
#undef HC_DOWN
    }
    hc_common_lo_kernel<<<t, THREADS, 0, stream>>>(l);
    hc_common_up_kernel<<<N / 32, THREADS, 0, stream>>>(l);
    if (auto err = cudaGetLastError(); err != cudaSuccess) {
        basalt::log::error("basalt", "HC8 shared read failed: %s", cudaGetErrorString(err));
        std::exit(1);
    }
}

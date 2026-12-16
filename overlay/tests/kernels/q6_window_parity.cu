// RiT-MTP contributions. Copyright (c) 2026 BaireDon (yunjingyu)
// https://github.com/yunjingyu/RiT-MTP
// SPDX-License-Identifier: MIT
// Compare all R8 multiple-column layouts against native MMVQ, including an incomplete final CTA.
#include "basalt/core/diag.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <random>
#include <vector>
#define GPU(call) do { cudaError_t err = (call); if (err != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); return 1; } } while (0)
int main() {
    using namespace basalt::kernels;
    basalt::core::diagnostics().exp["q6_window"] = 1;
    native_mmvq_set_multi_exact(true);
    constexpr int rows = 4157;
    std::mt19937 rng(1512);
    std::vector<unsigned char> w(rows * 8 * 210), x(8 * 64 * 36);
    for (auto& v : w) v = rng();
    for (auto& v : x) v = rng();
    for (size_t i = 209; i < w.size(); i += 210) w[i] = 24 + rng() % 20;
    for (size_t i = 1; i < x.size(); i += 36) x[i] = 24 + rng() % 20;
    void *dw, *dx;
    float *da, *db;
    GPU(cudaMalloc(&dw,w.size()));
    GPU(cudaMalloc(&dx,x.size()));
    GPU(cudaMalloc(&da,rows*8*4));
    GPU(cudaMalloc(&db,rows*8*4));
    GPU(cudaMemcpy(dw,w.data(),w.size(),cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(dx,x.data(),x.size(),cudaMemcpyHostToDevice));
    cudaStream_t stream;
    GPU(cudaStreamCreate(&stream));
    for (int t = 2; t <= 8; ++t) {
        native_mmvq(14,dw,dx,da,2048,rows,t,stream);
        q6k_head_mmvq(dw,dx,db,2048,rows,t,stream);
        GPU(cudaStreamSynchronize(stream));
        std::vector<int> a(rows*t), b(rows*t);
        GPU(cudaMemcpy(a.data(),da,a.size()*4,cudaMemcpyDeviceToHost));
        GPU(cudaMemcpy(b.data(),db,b.size()*4,cudaMemcpyDeviceToHost));
        int errors = 0;
        for (size_t i = 0; i < a.size(); ++i) errors += a[i] != b[i];
        std::printf("T=%d mismatch=%d / %d\n",t,errors,rows*t);
        if (errors) {
            for (int i = 0; i < 6; ++i) std::printf("%08x / %08x\n",unsigned(a[i]),unsigned(b[i]));
            return 1;
        }
    }
    GPU(cudaStreamDestroy(stream));
    GPU(cudaFree(dw)); GPU(cudaFree(dx)); GPU(cudaFree(da)); GPU(cudaFree(db));
}

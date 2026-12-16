// RiT-MTP contributions. Copyright (c) 2026 BaireDon (yunjingyu)
// https://github.com/yunjingyu/RiT-MTP
// SPDX-License-Identifier: MIT
// Full A3B geometry. +/-1 and +/-3 have exact 2-bit codes at scale 2.
// A random sign vector makes this a CPU double-precision softmax oracle,
// including two close rows outside the normal short draft vocabulary.
#include "basalt/models/qwen4exp/kernels/mtp_head2.hpp"
#include <cuda_runtime.h>
#include <utility>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#define GPU(x) do { const auto e = (x); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

static int check(int type, int rows) {
    using namespace basalt::kernels;
    const int stride = type == 14 ? 1680 : 2176;
    std::vector<uint8_t> head((size_t)rows * stride);
    std::mt19937 rng(6071);
    std::vector<float> x(2048);
    for (auto& v : x) v = (rng() & 1) ? 1.f/256 : -1.f/256;
    double z = 0, best = -1e20;
    int id = -1;
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = head.data() + (size_t)r * stride;
        double score = 0;
        for (int i = 0; i < 2048; ++i) {
            const int sign = r >= rows - 2 ? (x[i] > 0 ? 1 : -1) : (rng() & 1 ? 1 : -1);
            const int w = sign * (i % 2 == 0 && (r != rows - 2 || i >= 512) ? 3 : 1);
            score += double(x[i]) * w;
            if (type == 14) {
                uint8_t* b = row + i / 256 * 210;
                const int half = i / 128 % 2, quad = i / 32 % 4, lane = i % 32;
                b[half * 64 + (quad % 2) * 32 + lane] |= uint8_t(((w+32) & 15) << (4 * (quad / 2)));
                b[128 + half * 32 + lane] |= uint8_t(((w+32) >> 4) << (2 * quad));
                b[192 + i / 16 % 16] = 1;
                b[209] = 0x3c;
            } else {
                uint8_t* b = row + i / 32 * 34;
                b[1] = 0x3c;
                b[2 + i % 32] = uint8_t(w);
            }
        }
        z += std::exp(score);
        if (score > best) { best = score; id = r; }
    }
    void *w, *proxy, *scratch;
    float *input, *p;
    int32_t* pick;
    GPU(cudaMalloc(&w, head.size()));
    GPU(cudaMalloc(&proxy, q4_head2_bytes(rows)));
    GPU(cudaMalloc(&scratch, q4_head2_scratch_bytes(rows)));
    GPU(cudaMalloc(&input, x.size() * sizeof(float)));
    GPU(cudaMalloc(&p, sizeof(float)));
    GPU(cudaMalloc(&pick, sizeof(int32_t)));
    GPU(cudaMemcpy(w, head.data(), head.size(), cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(input, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    q4_head2_pack(w, type, 2048, rows, proxy, nullptr);
    q4_head2_pick(proxy, w, type, input, rows, scratch, nullptr, pick, p, nullptr);
    int32_t token;
    float prob;
    GPU(cudaMemcpy(&token, pick, sizeof(token), cudaMemcpyDeviceToHost));
    GPU(cudaMemcpy(&prob, p, sizeof(prob), cudaMemcpyDeviceToHost));
    if (rows == 515 && type == 14) {
        std::vector<int32_t> map(rows);
        for (int r = 0; r < rows; ++r) map[r] = r;
        std::swap(map[0], map[rows - 2]);
        int32_t* dm;
        GPU(cudaMalloc(&dm, rows * sizeof(int32_t)));
        GPU(cudaMemcpy(dm, map.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice));
        q4_head2_pack(w, type, 2048, rows, proxy, nullptr, dm);
        for (int n : {rows - 1, rows}) {
            q4_head2_pick(proxy, w, type, input, n, scratch, dm, pick, p, nullptr, rows);
            int32_t got;
            GPU(cudaMemcpy(&got, pick, sizeof(got), cudaMemcpyDeviceToHost));
            std::printf("mapped tier %d / %d got %d expected %d\n", n, rows, got, n - 1);
            if (got != n - 1) return 1;
        }
        GPU(cudaFree(dm));
    }
    GPU(cudaFree(w)); GPU(cudaFree(proxy)); GPU(cudaFree(scratch));
    GPU(cudaFree(input)); GPU(cudaFree(p)); GPU(cudaFree(pick));
    const auto ref = std::exp(best)/z, err = std::abs(prob - ref);
    std::printf("type %d rows %d token %d expected %d prob %.8f abs %.3g rel %.3g\n",
                type, rows, token, id, prob, err, err/ref);
    return token == id && err < 1e-5 ? 0 : 1;
}

int main() {
    for (int type : {14, 8})
        for (int n : {515, 248320}) if (check(type, n)) return 1;
    return 0;
}

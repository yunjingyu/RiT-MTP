// RiT-MTP contributions. Copyright (c) 2026 BaireDon (yunjingyu)
// https://github.com/yunjingyu/RiT-MTP
// SPDX-License-Identifier: MIT
// SM86 A3B HC8: real pack matrices, seeded activations, in-place and head reads.
#include "basalt/core/diag.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>
namespace basalt::kernels { void hc_fused_read_a3b(const HcFusedArgs&, void*); }

static void check(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
template<typename T>
T* device(std::vector<T> const& data) {
    T* p = nullptr;
    check(cudaMalloc(&p,data.size()*sizeof(T)));
    check(cudaMemcpy(p,data.data(),data.size()*sizeof(T),cudaMemcpyHostToDevice));
    return p;
}
int main(int argc, char** argv) try {
    using namespace basalt::core;
    using namespace basalt::kernels;
    if (argc != 2) throw std::runtime_error("expected A3B .basalt path");
    std::ifstream f(argv[1],std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    FileHeader h;
    f.read((char*)&h,sizeof(h));
    if (memcmp(h.magic,kModelMagic,8) || h.n_sections > kMaxSections) return 2;
    SectionEntry sec{};
    for (unsigned i=0; i<h.n_sections; ++i) {
        f.read((char*)&sec,sizeof(sec));
        if (!strncmp(sec.name,"hc8",64)) break;
    }
    f.seekg(sec.offset);
    Hc8Header hh;
    f.read((char*)&hh,sizeof(hh));
    if (memcmp(hh.magic,"BASALTH8",8) || hh.n_entries > 4096) return 2;
    std::vector<Hc8Entry> table(hh.n_entries);
    f.read((char*)table.data(),table.size()*sizeof(Hc8Entry));
    constexpr int n = 2048, d = n*4;
    HcFusedArgs a;
    auto weight = [&](const char* name, int rows, int cols, const int8_t*& q, const uint16_t*& s) {
        for (auto& e:table) if (!strncmp(name,e.name,sizeof(e.name))) {
            if (e.rows!=rows || e.cols!=cols || e.bytes!=(size_t)rows*(cols+2*e.srow) || e.srow!=cols/32)
                throw std::runtime_error("unexpected HC8 layout");
            std::vector<int8_t> buf(e.bytes);
            f.seekg(sec.offset+e.offset);
            f.read((char*)buf.data(),buf.size());
            q=device(buf); s=(const uint16_t*)(q+rows*cols);
            return (const uint16_t*)q;
        }
        throw std::runtime_error(name);
    };
    a.n_embd=n;
    a.w_down=weight("blk.0.hc_attn_down.weight",256,d,a.q_down,a.s_down);
    a.w_up=weight("blk.0.hc_attn_up.weight",d,256,a.q_up,a.s_up);
    auto wi=weight("blk.0.hc_attn_inject.weight",4,d,a.q_inject,a.s_inject);
    std::mt19937 rng(1512);
    auto random = [&](int count) {
        std::vector<float> v(count);
        for(auto& x:v) x=std::uniform_real_distribution<float>(-1.f,1.f)(rng);
        return device(v);
    };
    a.w_norm=random(d); a.bo_prev=random(n*8); a.inj_prev=random(32); a.xn=random(d*8);
    float* init=random(d*8);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    int total=0, errors=0;
    for(int t=2;t<=8;++t) for(int mode=0;mode<3;++mode) {
        a.apply=mode!=0; a.T=t; a.w_inject=mode==2 ? nullptr : wi;
        const int words=(d+4+4+256+n+n/32*9)*t;
        auto* out=device(std::vector<int>(words));
        std::vector<int> ref(words),cur(words);
        for(int use=0;use<2;++use) {
            diagnostics().exp["hc_window"]=use;
            a.R=a.R_out=(float*)out; a.rs=a.R_out+t*d; a.inject_out=a.rs+t*4;
            a.lo=a.inject_out+t*4; a.mixed=a.lo+256*t; a.xq=a.mixed+n*t;
            check(cudaMemsetAsync(out,0,words*4,stream));
            check(cudaMemcpyAsync(out,init,t*d*4,cudaMemcpyDeviceToDevice,stream));
            hc_fused_read_a3b(a,stream);
            check(cudaStreamSynchronize(stream));
            check(cudaMemcpy((use?cur:ref).data(),out,words*4,cudaMemcpyDeviceToHost));
        }
        check(cudaFree(out));
        int bad=0;
        for(int i=0;i<words;++i) if (ref[i]!=cur[i]) {
            if (!bad) std::printf("T=%d mode=%d first word=%d %08x vs %08x\n",t,mode,i,unsigned(ref[i]),unsigned(cur[i]));
            ++bad;
        }
        errors+=bad; total+=words;
    }
    check(cudaStreamDestroy(stream));
    for (auto p : {a.q_down,a.q_up,a.q_inject}) check(cudaFree(const_cast<int8_t*>(p)));
    for (auto p : {a.w_norm,a.bo_prev,a.inj_prev}) check(cudaFree(const_cast<float*>(p)));
    check(cudaFree(a.xn));
    check(cudaFree(init));
    std::printf("HC8 T=2..8, 21 cases, mismatches %d / %d words\n",errors,total);
    return errors!=0;
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }

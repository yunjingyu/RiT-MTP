// RiT-MTP contributions. Copyright (c) 2026 BaireDon (yunjingyu)
// https://github.com/yunjingyu/RiT-MTP
// SPDX-License-Identifier: MIT
extern "C" void rm_finish();
#include <cstdio>
#include "../rit/chain_stats.hpp"
// Persistent calibration adapted from PolyStrata guesses.hpp. Same bins and decay.
// Keep the device's existing DraftRule and the window controller on the same prior.
#include "mtp_learning.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace basalt::models::qwen4exp::serve {
namespace fs = std::filesystem;

uint64_t MtpLearning::total() const {
    uint64_t n = 0;
    for (const auto& group : data_.cells)
        for (const auto& depth : group)
            for (const auto& c : depth) n += c.count;
    return n;
}

bool MtpLearning::open(const std::string& model, int window, int head2, int64_t slots, int64_t context,
                       const std::string& kv) {
    try {
        fs::path dir;
        if (const auto* custom = std::getenv("BASALT_MTP_LEARN_DIR"); custom && *custom) dir = fs::u8path(custom);
        else if (const auto* local = std::getenv("LOCALAPPDATA")) dir = fs::path(local) / "Basalt-Ampere" / "mtp";
        else if (const auto* home = std::getenv("HOME")) dir = fs::path(home) / ".cache/basalt-ampere/mtp";
        if (dir.empty()) throw std::runtime_error("set BASALT_MTP_LEARN_DIR to a writable directory");
        fs::create_directories(dir);
        int gpu = 0;
        cudaDeviceProp card{};
        if (cudaGetDevice(&gpu) != cudaSuccess || cudaGetDeviceProperties(&card, gpu) != cudaSuccess)
            throw std::runtime_error("cannot identify the GPU");
        const auto file = fs::canonical(fs::u8path(model));
        std::ifstream in(file, std::ios::binary);
        char header[16384];
        if (!in.read(header, sizeof(header))) throw std::runtime_error("cannot read the model header");
        std::ostringstream key;
        key << file.string() << ':' << fs::file_size(file) << ':' << fs::last_write_time(file).time_since_epoch().count()
            << ':' << window << ':' << head2 << ':' << slots << ':' << context << ':' << kv
            << ':' << core::exp_flag("mtp_skip", 0) << ':' << core::exp_flag("mtp_top1", 0);
        key.write(card.uuid.bytes, sizeof(card.uuid.bytes));
        key.write(header, sizeof(header));
        uint64_t id = 14695981039346656037ULL;
        for (unsigned char c : key.str()) id = (id ^ c) * 1099511628211ULL;
        path_ = (dir / ("qwen4-" + std::to_string(id) + ".learn")).string();
        if (fs::exists(path_) && !load()) throw std::runtime_error("invalid MTP profile, refusing to overwrite " + path_);
        basalt::log::info("basalt mtp", "learn: %llu checked drafts, window %d, %s",
                          (unsigned long long)total(), window, path_.c_str());
        return true;
    } catch (const std::exception& ex) {
        basalt::log::error("basalt mtp", "learn: %s", ex.what());
        return false;
    }
}

bool MtpLearning::load() {
    std::ifstream in(path_);
    State state{};
    std::string magic;
    if (!(in >> magic) || magic != "BASALT_MTP_V1") return false;
    for (auto& group : state.cells)
        for (auto& depth : group)
            for (auto& c : depth)
                if (!(in >> c.said >> c.right >> c.count) || !(c.said >= 0 && c.said <= 1001) ||
                    !(c.right >= 0 && c.right <= 1001) || c.count > (1ULL << 55)) return false;
    for (int i = 0; i <= core::kDraftRuleMax + 1; ++i)
        if (!(in >> state.ms[i] >> state.samples[i]) || !(state.ms[i] >= 0 && state.ms[i] < 50) ||
            state.samples[i] > (1ULL << 55) || (state.samples[i] > 0 && !state.ms[i])) return false;
    if (in >> magic) return false;
    data_ = state;
    return true;
}

void MtpLearning::observe(const float* p, int n, int accepted) {
    if (!p || n <= 0 || accepted < 0 || accepted > n) { before_ = 0; return; }
    for (int i = 0; i < std::min(n, accepted + 1); ++i) {
        if (!std::isfinite(p[i]) || p[i] < 0 || p[i] > 1) continue;
        auto& c = data_.cells[before_][std::min(i, 3)][core::draft_bin(p[i])];
        c.said = 0.999 * c.said + std::clamp(double(p[i]), 0.01, 0.999);
        c.right = 0.999 * c.right + (i < accepted ? 1 : 0);
        ++c.count;
        dirty_ = true;
    }
    before_ = accepted == n ? 2 : 1;
}

void MtpLearning::observe_ms(int rows, double ms) {
    if (rows < 0 || rows > core::kDraftRuleMax + 1 || !(ms > 0 && ms < 50)) return;
    auto& t = data_.ms[rows];
    t = data_.samples[rows] ? t + 0.02 * (std::min(ms, 2 * t) - t) : ms;
    ++data_.samples[rows];
    dirty_ = true;
}

void MtpLearning::fill(core::DraftRule& r, const core::DraftRuleAdapt& recent) const {
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 6; ++j) {
            const auto& c = data_.cells[before_][i][j];
            r.correction[i][j] = float(std::clamp((c.right + 16) / (c.said + 16), 0.2, 1.5));
        }
    // Seed poorly sampled lengths with the long-run timing. Preserve Basalt's fitted cost curve.
    core::DraftRuleAdapt fit = recent;
    bool changed = false;
    for (int t = 0; t <= core::kDraftRuleMax + 1; ++t) {
        if (!data_.samples[t] || recent.n[t] >= 16) continue;
        const double old = std::min(16.0 - recent.n[t], double(data_.samples[t]));
        fit.n[t] += old;
        fit.ms[t] = (recent.n[t] * recent.ms[t] + old * data_.ms[t]) / fit.n[t];
        changed = true;
    }
    if (changed) fit.fill(r);
}

void MtpLearning::finish() {
    rm_finish();
    chain_feedback.reset();
    before_ = 0;
    if (!dirty_) return;
    try {
        const std::string tmp = path_ + "." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".tmp";
        std::ofstream out(tmp);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out << "BASALT_MTP_V1\n" << std::setprecision(17);
        for (const auto& group : data_.cells)
            for (const auto& depth : group)
                for (const auto& c : depth) out << c.said << ' ' << c.right << ' ' << c.count << '\n';
        for (int i = 0; i <= core::kDraftRuleMax + 1; ++i) out << data_.ms[i] << ' ' << data_.samples[i] << '\n';
        out.close();
        fs::rename(tmp, path_);
        dirty_ = false;
        basalt::log::info("basalt mtp", "learn saved: %llu checked drafts", (unsigned long long)total());
    } catch (const std::exception& ex) {
        basalt::log::error("basalt mtp", "cannot save %s: %s", path_.c_str(), ex.what());
    }
}
}  // namespace basalt::models::qwen4exp::serve

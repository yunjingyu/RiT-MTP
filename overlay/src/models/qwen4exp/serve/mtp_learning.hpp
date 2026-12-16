// RiT-MTP contributions. Copyright (c) 2026 BaireDon (yunjingyu)
// https://github.com/yunjingyu/RiT-MTP
// SPDX-License-Identifier: MIT
#pragma once
#include "basalt/core/draft_cum.hpp"
#include <string>

namespace basalt::models::qwen4exp::serve {
// One owner per serving engine. No prompt content, token IDs or logits are serialized.
class MtpLearning {
    struct Cell { double said = 0, right = 0; uint64_t count = 0; };
    struct State {
        Cell cells[3][4][6] = {};
        double ms[core::kDraftRuleMax + 2] = {};
        uint64_t samples[core::kDraftRuleMax + 2] = {};
    } data_;
    std::string path_;
    int before_ = 0;
    bool dirty_ = false;
    uint64_t total() const;
    bool load();
public:
    bool open(const std::string& model, int window, int head2, int64_t slots, int64_t context, const std::string& kv);
    void observe(const float* confidence, int drafted, int accepted);
    void observe_ms(int rows, double ms);
    void fill(core::DraftRule& r, const core::DraftRuleAdapt& short_term) const;
    void finish();
    ~MtpLearning() { finish(); }
};
}  // namespace basalt::models::qwen4exp::serve

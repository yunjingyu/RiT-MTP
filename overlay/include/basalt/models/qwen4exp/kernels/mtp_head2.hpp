// RiT-MTP contributions. Copyright (c) 2026 BaireDon (yunjingyu)
// https://github.com/yunjingyu/RiT-MTP
// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
size_t q4_head2_bytes(int64_t rows);
size_t q4_head2_scratch_bytes(int64_t rows);
bool q4_head2_type_supported(uint32_t type);
void q4_head2_pack(const void* head, uint32_t type, int width, int64_t rows, void* copy, void* stream, const int32_t* map = nullptr);
void q4_head2_pick(const void* copy, const void* head, uint32_t type, const float* x, int64_t rows,
                   void* scratch, const int32_t* map, int32_t* token, float* prob, void* stream,
                   int64_t packed_rows = 0);
}

#pragma once
#include <cstddef>
#include <cstdint>

namespace rit_mtp {
size_t q4_head2_bytes(int64_t rows);
size_t q4_head2_scratch_bytes(int64_t rows);
bool q4_head2_type_supported(uint32_t type);
void q4_head2_pack(const void* head, uint32_t type, int width, int64_t rows, void* copy, void* stream, const int32_t* map = nullptr);
void q4_head2_pick(const void* copy, const void* head, uint32_t type, const float* x, int64_t rows,
                   void* scratch, const int32_t* map, int32_t* token, float* prob, void* stream,
                   int64_t packed_rows = 0);
}

// One slot identity per request. Call rm_finish at EOS before releasing the slot.
// Never pass unverified suffixes as hits.
extern "C" {
void rm_arm(int slots);
void rm_select(int slot);
void rm_after(int n);
void rm_confirm(const int* out,const int* drafts,int keep,int width,bool own,int anchor);
void rm_observe(int n,int keep,const int* out,const int* drafts);
void rm_finish();
void rm_reset();
void rm_end();
bool rit_wave_available();
void rit_snapshot(int lane);
void rit_map_lane(int lane,int original);
void rit_wave_head(const void*,const void*,uint32_t,const float*,int*,float*,void*,int);
void rm_dense(const void* key,void* dest,int count,bool planar);
void step_mm(unsigned,const void*,const void*,float*,int,int,int,void*);
void single_group(const int*,int,const unsigned char*,long long,unsigned long long*,int*,int*,int*,int*,const float*,unsigned char*,float*,int,void*);
}

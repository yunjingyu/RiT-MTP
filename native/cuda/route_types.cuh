// SPDX-License-Identifier: LicenseRef-RiT-MTP-Noncommercial-1.0
// RiT-MTP · BaireDon. Separate from the immutable full.idx layout.
constexpr int Bands=12, Widths=7, ConfBins=8;
struct PolicyRow { unsigned char width, bucket; unsigned short removed; };
struct RouteBook {
 PolicyRow policy[Bands][G];
 float calibration[ConfBins][ConfBins];
};
__host__ __device__ inline int route_bin(float p){
 return p<.3f?0:p<.5f?1:p<.7f?2:p<.8f?3:p<.9f?4:p<.95f?5:p<.99f?6:7;
}
struct RankedRoute {
 unsigned short groups[W];
 int band,width,bucket,reused;
 float probability,adjusted;
};
struct CountBin {uint32_t n,ok;};
struct RankHistory {
 uint32_t bins[Widths+1]; // rank 1,2,3-4,...,33-64, outside
};
struct RouteHistory {
 uint64_t version,identity,seen;
 RankHistory group[Bands][G];
 CountBin outcome[ConfBins][ConfBins];
};

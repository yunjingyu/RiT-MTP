// Copyright (c) 2026 BaireDon (yunjingyu)
// SPDX-License-Identifier: LicenseRef-RiT-MTP-Noncommercial-1.0
// A code is a pair of signs. Each 32-element group fits two magnitudes.
// Bit i of the first plane selects the sign of the mean; the second selects
// the sign of the half distance. No global codebook or affine intercept.
constexpr int kH2In=2048, kH2RowCodes=512, kH2Cand=64, kH2Keep=4;
__device__ __forceinline__ float warp_sum(float v){
 #pragma unroll
 for(int s=16;s;s/=2)v+=__shfl_xor_sync(0xffffffff,v,s);
 return v;
}
__device__ __forceinline__ float warp_max(float v){
 #pragma unroll
 for(int s=16;s;s/=2)v=fmaxf(v,__shfl_xor_sync(0xffffffff,v,s));
 return v;
}
__device__ __forceinline__ float h2_read(const uint8_t* src,int token,int j,bool native){
 const size_t row=size_t(token);
 if(native){
    auto gains=reinterpret_cast<const float*>(src+248320ull*2048);
    return gains[row]*reinterpret_cast<const signed char*>(src)[row*2048+j];
 }
 // Q6_K physical layout, 8 blocks per row.
 auto block=src+210*(8*row+(j>>8));
 int segment=(j>>7)&1, col=j&31, band=(j>>5)&3;
 int low=(block[64*segment+(j&63)]>>((j&64)>>4))&15;
 int high=(block[128+segment*32+col]>>(2*band))&3;
 float factor=__half2float(*reinterpret_cast<const __half*>(block+208));
 return (factor*reinterpret_cast<const signed char*>(block+192)[(j>>4)&15])*((high<<4)+low-32);
}
__global__ void rit_encode_planes(const uint8_t *head,bool native,uint2 *pairs,half2 *basis){
 int group=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
 float w=h2_read(head,group/64,(group%64)*32+lane,native);
 float v=fabsf(w),total=warp_sum(v),split=total/32,lo=split,hi=split;
 #pragma unroll
 for(int k=0;k<32;k++){
    bool upper=v>split;
    int count=__popc(__ballot_sync(0xffffffff,upper));
    float sum=warp_sum(upper?v:0.f);
    hi=count?sum/count:total/32;
    lo=count==32?hi:fmaxf(0.f,(total-sum)/(32-count));
    // Monotone scalar clustering. Stop as soon as the split is stable.
    split=(hi+lo)*.5f;
    if(!__any_sync(0xffffffff,(v>split)!=upper))break;
 }
 // Centroid substitution discards the within-cluster variance. Preserve the
 // second moment within each group, including all-zero and tied groups.
 const float norm2=warp_sum(w*w);
 const float centroid=v>split?hi:lo;
 const float den=warp_sum(centroid*centroid);
 const float rms=den>0.f?sqrtf(norm2/den):1.f;
 unsigned first=__ballot_sync(0xffffffff,w>=0);
 unsigned outer=__ballot_sync(0xffffffff,v>split);
 if(!lane){
   pairs[group]=make_uint2(first,first^~outer);
   basis[group]=__floats2half2_rn(split*rms,.5f*(hi-lo)*rms);
 }
}
struct Query32 {int bytes[8]; int sum; float unit;};
__device__ __forceinline__ int plane_dot(unsigned mask,const Query32& q){
 int a=0;
 #pragma unroll
 for(int j=0;j<8;j++)a=__dp4a(int((mask>>j)&0x01010101u),q.bytes[j],a);
 return a*2-q.sum;
}
__device__ __forceinline__ float project_pair(uint2 m,half2 scale,const Query32& q){
 float2 f=__half22float2(scale);
 return q.unit*(plane_dot(m.x,q)*f.x+plane_dot(m.y,q)*f.y);
}

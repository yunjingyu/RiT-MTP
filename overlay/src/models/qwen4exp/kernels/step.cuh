// RiT-MTP contributions. Copyright (c) 2026 BaireDon (yunjingyu)
// https://github.com/yunjingyu/RiT-MTP
// SPDX-License-Identifier: MIT

namespace draft_one {
struct X { half2 ds; int q[8]; };
static_assert(sizeof(X)==36);
// Each warp reduces one output. Map the original four partial sums to registers
// of the corresponding lane. Keep both halves of a 32-value block adjacent.
template<int B>
__global__ void planar_q4_kernel(const uint2* __restrict__ codes,const half* __restrict__ scales,
                               const X* __restrict__ x,float* __restrict__ out,int rows){
 const int lane=threadIdx.x&31, row=blockIdx.x*4+threadIdx.x/32;
 if(row>=rows)return;
 x+=blockIdx.y*B;
 float part[4]={};
 #pragma unroll
 for(int i=0;i<B/16;i++){
   const int b=i*16+(lane>>1), q=(lane&1)*2;
   const uint2 a=codes[row*(B*2)+i*32+lane];
   const float d=__half2float(scales[row*B+b]);
   const float2 ds=__half22float2(x[b].ds);
   int dot=0;
   #pragma unroll
   for(int j=0;j<2;j++){
     const unsigned v=j?a.y:a.x;
     dot=__dp4a(int(v&0x0f0f0f0fu),x[b].q[q+j],dot);
     dot=__dp4a(int((v>>4)&0x0f0f0f0fu),x[b].q[q+j+4],dot);
   }
   part[i&3]=fmaf(d,dot*ds.x-4.f*ds.y,part[i&3]);
 }
 float z=__fadd_rn(__fadd_rn(__fadd_rn(part[0],part[1]),part[2]),part[3]);
 #pragma unroll
 for(int i=16;i;i>>=1)z+=__shfl_xor_sync(0xffffffff,z,i);
 if(!lane)out[blockIdx.y*rows+row]=z;
}
extern "C" void step_mm(unsigned type,const void* weights,const void* in,float* out,int n,int rows,int T,void* cs){
 auto sc=(const half*)((const char*)weights+size_t(n/2)*rows);
 if(type!=2 || n!=2048)abort();
 dim3 grid((rows+3)/4,T);
 planar_q4_kernel<64><<<grid,128,0,(cudaStream_t)cs>>>((const uint2*)weights,sc,(const X*)in,out,rows);
 basalt::kernels::rm_ck(cudaGetLastError());
}
}

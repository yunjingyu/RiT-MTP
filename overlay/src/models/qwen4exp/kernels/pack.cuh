// RiT-MTP contributions. Copyright (c) 2026 BaireDon (yunjingyu)
// https://github.com/yunjingyu/RiT-MTP
// SPDX-License-Identifier: MIT

#include <vector>
#include <algorithm>
#include <cmath>
#include <cuda_fp16.h>
namespace basalt::kernels {
static void rm_ck(cudaError_t e){if(e!=cudaSuccess){fprintf(stderr,"pack: %s\n",cudaGetErrorString(e));exit(20);}}
__global__ void rm_pack(const int8_t* q,const uint16_t* sc,unsigned char* buf,uint16_t* ds,int count,bool dense,bool planar=false){
 int j=blockIdx.x*256+threadIdx.x;
 if(j>=count)return;
 auto b=dense?q+34*j+2:q+j*32;
 float d=__half2float(__ushort_as_half(dense?*(const uint16_t*)(b-2):sc[j]));
 int pk=0;
 for(int k=0;k<32;k++)if(abs((int)b[k])>abs(pk))pk=b[k];
 float step=-.125f*pk;if(pk==0)step=1;
 int a[32];
 for(int z=0;z<3;z++){
  float dot=0,norm=0;
  for(int k=0;k<32;k++){
   a[k]=min(7,max(-8,__float2int_rn(b[k]/step)));
   dot+=a[k]*(int)b[k];norm+=a[k]*a[k];
  }
  if(norm>0)step=dot/norm;
 }
 unsigned char* out=dense&&!planar?buf+j*18+2:buf+j*16;
 auto scale=__half_as_ushort(__float2half(step*d));
 if(planar)((uint16_t*)(buf+count*16))[j]=scale;else if(dense)*(uint16_t*)(out-2)=scale;else ds[j]=scale;
 for(int k=0;k<16;k++){int b=dense?k:(k/8)*16+k%8; out[k]=(a[b]+8)|((a[b+(dense?16:8)]+8)<<4);}
}
extern "C" void rm_dense(const void* key,void* dest,int count,bool planar){
 auto nb=count/32;
 unsigned char* tmp;rm_ck(cudaMalloc(&tmp,18*nb));
 rm_pack<<<(nb+255)/256,256>>>((const int8_t*)key,nullptr,tmp,nullptr,nb,true,planar);
 rm_ck(cudaMemcpy(dest,tmp,18*nb,cudaMemcpyDeviceToDevice));rm_ck(cudaFree(tmp));
}
}

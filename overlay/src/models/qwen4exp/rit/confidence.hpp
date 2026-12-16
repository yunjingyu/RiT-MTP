// RiT-MTP contributions. Copyright (c) 2026 BaireDon (yunjingyu)
// https://github.com/yunjingyu/RiT-MTP
// SPDX-License-Identifier: MIT
#pragma once
namespace basalt::cost_fit {
inline constexpr float prior[4][6]={{0.019047619f,0.056896175f,-0.018363636f,-0.008818223f,0.025020261f,-0.005061365f},
{-0.003636364f,-0.005102041f,-0.076447613f,-0.108100559f,-0.059045106f,-0.075022070f},
{0.000000000f,-0.027586207f,-0.067040816f,-0.070073801f,-0.075787037f,-0.060679612f},
{0.000000000f,-0.002970297f,-0.037969925f,-0.099686411f,-0.032936047f,-0.038535980f}};
#ifdef __CUDACC__
static __device__ __constant__ float omitted[2][9]={{0.000000000f,0.007046538f,0.012500258f,0.010384398f,0.009270130f,0.004575913f,0.001896809f,0.000693627f,0.000104331f},
{0.019681850f,0.025435507f,0.016395650f,0.010935077f,0.008277351f,0.004882601f,0.003007419f,0.000742373f,0.000205854f}};
__device__ __forceinline__ float adjust(float p,int span){
 if(span!=16&&span!=64)return p;
 int i=p<.30f?0:p<.50f?1:p<.70f?2:p<.80f?3:p<.90f?4:p<.95f?5:p<.99f?6:p<.999f?7:8;
 return p*(1.f-omitted[span==64][i]);
}
#endif
}

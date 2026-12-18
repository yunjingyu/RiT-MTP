// Copyright (c) 2026 BaireDon (yunjingyu)
// SPDX-License-Identifier: LicenseRef-RiT-MTP-Noncommercial-1.0
// One CTA cooperates on 64 candidate addresses from the RiT router.
__global__ void __launch_bounds__(256) rit_screen(const uint2* planes,const half2* lut,
 const float* input,const vi::Index* index,float* values,int* ids,float2* mass){
 const int seq=blockIdx.y,t=threadIdx.x,lane=t%32,warp=t/32;
 auto st=vi::run_state[seq];
 if(blockIdx.x>=4*(st->active+4))return;
 const int tile=blockIdx.x+vi::lane_parts*seq;
 const float* x=input+seq*vi::D;
 __shared__ int q8[8][65],sum[64],id[64];
 __shared__ float step[64],val[64];
 // Quantize x once per CTA. Group j has bytes j,j+8,j+16,j+24 in a DP4A word.
 if(t<64){
    id[t]=vi::lookup(st,index,blockIdx.x*64+t);
    float a[32],peak=0;
    #pragma unroll
    for(int i=0;i<32;i++){a[i]=x[t*32+i];peak=fmaxf(peak,fabsf(a[i]));}
    float gain=127.f/fmaxf(peak,1e-20f);
    step[t]=peak*(1.f/127.f);
    int total=0;
    #pragma unroll
    for(int j=0;j<8;j++){
      unsigned word=0;
      #pragma unroll
      for(int k=0;k<4;k++){
        int z=__float2int_rn(gain*a[j+k*8]);
        total+=z;word|=(unsigned(z)&255u)<<(8*k);
      }
      q8[j][t]=int(word);
    }
    sum[t]=total;
 }
 __syncthreads();
 Query32 q[2];
 #pragma unroll
 for(int g=0;g<2;g++){
    int r=lane+32*g;
    q[g].unit=step[r];q[g].sum=sum[r];
    #pragma unroll
    for(int j=0;j<8;j++)q[g].bytes[j]=q8[j][r];
 }
 #pragma unroll 2
 for(int row=warp;row<64;row+=8){
    int tok=id[row];
    if(tok<0){if(!lane)val[row]=-INFINITY;continue;}
    int k=tok*64+lane;
    uint2 l=planes[k],h=planes[k+32];
    half2 sl=lut[k],sh=lut[k+32];
    float y=warp_sum(project_pair(l,sl,q[0])+project_pair(h,sh,q[1]));
    if(!lane){
      val[row]=y;st->proxy_score[blockIdx.x*64+row]=y;
      if(tok==st->positive)st->proxy=y;
    }
 }
 __syncthreads();
 if(warp)return;
 float v0=val[lane],v1=val[lane+32];
 int i0=id[lane],i1=id[lane+32];
 float peak=warp_max(fmaxf(v0,v1));
 float z=warp_sum(isfinite(peak)?__expf(v0-peak)+__expf(v1-peak):0.f);
 if(!lane)mass[tile]=make_float2(peak,z);
 // True top four, even when all four were scored by the same warp.
 #pragma unroll
 for(int j=0;j<4;++j){
    int key=(v0==peak?i0:INT_MAX);
    if(v1==peak)key=min(key,i1);
    int win=__reduce_min_sync(0xffffffff,key);
    if(!lane){values[4*tile+j]=peak;ids[4*tile+j]=isfinite(peak)?win:-1;}
    if(i0==win)v0=-INFINITY;
    if(i1==win)v1=-INFINITY;
    peak=warp_max(fmaxf(v0,v1));
 }
}
// Each lane owns the same 64 columns in all eight Q6_K blocks.
// Fetch the three packed bytes for four weights once. Preserve the exact
// sequential FMA order within the lane, including block and half order.
__device__ __forceinline__ float rit_exact_dot(const uint8_t* __restrict__ src,
        int token,bool native,const float* xs,int lane) {
    float dot=0.f;
    if(native){
        const signed char* row=reinterpret_cast<const signed char*>(src)+size_t(token)*2048;
        const float scale=reinterpret_cast<const float*>(src+size_t(vi::V)*2048)[token];
        #pragma unroll 8
        for(int d=lane;d<2048;d+=32)dot=fmaf(float(row[d])*scale,xs[d],dot);
    }else{
        const uint8_t* row=src+size_t(token)*1680;
        #pragma unroll 2
        for(int k=0;k<8;k++){
            const uint8_t* b=row+210*k;
            const float scale=__half2float(*reinterpret_cast<const half*>(b+208));
            const signed char* sub=reinterpret_cast<const signed char*>(b+192)+(lane>>4);
            #pragma unroll
            for(int h=0;h<2;h++){
                const int a=b[64*h+lane],c=b[64*h+32+lane],u=b[128+32*h+lane];
                #pragma unroll
                for(int j=0;j<4;++j){
                    const int low=((j&1?c:a)>>(j>=2?4:0))&15;
                    const int q=low+(((u>>(j*2))&3)<<4)-32;
                    dot=fmaf((scale*float(sub[8*h+2*j]))*float(q),xs[k*256+h*128+j*32+lane],dot);
                }
            }
        }
    }
    return warp_sum(dot);
}
// Warp prefix over 40 masks in source order. Low and high 16-bit
// counters encode the stronger and boundary bins, with at most 1088 votes.
__device__ __forceinline__ void rit_prefix(int* counts,int tid){
    if(tid<32){
        int v=counts[tid],w=tid<8?counts[32+tid]:0;
        #pragma unroll
        for(int j=1;j<32;j*=2){
            int lo=__shfl_up_sync(0xffffffff,v,j),hi=__shfl_up_sync(0xffffffff,w,j);
            if(tid>=j){v+=lo;w+=hi;}
        }
        int carry=__shfl_sync(0xffffffff,v,31);
        counts[tid+1]=v;
        if(tid<8)counts[33+tid]=w+carry;
        if(!tid)counts[0]=0;
    }
}
// A single ballot pass handles every shortlist that already fits.
// Only overflowing shortlists pay for histogram selection.
__global__ void __launch_bounds__(256) rit_rescore(const float* scores,const int* ids,const float2* mass,
 const uint8_t* head,bool native,const float* input,int* tokens,float* chances,const vi::Ranked* index,const vi::RouteBook* table){
 const int tid=threadIdx.x,lane=tid%32,warp=tid/32,seq=blockIdx.y;
 auto st=vi::run_state[seq];auto batch=vi::run_window[seq];
 auto token=tokens+seq;auto prob=chances+seq;
 int tiles=(st->active+4)*4,offset=vi::lane_parts*seq;
 auto x=input+seq*vi::D;
 __shared__ float xs[2048],ev[65],cv[65],peak[8],sums[8];
 __shared__ int ci[65],bins[21],order[41],limit,better;
 #pragma unroll
 for(int j=0;j<8;j++)xs[tid+256*j]=x[tid+256*j];
 if(tid<21)bins[tid]=0;
 float mx=-INFINITY;
 for(int j=tid;j<tiles;j+=256)mx=fmaxf(mx,mass[offset+j].x);
 mx=warp_max(mx);if(!lane)peak[warp]=mx;
 __syncthreads();
 float M=peak[0];
 #pragma unroll
 for(int j=1;j<8;j++)M=fmaxf(M,peak[j]);
 float soft=0.f;
 for(int j=tid;j<tiles;j+=256){
    float2 m=mass[offset+j];soft+=m.y*__expf(m.x-M);
 }
 soft=warp_sum(soft);if(!lane)sums[warp]=soft;
 const int n=tiles*4;
 constexpr int groups=(vi::lane_parts*4+255)/256;
 static_assert(groups==5);
 float logit[groups];
 unsigned take[groups];
 const unsigned below=(1u<<lane)-1;
 #pragma unroll
 for(int i=0;i<groups;i++){
    int j=i*256+tid;
    logit[i]=j<n?scores[4*offset+j]:-INFINITY;
    take[i]=__ballot_sync(0xffffffff,M-logit[i]<=5.f);
    if(lane==0)order[8*i+warp]=__popc(take[i]);
 }
 __syncthreads();
 rit_prefix(order,tid);
 __syncthreads();
 const int eligible=order[40];
 if(eligible<=64){
    #pragma unroll
    for(int i=0;i<groups;i++)if(take[i]&(1u<<lane)){
       int dst=order[8*i+warp]+__popc(take[i]&below);
       ci[dst]=ids[4*offset+256*i+tid];cv[dst]=logit[i];
    }
 }else{
    // The common path never performs a shared atomic.
    int bucket[groups];
    #pragma unroll
    for(int i=0;i<groups;i++){
       float gap=M-logit[i];
       bucket[i]=gap<=5.f?min(20,int(gap*4.f)):21;
       if(bucket[i]<21)atomicAdd(&bins[bucket[i]],1);
    }
    __syncthreads();
    if(!warp){
       int count=lane<21?bins[lane]:0,prefix=count;
       #pragma unroll
       for(int d=1;d<32;d*=2){
          int v=__shfl_up_sync(0xffffffff,prefix,d);
          if(lane>=d)prefix+=v;
       }
       if(prefix>=64 && prefix-count<64){limit=lane;better=prefix-count;}
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<groups;i++){
       unsigned a=__ballot_sync(0xffffffff,bucket[i]<limit);
       unsigned b=__ballot_sync(0xffffffff,bucket[i]==limit);
       take[i]=bucket[i]==limit?b:a;
       if(!lane)order[8*i+warp]=__popc(a)+(__popc(b)<<16);
    }
    __syncthreads();
    rit_prefix(order,tid);
    __syncthreads();
    #pragma unroll
    for(int i=0;i<groups;i++)if(bucket[i]<=limit){
       int off=order[8*i+warp];
       int dst=(bucket[i]==limit?better+(off>>16):(off&65535))+__popc(take[i]&below);
       if(dst<64){ci[dst]=ids[4*offset+256*i+tid];cv[dst]=logit[i];}
    }
 }
 __syncthreads();
 int base_count=min(64,eligible),alt=st->positive,nc=base_count+(alt>=0);
 for(int j=warp;j<nc;j+=8){
    int item=j<base_count?ci[j]:alt;
    float dot=rit_exact_dot(head,item,native,xs,lane);
    if(!lane)ev[j]=dot;
 }
 float S=0;
 #pragma unroll
 for(int j=0;j<8;j++)S+=sums[j];
 __syncthreads();

    __shared__ int winner,lo,hi,used;
    __shared__ float gain[kH2Cand],mag_gain[kH2Cand];
    static_assert(kH2Cand==64);
    if(index && !warp){
        float l1=0.f;
        for(int i=lane;i<vi::D;i+=32)l1+=fabsf(xs[i]);
        l1=warp_sum(l1);
        if(!lane)st->inv_abs=1.f/fmaxf(16.f*l1,1e-20f);
    }
    const int depth=st?(st->pos-1-st->start)&255:8;
    if(tid<base_count){
        gain[tid]=mag_gain[tid]=0.f;
        if(index)st->finalist[ci[tid]]=make_uint2(unsigned(st->pos),__float_as_uint(ev[tid]));
        if(index&&depth<8){
            batch->ids[depth][tid]=ci[tid];
            batch->logits[depth][tid]=ev[tid];
        }
    }
    if(!warp){
        int first=lane<base_count?lane:-1;
        int second=lane+32<base_count?lane+32:-1;
        int mine=(second>=0 && (ev[second]>ev[first] ||
                  (ev[second]==ev[first] && ci[second]<ci[first])))?second:first;
        float best=warp_max(mine>=0?ev[mine]:-INFINITY);
        int key=__reduce_min_sync(0xffffffff,mine>=0 && ev[mine]==best?ci[mine]:INT_MAX);
        int b=__reduce_min_sync(0xffffffff,mine>=0 && ci[mine]==key?mine:INT_MAX);
        if(!lane){
        if(b==INT_MAX)b=-1;
        winner=b;used=0;
        int raw=b<0?0:ci[b];
        lo=index?index->start[raw]:0;
        hi=index?index->start[raw+1]:0;
        if(index && depth<8){
            batch->original[depth]=raw;
            batch->maximum[depth]=b<0?0.f:ev[b];
            batch->count[depth]=base_count;
        }
        }
    }
    __syncthreads();
    // The original winner alone addresses the conditional models. No full
    // vocabulary scan. A warp evaluates one contender in the same graph node.
    if(hi>lo && winner>=0){
        for(int c=warp;c<base_count;c+=8){
            // q is clipped to [-127,127]. No signed projection can bridge
            // a larger gap. Use the same scale here as fit_observation.
            if(c==winner || ev[winner]-ev[c]>127.f/16.f)continue;
            int found=-1;
            for(int p=lo+lane;p-lane<hi;p+=32){
                int mask=__ballot_sync(0xffffffffu,p<hi && index->target[p]==ci[c]);
                if(mask){found=p-lane+__ffs(mask)-1;break;}
            }
            if(found<0)continue;
            const auto& r=index->rows[found];
            int acc=0;float weighted=0.f;
            #pragma unroll 4
            for(int k=lane*4;k<vi::D;k+=128){
                const float4 v=*reinterpret_cast<const float4*>(xs+k);
                const char4 q=*reinterpret_cast<const char4*>(r.q+k);
                weighted=fmaf(v.x,float(q.x),weighted);
                weighted=fmaf(v.y,float(q.y),weighted);
                weighted=fmaf(v.z,float(q.z),weighted);
                weighted=fmaf(v.w,float(q.w),weighted);
                unsigned sign=(v.x>0?1u:255u)|((v.y>0?1u:255u)<<8)|((v.z>0?1u:255u)<<16)|((v.w>0?1u:255u)<<24);
                acc=__dp4a(*reinterpret_cast<const int*>(r.q+k),int(sign),acc);
            }
            weighted=warp_sum(weighted);
            float delta=warp_sum(float(acc))*(1.f/(16.f*vi::D));
            if(!lane){
                gain[c]=fmaxf(0.f,delta);
                mag_gain[c]=fmaxf(0.f,weighted*st->inv_abs);
                atomicAdd(&used,1);
            }
        }
    }
    __syncthreads();
    if(warp!=0)return;
    int b=winner,correction=-1;
    nc=base_count;
    if(alt>=0 && b>=0 && ci[b]==st->negative){
        int found=base_count;
        if(lane<base_count && ci[lane]==alt)found=lane;
        if(lane+32<base_count && ci[lane+32]==alt)found=min(found,lane+32);
        int p=__reduce_min_sync(0xffffffff,found);
        float gap=ev[b]-ev[p];
        float corrected=st->affinity==1.f?fmaxf(ev[p],ev[b]+1.5f):
            ev[p]+st->affinity*fminf(8.f,fmaxf(0.f,gap+1.5f));
        if(corrected>ev[b]){
            if(!lane){
                if(p==nc){ci[p]=alt;cv[p]=st->proxy;}
                ev[p]=corrected;
            }
            nc+=int(p==nc);b=p;correction=st->match;
        }
        __syncwarp();
    }
    unsigned long long mag_key=(index && winner>=0)?rank_key(ev[winner],unsigned(ci[winner])):0;
    if(correction<0 && used){
        float best=-INFINITY;int pos=-1;
        for(int c=lane;c<base_count;c+=32){
            const float m=ev[c]+mag_gain[c],v=ev[c]+gain[c];
            const auto k=rank_key(m,unsigned(ci[c]));
            if(k>mag_key)mag_key=k;
            ev[c]=v;
            st->adjusted[c]=make_float2(v,m);
            st->finalist[ci[c]].y=__float_as_uint(m);
            if(pos<0||v>best||(v==best&&ci[c]<ci[pos])){best=v;pos=c;}
        }
        float top=warp_max(best);
        int key=__reduce_min_sync(0xffffffff,pos>=0&&best==top?ci[pos]:INT_MAX);
        b=__reduce_min_sync(0xffffffff,pos>=0&&ci[pos]==key?pos:INT_MAX);
        #pragma unroll
        for(int d=16;d;d>>=1){
            auto k=__shfl_xor_sync(0xffffffff,mag_key,d);
            if(k>mag_key)mag_key=k;
        }
        __syncwarp();
    }
    float Mx=b<0?M:fmaxf(M,ev[b]);
    float deltaZ=0.f;
    for(int c=lane;c<nc;c+=32)deltaZ+=__expf(ev[c]-Mx)-__expf(cv[c]-Mx);
    float Z=S*__expf(M-Mx)+warp_sum(deltaZ);
    if(!lane){
        if(index&&depth<8){
            batch->used_fit[depth]=used;
            batch->weighted[depth]=int(correction<0&&b!=winner);
        }
        if(index){
            st->mag_key=mag_key;
            st->alternatives=correction<0&&used?base_count:0;
            st->raw_id=winner<0?0:ci[winner];
            st->begin=b<0?0:lo;st->end=b<0?0:hi;st->direct=correction;
            st->choice=0;st->chance=0.f;st->best=-INFINITY;st->picked_key=0;
        }
        if (b < 0) {
            if(!index){
            *token = 0;
            *prob = 0.0f;
            }
        } else {
            const float top = __expf(ev[b] - Mx);
            const int id=ci[b];
            const float confidence=rit_mtp::cost_fit::adjust(top/fmaxf(Z,top),st->active);
            if(index){
                st->choice=id;st->chance=confidence;st->best=ev[b];
                st->mx=Mx;st->total=Z;
            }else{
                *prob=vi::joint_confidence(st,batch,depth,id,confidence,table);*token=id;
            }
        }
        if(depth<8){
            if(!index)batch->token[depth]=*token;
            batch->correction[depth]=correction;
        }
    }
}

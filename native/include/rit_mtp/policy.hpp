#pragma once
// Host and conditional CUDA graph share this code and the same packed tables.
#ifdef __CUDACC__
#define RIT_MTP_HD __host__ __device__
#else
#define RIT_MTP_HD
#endif
namespace rit_mtp {
inline constexpr int rule_depths=16;
RIT_MTP_HD inline float mtp_prior(float p) {
    return p < 0.30f ? 0.12f : p < 0.50f ? 0.26f : p < 0.70f ? 0.43f : p < 0.80f ? 0.51f
         : p < 0.90f ? 0.59f : p < 0.95f ? 0.66f : p < 0.99f ? 0.79f : 0.96f;
}
RIT_MTP_HD inline int bin_index(float p) {
    return p < 0.30f ? 0 : p < 0.50f ? 1 : p < 0.70f ? 2 : p < 0.85f ? 3 : p < 0.95f ? 4 : 5;
}
// A correction belongs to the draft at its own depth, never to an as yet uncomputed token.
// Leave the packed DraftRule layout intact. Negative 2 is specific to the solo MTP predictor.
template<class DraftRule>
RIT_MTP_HD inline float chain_acc(const DraftRule& r,int i,float p) {
    const float base=mtp_prior(p);
    if (p>=.99f) return base;
    const float adj=base+r.correction[i<3?i:3][bin_index(p)];
    return adj<.04f?.04f:adj>.96f?.96f:adj;
}
// On the synchronous R8 predictor cost[0] is reserved *after* skip_drafts()
// for the measured marginal cost of a new draft. cost[1..] retain the
// end-to-end fit. hist[15] is free in an eight-row R8 window.
template<class DraftRule>
RIT_MTP_HD inline float verify_delta(const DraftRule& r,int t) {
    if(r.hist[14]==-21.f && t>=1 && t<8){
        const float extra=r.cost[t+1]-r.cost[t]-r.cost[0];
        return extra>.01f?extra:.01f;
    }
    return r.hist[15]>0.f ? r.hist[15] : r.cost[t+1]-r.cost[t];
}
template<class DraftRule>
RIT_MTP_HD inline bool worthwhile(float joint,float expected,float th,int t,const DraftRule& r){
    if(joint>=th)return true;
    // Outside a calibrated solo session preserve the original cutoff.
    if(t==1 || r.hist[15]<=0.f)return false;
    const float dv=verify_delta(r,t);
    const float paid_fraction=dv/(dv+r.cost[0]);
    return joint>=th*paid_fraction && joint*r.cost[t]>=expected*dv;
}
template<class DraftRule>
RIT_MTP_HD inline bool chain_submit(const float* probs,int j,float th,const DraftRule& r){
    if(j<0||j>=rule_depths)return false;
    float joint=1.f,expected=1.f;
    for(int i=0;i<=j;i++){
        joint*=chain_acc(r,i,probs[i]);
        if(i<j)expected+=joint;
    }
    // All draft computation has already been paid for here.
    if(worthwhile(joint,expected,th,j+1,r))return true;
    // Solo, resident path. T1 and T2 have already run on the device.
    // Price a verification row, not another draft. The bottom bin includes
    // arbitrarily small probabilities: require edge evidence there instead.
    if (j<2 && r.hist[7]==-1.f && r.hist[15]>0.f && bin_index(probs[j])>0) {
        const float marginal=verify_delta(r,j+1);
        const float window=r.cost[j+1];
        if (joint*window>=expected*marginal)return true;
    }
    // Estimate the marginal gain for a computed but usually dropped row.
    // Require locally observed support and price only the extra verification.
    if(r.hist[7]!=-1.f||r.hist[15]<=0.f||j>=7)return false;
    const float edge=r.hist[8+bin_index(probs[j])];
    const float prior=chain_acc(r,j,probs[j]);
    if(edge<=prior)return false;
    const float paid=joint/ prior * edge;
    return paid>=th && paid*r.cost[j+1]>expected*verify_delta(r,j+1);
}
// Compare all legal prefixes, including stop. A known draft is sunk work,
// an unknown draft costs one more step. No CPU round trip or new graph.
template<class DraftRule>
RIT_MTP_HD inline int best_prefix(const volatile float* hist,float last,int known,
                                   int cap,float th,const DraftRule& r) {
    float survival=1.f,tokens=1.f,best_tokens=1.f;
    float best_cost=r.cost[1]+known*r.cost[0];
    int best=0;
    const float evidence=chain_acc(r,known-1,last);
    float forecast=.5f*(last+evidence);
    const float observed=r.cost[9+bin_index(last)];
    float reached=0.f;
    bool paid_ok=true;
    for(int i=0;i<cap;++i){
        const bool paid=i<known;
        float a;
        if(paid){
            const float q=i==known-1?last:hist[i];
            a=chain_acc(r,i,q);
            if(r.hist[7]==-1.f && r.hist[15]>0.f && i+1==known){
                const float edge=r.hist[8+bin_index(q)];
                if(edge>a && survival*edge>=th)a=edge;
            }
        }else{
            a=.5f*(r.hist[i]+forecast);
            if(i==known && r.hist[7]==-1.f && last<.99f && observed>=0.f)
                a=.5f*(a+observed);
            forecast=a;
        }
        survival*=a;
        tokens+=survival;
        const float cost=r.cost[i+2]+(paid?(known-1-i)*r.cost[0]:0.f);
        // Keep the adaptive floor for launching another draft, not for
        // crossing an expensive middle width with a strong prefix.
        if(i==0 && survival<th && !(r.hist[15]>0.f && bin_index(known==1?last:hist[0])>0))paid_ok=false;
        // A new head can be useful if the known prefix survives. Price
        // its unknown outcome in the numerator only, never gate twice.
        if(i+1==known)reached=survival;
        const bool eligible=paid_ok && (paid || reached*.96f>=th);
        if(eligible && tokens*best_cost>best_tokens*cost){
            best=i+1;best_tokens=tokens;best_cost=cost;
        }
    }
    return best;
}
template<class DraftRule>
RIT_MTP_HD inline bool chain_compute(const volatile float* hist,float p,int j,float th,const DraftRule& r) {
    if(j<0||j+1>=rule_depths)return false;
    if(r.hist[14]==-21.f && j<7)
        return j<6 && best_prefix(hist,p,j+1,7,th,r)>j+1;
    float joint=1.f,expected=1.f;
    for(int i=0;i<=j;i++){
        joint*=chain_acc(r,i,i==j?p:hist[i]);
        if(i<j)expected+=joint;
    }
    // A further proposal is not sunk work. Retain the joint survival ceiling.
    if(joint*.96f<th)return false;
    expected+=joint;
    const float conditional=chain_acc(r,j,p);
    // Current confidence is evidence for the next step, not its probability.
    float next=.50f*r.hist[j+1]+.25f*(p+conditional);
    // A low-confidence step that usually ends the run should not keep
    // launching the next head. Match the exact test on the device and host.
    if(r.hist[7]==-1.f && p<.99f){
        const float observed=r.cost[9+bin_index(p)];
        if(observed>=0.f)next=.5f*(next+observed);
    }
    const float delta=verify_delta(r,j+2)+r.cost[0];
    return joint*next*r.cost[j+2]>=expected*delta;
}
} // namespace

#undef RIT_MTP_HD

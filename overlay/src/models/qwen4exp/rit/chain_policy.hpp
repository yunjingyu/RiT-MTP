// RiT-MTP contributions. Copyright (c) 2026 BaireDon (yunjingyu)
// https://github.com/yunjingyu/RiT-MTP
// SPDX-License-Identifier: MIT
#pragma once
#include "basalt/core/draft_cum.hpp"
namespace basalt::core {
// A correction belongs to the draft at its own depth, never to an as yet uncomputed token.
// Leave the packed DraftRule layout intact. Negative 2 is specific to the solo MTP predictor.
DRAFT_CUM_HD inline float chain_acc(const DraftRule& r,int i,float p) {
    const float base=draft_cum_acc(DraftCumTable::Mtp,p);
    if (p>=.99f) return base;
    const float adj=base+r.correction[i<3?i:3][draft_bin(p)];
    return adj<.04f?.04f:adj>.96f?.96f:adj;
}
// On the synchronous R8 predictor cost[0] is reserved *after* skip_drafts()
// for the measured marginal cost of a new draft. cost[1..] retain the
// end-to-end fit. hist[15] is free in an eight-row R8 window.
DRAFT_CUM_HD inline float verify_delta(const DraftRule& r,int t) {
    return r.hist[15]>0.f ? r.hist[15] : r.cost[t+1]-r.cost[t];
}
DRAFT_CUM_HD inline bool worthwhile(float joint,float expected,float th,int t,const DraftRule& r){
    if(joint>=th)return true;
    // Do not extrapolate below the training support on the first proposal.
    // The accepted-prefix samples must price a partially verified chain.
    if(t==1 || r.hist[15]<=0.f)return false;
    const float dv=verify_delta(r,t);
    const float paid_fraction=dv/(dv+r.cost[0]);
    return joint>=th*paid_fraction && joint*r.cost[t]>=expected*dv;
}
DRAFT_CUM_HD inline bool chain_submit(const float* probs,int j,float th,const DraftRule& r){
    if(j<0||j>=kDraftRuleMax)return false;
    float joint=1.f,expected=1.f;
    for(int i=0;i<=j;i++){
        joint*=chain_acc(r,i,probs[i]);
        if(i<j)expected+=joint;
    }
    // All draft computation has already been paid for here.
    return worthwhile(joint,expected,th,j+1,r);
}
DRAFT_CUM_HD inline bool chain_compute(const volatile float* hist,float p,int j,float th,const DraftRule& r) {
    if(r.on!=-2.f)return draft_predict_next(hist,p,j,th,r);
    if(j<0||j+1>=kDraftRuleMax)return false;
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
    const float next=.50f*r.hist[j+1]+.25f*(p+conditional);
    const float delta=verify_delta(r,j+2)+r.cost[0];
    return joint*next*r.cost[j+2]>=expected*delta;
}
} // namespace

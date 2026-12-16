// RiT-MTP contributions. Copyright (c) 2026 BaireDon (yunjingyu)
// https://github.com/yunjingyu/RiT-MTP
// SPDX-License-Identifier: MIT
#include <algorithm>
#pragma once
#include "chain_policy.hpp"
#include "confidence.hpp"
namespace basalt::models::qwen4exp::serve {
struct ChainFeedback {
    struct Cell { int n=0; float residual=0; } cells[4][6];
    int offered[7]={}, tested[7]={}, correct[7]={};
    bool fresh=true;
    core::DraftRuleAdapt round_remainder{},draft_work{};
    float last_draft=0.f;
    int rounds=0;
    void paid(int rows,double time){
        if(rows>=1&&rows<=8&&last_draft>0.f&&time>last_draft){
            round_remainder.observe_ms(rows,time-last_draft);
            ++rounds;
        }
    }
    void drafted(int k,float ms){
        last_draft=0.f;
        if(k<1||k>7||ms<=0||ms>=20.f)return;
        last_draft=ms;
        draft_work.observe_ms(k,ms);
    }
    void prices(core::DraftRule& r)const{
        const double pooled=std::max(.01,double(r.cost[2]-r.cost[1]));
        // Until at least two sizes have enough measurements, retain
        // the old all-in slope, charging no additional draft surcharge.
        r.hist[15]=0.f;r.cost[0]=0.f;
        // Fit every sampled width. Requiring width 1 makes the estimator
        // self-disable when a prompt has a run of successful drafts.
        int nw=0,nd=0;
        for(int t=1;t<=8;t++){
            nw+=round_remainder.n[t]>=2.;
            nd+=draft_work.n[t]>=2.;
        }
        if(rounds<16||nw<2||nd<2)return;
        const double draft=std::clamp(draft_work.cost(2)-draft_work.cost(1),0.,pooled*.75);
        const double extra=round_remainder.cost(2)-round_remainder.cost(1);
        // Shrink the two noisy measurements towards the end-to-end fit.
        r.hist[15]=float(std::clamp(.5*(extra+pooled-draft),.25*pooled,1.25*pooled));
        r.cost[0]=float(draft);
    }
    int retained=0,retained_ok=0;
    void observe(const float* p,int n,int acc) {
        for(int i=0;i<n && i<7;i++){
            ++offered[i];
            if(i>acc)continue; // Later guesses were never tested against a valid prefix.
            ++tested[i];correct[i]+=int(i<acc);
            if(p[i]>=.99f)continue; // preserve the near-certain path for structured and repeated output
            auto& cell=cells[i<3?i:3][core::draft_bin(p[i])];
            ++cell.n;
            cell.residual+=float(i<acc)-core::draft_cum_acc(core::DraftCumTable::Mtp,p[i]);
        }
    }
    void fill(core::DraftRule& r) const {
        // The existing learned right/said ratio supplies the prior for each confidence cell.
        constexpr float mid[]={.15f,.4f,.6f,.775f,.9f,.97f};
        for(int i=0;i<4;i++)for(int k=0;k<6;k++){
            const auto& cell=cells[i][k];
            float prior=r.correction[i][k];
            const float bias=prior>0.f?mid[k]*prior-core::draft_cum_acc(core::DraftCumTable::Mtp,mid[k]):0.f;
            const float fitted=basalt::cost_fit::prior[i][k];
            r.correction[i][k]=(cell.residual+16.f*fitted+4.f*std::clamp(bias,-.15f,.15f))/(20.f+cell.n);
        }
        prices(r);
        r.on=-2.f;
    }
    void reset(){
        if(offered[0]){
            std::fprintf(stderr,"MTP retention %d of %d accepted\n",retained_ok,retained);
            std::fprintf(stderr,"MTP chain offered/tested/accepted");
            for(int j=0;j<7;j++)std::fprintf(stderr," %d/%d/%d",offered[j],tested[j],correct[j]);
            std::fprintf(stderr,"\n");
        }
        *this=ChainFeedback{};
    }
};
// qfn_solo is a single-slot, synchronous owner. No KV, prompt or ID is retained here.
inline thread_local ChainFeedback chain_feedback;
}

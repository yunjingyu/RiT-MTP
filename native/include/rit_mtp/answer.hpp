#pragma once
#include <array>
#include <numeric>
#include <stdexcept>
#include <vector>
#include "feedback.hpp"
namespace rit_mtp {
// All learnable fields stay immutable between publications. A slot advances
// only its outcome index and records observations. No token IDs persist.
struct Event {
    int history,n,hit;
    float p[7];
};
template<class Rule,class Adapt,class ChainFeedback>
struct AnswerBank {
  struct Snapshot {
    Rule plain,solo,grouped;
  };
    bool active=false,readonly=false;
    int context=0;
    float threshold=0;
    std::vector<Event> events;
    std::vector<std::array<Snapshot,3>> rules;
    // State for compiling the next answer. Only updated in publish().
    Adapt depth{};
    ChainFeedback labels{};
    void record(int& h,const float *p,int n,int hit){
        if(n<1 || n>7 || hit<0 || hit>n)throw std::logic_error("invalid MTP prefix");
        Event v{h,n,hit,{}};
        std::copy_n(p,n,v.p);
        events.push_back(v);
        h=1+(hit==n);
    }
    const Snapshot& snapshot(int group,int h) const {return rules.at(group).at(h);}
    // All callbacks run during initialisation or EOS. Decode only reads a snapshot.
    template<class Learner,class Gate,class Supply,class Apply>
    void publish(Learner& learner,ChainFeedback& chain_feedback,Gate& gate,Supply supply_cost,Apply apply_cost) {
    for(int j=0;j<7;j++){
        depth.attempts[j]*=.5f;depth.accepts[j]*=.5f;
    }
    for(auto& row:labels.cells)for(auto& c:row){
        int n=c.n/2;
        c.residual=n?c.residual*float(n)/float(c.n):0.f;
        c.n=n;
    }
    for(int i=0;i<6;i++){
        auto merge=[](ChainFeedback::Outcome& a,const ChainFeedback::Outcome& b){
            a.n=a.n/2+b.n;a.hits=a.hits/2+b.hits;
        };
        merge(labels.edge[i],chain_feedback.edge[i]);
        merge(labels.follow[i],chain_feedback.follow[i]);
    }
    double expected=0;
    int kept=0;
    for(const auto& v:events){
        context=v.history;
        if(!rules.empty() && rules[0][context].solo.on==-2.f){
            float reach=1.f;
            for(int i=0;i<v.n;++i){
                reach*=chain_acc(rules[0][context].solo,i,v.p[i]);
                if(reach<threshold){
                    ++chain_feedback.retained;
                    chain_feedback.retained_ok+=int(i<v.hit);
                }
            }
        }
        learner.observe(v.p,v.n,v.hit);
        labels.observe(v.p,v.n,v.hit);
        chain_feedback.observe(v.p,v.n,v.hit);
        for(int j=0;j<v.n && j<=v.hit;j++){
            depth.attempts[j]+=1.f;depth.accepts[j]+=float(j<v.hit);
        }
        double reach=1.;
        for(int i=0;i<v.n;++i){
            reach*=mtp_prior(v.p[i]);
            expected+=reach;
        }
        kept+=v.hit;
    }
    // No order-dependent EMA across unrelated prompts. One complete
    // answer is one observation for the next immutable threshold.
    gate.observe_expected(expected,kept);
    threshold=gate.th();
    for(int g=0;g<(int)rules.size();++g){
        Rule prior{};
        supply_cost(g,depth,prior);
        for(context=0;context<3;++context){
            auto& slot=rules[g][context];
            slot.plain=prior;
            learner.fill(slot.plain,depth);
            slot.grouped=slot.plain;
            labels.fill(slot.grouped);
            apply_cost(slot.grouped);
            slot.solo=slot.grouped;
            labels.calibrate(slot.solo);
        }
    }
    if(!events.empty())std::fprintf(stderr,"RiT EOS queued=%zu support=%llu threshold=%.4f\n",
        events.size(),(unsigned long long)std::accumulate(depth.attempts,depth.attempts+7,0.f),threshold);
    context=0;events.clear();
    }
};
}

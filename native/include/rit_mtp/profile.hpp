#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <istream>
#include <ostream>
#include <string>
#include "policy.hpp"

namespace rit_mtp {
// Keep the host's state layout. Legacy timestamps are only parsed for compatibility.
// New profiles carry confidence counts and leave the old timing fields at zero.
struct Profile {
    struct Cell { double said=0,right=0; std::uint64_t count=0; };
    Cell cells[3][4][6]{};
    double ms[rule_depths+2]{};
    std::uint64_t samples[rule_depths+2]{};
};

template<class State>
bool read_profile(std::istream& in,State& dest){
    State state{};
    std::string magic;
    if (!(in >> magic) || (magic!="RIT_RESIDUAL_V2" && magic!="BASALT_MTP_V1")) return false;
    const bool legacy=magic=="BASALT_MTP_V1";
    for(auto& context:state.cells)for(auto& depth:context)for(auto& cell:depth){
        if(!(in>>cell.said>>cell.right>>cell.count) || !std::isfinite(cell.said) ||
           !std::isfinite(cell.right) || cell.count>(1ULL<<55))return false;
        if(legacy){
            if(std::min(cell.said,cell.right)<0 || std::max(cell.said,cell.right)>1001)return false;
            // Convert the old discounted totals ONCE. The former running mass
            // from N observations was (1 - 0.999^N) / 0.001.
            double mass=-1000.0*std::expm1(double(cell.count)*std::log1p(-.001));
            double evidence=std::min(mass,128.);
            cell.said=mass>0 ? (cell.right-cell.said)*evidence/mass : 0.;
            cell.right=evidence;
        }
        if(cell.right<0 || cell.right>512.001 || std::abs(cell.said)>cell.right+1e-5)return false;
    }
    for (int i = 0; i <= rule_depths + 1; ++i)
        if (!(in >> state.ms[i] >> state.samples[i]) || !(state.ms[i] >= 0 && state.ms[i] < 50) ||
            state.samples[i] > (1ULL << 55) || (state.samples[i] > 0 && !state.ms[i])) return false;
    if (in >> magic) return false;
    dest=state;
    return true;
}

template<class State>
void write_profile(std::ostream& out,const State& data_){
        out << "RIT_RESIDUAL_V2\n" << std::setprecision(17);
        for (const auto& group : data_.cells)
            for (const auto& depth : group)
                for (const auto& c : depth) out << c.said << ' ' << c.right << ' ' << c.count << '\n';
        for (int i = 0; i <= rule_depths + 1; ++i) out << "0 0\n";
}

// The only supervised examples are the accepted prefix and its first rejection.
template<class State>
void observe(State& data_,int& history,bool readonly,bool& dirty_,const float* p,int n,int accepted){
    if(!p || n<=0 || accepted<0 || accepted>n){history=0;return;}
    if(!readonly){
        // Only the verified prefix and its first rejection are observable.
        for(int depth=0;depth<n && depth<=accepted;++depth){
            if(!std::isfinite(p[depth]))continue;
            double pred=std::clamp(double(p[depth]),0.,1.);
            auto& c=data_.cells[history][std::min(3,depth)][bin_index(float(pred))];
            double err=double(depth<accepted)-pred;
            // Bounded memory: discount on regime change, not every token.
            if(c.right>=512. || (c.right>=48. && std::abs(c.said)>0.20*c.right && err*c.said<-.40*c.right)){
                c.right*=.5;c.said*=.5;
            }
            c.said+=err;c.right+=1.;++c.count;dirty_=true;
        }
    }
    history=1+int(accepted==n);
}
template<class State,class Rule>
void fill(const State& data_,int history,Rule& r) {
    // Partial pooling: borrow other outcomes at the same depth/bin, then
    // shrink the context's own measured residual to the pooled estimate.
    constexpr double mid[]={.15,.4,.6,.775,.9,.97};
    for(int depth=0;depth<4;depth++)for(int bucket=0;bucket<6;bucket++){
        double sum=0., support=0.;
        for(int h=0;h<3;h++)if(h!=history){
            const auto& other=data_.cells[h][depth][bucket];
            sum+=other.said;support+=other.right;
        }
        const auto& c=data_.cells[history][depth][bucket];
        const double prior=sum/(support+32.);
        const double residual=(c.said+24.*prior)/(c.right+24.);
        // Keep the regular DraftRule multiplier ABI for the non-chain path.
        r.correction[depth][bucket]=float(std::clamp(1.+residual/mid[bucket],.15,1.85));
    }
}
} // namespace rit_mtp

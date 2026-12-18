#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include "policy.hpp"
#include "confidence.hpp"
namespace rit_mtp {
template<class Rule, class Adapt>
struct Feedback {
    struct Cell { int n=0; float residual=0; } cells[4][6];
    int offered[7]={}, tested[7]={}, correct[7]={};
    bool fresh=true;
    Adapt round_remainder{},draft_work{};
    float last_draft=0.f;
    int rounds=0;
    // Preserve host feedback layout.
    void drafted(int k,float ms){
        rounds=k;last_draft=(k>=1 && k<=7 && ms>0 && ms<20.f)?ms:0.f;
    }
    int retained=0,retained_ok=0;
    // Local labels at the edge of a chain. A label exists only when the
    // verifier reached that exact prefix. These never enter persistent counts.
    struct Outcome { int n=0,hits=0; void add(bool ok){ ++n;hits+=int(ok); } };
    Outcome edge[6],follow[6];
    int shadow=0,shadow_ok=0,corrections=0,recovered=0;
    void edge_result(const float* p,int i,bool ok){
        if(i<0||i>=7)return;
        edge[bin_index(p[i])].add(ok);
        ++shadow;shadow_ok+=int(ok);
        if(i>0) follow[bin_index(p[i-1])].add(ok);
    }
    // A tiny ring of verified token IDs. Correct only a varying column of a
    // periodic run when the same transition was verified at this stride.
    static constexpr int ring=128;
    int history[ring]={},seen=0;
    void append(int token){history[seen++&(ring-1)]=token;}
    int ago(int n)const{return history[(seen-n)&(ring-1)];}
    int repair(int* ids,int count){
        if(count<2)return count;
        for(int w=2;w<=8&&4*w<=seen;++w){
            int col=-1,delta=0;
            for(int i=0;i<w;++i){
                int step=ago(w-i)-ago(2*w-i);
                if((step && col>=0)||std::abs(step)>1 ||
                    ago(2*w-i)-ago(3*w-i)!=step || ago(3*w-i)-ago(4*w-i)!=step){
                    col=-1;break;
                }
                if(step){col=i;delta=step;}
            }
            if(col<0)continue;
            for(int i=0;i<count;i++){
                const int prev=i<w?ago(w-i):ids[i-w];
                const int pred=prev+(i%w==col?delta:0);
                if(pred==ids[i])continue;
                if(i==0||i%w!=col)break;
                for(int k=1;k+w<=std::min(seen,ring);k++){
                    if(ago(k+w)!=prev||ago(k)!=pred)continue;
                    ids[i]=pred;++corrections;
                    return i;
                }
                break;
            }
        }
        return count;
    }
    // Layout is private to a single R8 chain of at most seven drafts.
    // hist[8..13] and cost[9..14] are outside its usable depths and widths.
    void calibrate(Rule& r)const{
        if(r.on!=-2.f)return;
        r.hist[7]=-1.f;
        for(int j=0;j<6;++j){
            const auto& e=edge[j]; const auto& f=follow[j];
            // A handful of lucky guesses should not widen all later windows.
            // Use the lower score bound (one standard error, Wilson).
            r.hist[8+j]=e.n?(e.hits+.5f-sqrtf(.25f+float(e.hits)*(e.n-e.hits)/e.n))/(e.n+1.f):0.f;
            r.cost[9+j]=f.n?float(f.hits+1)/float(f.n+2):-1.f;
        }
    }
    void observe(const float* p,int n,int acc) {
        for(int i=0;i<n && i<7;i++){
            ++offered[i];
            if(i>acc)continue; // Later guesses were never tested against a valid prefix.
            ++tested[i];correct[i]+=int(i<acc);
            if(p[i]>=.99f)continue; // preserve the near-certain path for structured and repeated output
            auto& cell=cells[i<3?i:3][bin_index(p[i])];
            ++cell.n;
            cell.residual+=float(i<acc)-mtp_prior(p[i]);
        }
    }
    void fill(Rule& r) const {
        // Fuse long-run residual evidence with the local chain feedback.
        constexpr float mid[]={.15f,.4f,.6f,.775f,.9f,.97f};
        for(int i=0;i<4;i++)for(int k=0;k<6;k++){
            const auto& cell=cells[i][k];
            float prior=r.correction[i][k];
            const float bias=prior>0.f?mid[k]*prior-mtp_prior(mid[k]):0.f;
            const float fitted=cost_fit::prior[i][k];
            r.correction[i][k]=(cell.residual+10.f*fitted+10.f*std::clamp(bias,-.18f,.18f))/(20.f+cell.n);
        }

        r.on=-2.f;
    }
    void reset(){
        if(offered[0]){
            std::fprintf(stderr,"MTP edge label=%d/%d pattern=%d verified=%d\n",shadow_ok,shadow,corrections,recovered);
            std::fprintf(stderr,"MTP retention %d of %d accepted\n",retained_ok,retained);
            std::fprintf(stderr,"MTP chain offered/tested/accepted");
            for(int j=0;j<7;j++)std::fprintf(stderr," %d/%d/%d",offered[j],tested[j],correct[j]);
            std::fprintf(stderr,"\n");
        }
        *this=Feedback{};
    }
};
}

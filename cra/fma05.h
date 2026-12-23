#pragma once
#include "fma04.h"

namespace fast05 {
using namespace fast04;
constexpr int bias = 1+(L+1)*F;
constexpr int key = bias+L;
constexpr int query = key+2*F;
using Params = std::array<float,query+2*F>;

static Params controller(const char * path) {
    std::ifstream f(path,std::ios::binary);
    Params p;
    read(f,p.data(),p.size());
    check(f.peek()==EOF,"Unexpected FMA-05 size");
    for (float v:p) check(std::isfinite(v),"Nonfinite FMA-05 weights");
    return p;
}

struct ContentBasis : Basis {
    using Basis::Basis;

    float salience(const float * w,const Tokens & ids,int i) const {
        float s=dot(feature(ids[i]),w,F);
        if (i>0) s+=dot(feature(ids[i-1]),w+F,F);
        return s;
    }

    Vec recall(const Params & p,const Tokens & h,const Tokens & q) const {
        std::array<Vec,D> m{};
        for (int t=0;t<int(h.size());++t) {
            const int n=std::min(t,L);
            std::array<float,L+1> score{}; // Final entry is the null address.
            float a=p[0];
            for (int j=0;j<=n;++j) {
                a+=dot(feature(h[t-j]),p.data()+1+j*F,F);
                if (j>0) score[j-1]=p[bias+j-1]+salience(p.data()+key,h,t-j);
            }
            normalize(score.data(),n+1);
            Vec k{};
            for (int j=0;j<n;++j) {
                auto v=address(h[t-j-1]);
                for (int d=0;d<D;++d) k[d]+=score[j]*v[d];
            }
            const float g=1/(1+std::exp(-std::clamp(a,-60.f,60.f)));
            auto value=address(h[t]);
            for (int i=0;i<D;++i) {
                const float delta=g*(value[i]-dot(m[i].data(),k.data(),D));
                for (int d=0;d<D;++d) m[i][d]+=delta*k[d];
            }
        }
        std::vector<float> u(q.size()+1,0.f);
        for (int i=0;i<int(q.size());++i) u[i]=salience(p.data()+query,q,i);
        normalize(u.data(),int(u.size()));
        Vec r{},y{};
        for (size_t i=0;i<q.size();++i) {
            auto v=address(q[i]);
            for (int d=0;d<D;++d) r[d]+=u[i]*v[d];
        }
        for (int d=0;d<D;++d) y[d]=dot(m[d].data(),r.data(),D);
        return y;
    }
};
} // namespace fast05

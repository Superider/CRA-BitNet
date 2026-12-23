#pragma once
#include <array>
#include <cmath>

// Single-slot diagnostic. The token basis is generated from a verified local checkpoint.
namespace fast04 {
constexpr int D=64, F=128, L=8, P=1+(L+1)*F+L+F;
using Vec = std::array<float,D>;
using Weights = std::array<float,P>;

static float dot(const float * a, const float * b, int n) {
    float s=0;
    for (int i=0;i<n;++i) s+=a[i]*b[i];
    return s;
}

static void normalize(float * a, int n) {
    float peak=*std::max_element(a,a+n);
    float sum=0;
    for (int i=0;i<n;++i) sum+=(a[i]=std::exp(a[i]-peak));
    for (int i=0;i<n;++i) a[i]/=sum;
}

template<class T>
static void read(std::ifstream & f,T * data,size_t count) {
    check(bool(f.read(reinterpret_cast<char *>(data),sizeof(T)*count)),"Truncated FMA-04 data");
}

static Weights load(const char * path) {
    std::ifstream f(path,std::ios::binary);
    Weights w;
    read(f,w.data(),P);
    check(f.peek()==EOF,"Unexpected controller size");
    for (float value:w) check(std::isfinite(value),"Invalid controller");
    normalize(w.data()+P-F-L,L);
    return w;
}

struct Basis {
    std::vector<float> x,code;
    const float * feature(int id) const { return x.data()+size_t(id)*F; }
    const float * address(int id) const { return code.data()+size_t(id)*D; }

    Basis(const char * path,int vocab) {
        std::ifstream f(path,std::ios::binary);
        int32_t dims[4];
        read(f,dims,4);
        check(dims[0]==vocab && dims[1]==F && dims[2]==D && dims[3]==L,"Basis shape");
        x.resize(size_t(vocab)*F);
        code.resize(size_t(vocab)*D);
        read(f,x.data(),x.size());
        read(f,code.data(),code.size());
        check(f.peek()==EOF,"Unexpected basis size");
    }

    Vec recall(const Weights & p,const Tokens & h,const Tokens & q) const {
        std::array<Vec,D> m{};
        for (int t=0;t<int(h.size());++t) {
            Vec key{};
            float a=p[0];
            for (int j=0;j<=std::min(t,L);++j) {
                a+=dot(feature(h[t-j]),p.data()+1+j*F,F);
                if (j>0) {
                    auto k=address(h[t-j]);
                    for (int d=0;d<D;++d) key[d]+=p[P-F-L+j-1]*k[d];
                }
            }
            const float gate=1/(1+std::exp(-std::clamp(a,-60.f,60.f)));
            auto value=address(h[t]);
            for (int i=0;i<D;++i) {
                const float delta=gate*(value[i]-dot(m[i].data(),key.data(),D));
                for (int d=0;d<D;++d) m[i][d]+=delta*key[d];
            }
        }
        std::vector<float> score(q.size());
        for (size_t i=0;i<q.size();++i) score[i]=dot(feature(q[i]),p.data()+P-F,F);
        normalize(score.data(),int(q.size()));
        Vec r{},y{};
        for (size_t i=0;i<q.size();++i) {
            auto v=address(q[i]);
            for (int d=0;d<D;++d) r[d]+=score[i]*v[d];
        }
        for (int d=0;d<D;++d) y[d]=dot(m[d].data(),r.data(),D);
        return y;
    }
};

static Tokens take(int n,int vocab) {
    Tokens ids(n);
    for (auto & id:ids) check(bool(std::cin>>id) && id>=0 && id<vocab,"Bad token");
    return ids;
}

template<class Table, class Loader>
static void run(llama_context * ctx,const llama_vocab * vocab,const char * basis,
                const char * initial,const char * trained,Loader loader) {
    const int nv=llama_vocab_n_tokens(vocab);
    Table b(basis,nv);
    const auto init=loader(initial), learned=loader(trained);
    auto mem=llama_get_memory(ctx);
    int nh,nq,steps;
    while (std::cin>>nh>>nq>>steps) {
        check(nh>=0 && nh<=65536 && nq>0 && nq<=248 && (steps==1 || steps==8),"Probe size");
        auto h=take(nh,nv), q=take(nq,nv);
        llama_memory_clear(mem,true);
        check(llama_memory_seq_pos_max(mem,0)==-1,"KV clear failed");
        auto p=forward(ctx,q.data(),nq);
        std::vector<float> base(p,p+nv), scores(nv), add(nv);
        const auto bare=best(base.data(),nv);
        for (int arm=0;arm<4;++arm) {
            const auto start=Clock::now();
            Vec y{};
            if (arm) y=b.recall(arm==1 ? init : learned,arm==3 ? Tokens{} : h,q);
            for (int j=0;j<nv;++j) {
                add[j]=dot(y.data(),b.address(j),D);
                scores[j]=base[j]+48.f*add[j];
            }
            const auto elapsed=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            auto token=best(scores.data(),nv);
            if (arm==3) check(scores==base && token==bare,"Zero-state mismatch");
            std::cout<<"ANSWER "<<arm<<" "<<best(add.data(),nv)<<" "<<elapsed;
            for (int i=0;i<(arm==3 ? 1 : steps);++i) {
                auto piece=fma_piece(vocab,token);
                std::cout<<" "<<token<<":";
                for (unsigned char c:piece)
                    std::cout<<"0123456789abcdef"[c>>4]<<"0123456789abcdef"[c&15];
                if (arm==3 || i+1==steps || llama_vocab_is_eog(vocab,token)) break;
                token=best(forward(ctx,&token,1),nv);
            }
            std::cout<<std::endl;
            check(llama_memory_seq_rm(mem,0,nq,-1) && llama_memory_seq_pos_max(mem,0)==nq-1,"Rollback");
        }
        llama_memory_clear(mem,true);
    }
}
} // namespace fast04

// FMA-01. Each query is a temporary continuation of a shared prefix.
static Tokens fma_input(const llama_vocab * vocab, bool bos) {
    std::string hex, text;
    check(bool(std::cin >> hex) && hex.size()%2 == 0, "Invalid FMA input");
    for (size_t i=0; i<hex.size(); i+=2) {
        text.push_back(char(std::stoi(hex.substr(i,2), nullptr, 16)));
    }
    Tokens ids(text.size()+4);
    int n=llama_tokenize(vocab,text.data(),int(text.size()),ids.data(),int(ids.size()),bos,false);
    check(n>0 && n<=int(ids.size()),"FMA tokenization");
    ids.resize(n);
    return ids;
}

#include "fma_select.h"

static void fma_run(llama_context * ctx, const llama_vocab * vocab, int steps, bool compact, bool revision, bool buried, bool selection) {
    auto memory = llama_get_memory(ctx);
    auto header = selection ? fma_history(vocab) : fma_input(vocab,true);
    auto noise = selection ? Tokens{} : fma_input(vocab,false);
    Tokens correction;
    if (revision) correction=fma_input(vocab,false);
    std::vector<Tokens> questions;
    int count = 0;
    std::cin >> count;
    check(count>0 && count<=1000,"FMA question count");
    for (int i=0;i<count;++i) questions.push_back(fma_input(vocab,false));
    auto range = [&](int length) {
        check(llama_memory_seq_pos_max(memory,0)==length-1,"Unexpected KV end");
        if (length>0) check(llama_memory_seq_pos_min(memory,0)==0,"Unexpected KV start");
    };
    auto clear = [&]() {
        llama_memory_clear(memory,true);
        range(0);
    };
    auto trim = [&](int length) {
        check(llama_memory_seq_rm(memory,0,length,-1),"KV trim failed");
        range(length);
    };
    auto probe = [&](const char * stage,int depth,bool replay,Tokens * fresh=nullptr) {
        for (int i=0;i<count;++i) {
            auto & q=questions[i];
            auto start=Clock::now();
            Tokens selected;
            std::vector<int> positions;
            if (selection && compact) {
                selected=fma_select(vocab,header,q,positions);
                fresh=&selected;
                depth=int(selected.size());
            }
            check(depth+q.size()+steps<=llama_n_ctx(ctx),"FMA context overflow");
            if (fresh) {
                clear();
                forward(ctx,fresh->data(),int(fresh->size()));
            }
            Tokens all;
            if (replay) {
                all=header;
                all.insert(all.end(),q.begin(),q.end());
            }
            std::string answer;
            Tokens output;
            float * logits=nullptr;
            for(int j=0;j<steps;++j) {
                if (replay) {
                    clear();
                    logits=forward(ctx,all.data(),int(all.size()));
                } else if (j==0) {
                    range(depth);
                    logits=forward(ctx,q.data(),int(q.size()));
                } else {
                    logits=forward(ctx,&output.back(),1);
                }
                auto id=best(logits,llama_vocab_n_tokens(vocab));
                output.push_back(id);
                if (replay) all.push_back(id);
                if (llama_vocab_is_eog(vocab,id)) break;
                char buf[4096];
                int len=llama_token_to_piece(vocab,id,buf,sizeof(buf),0,false);
                check(len>=0,"FMA token piece");
                answer.append(buf,len);
            }
            if (replay || fresh) {
                clear();
                llama_synchronize(ctx);
            } else {
                trim(depth);
            }
            const double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            if (!positions.empty()) {
                std::cout<<"PICK";
                for (int j:positions) std::cout<<" "<<j;
                std::cout<<std::endl;
            }
            std::cout<<"PROBE "<<stage<<" "<<depth<<" "<<i<<" "<<q.size()<<" "<<ms<<" ";
            for (unsigned char b:answer) {
                std::cout<<"0123456789abcdef"[b>>4]<<"0123456789abcdef"[b&15];
            }
            std::cout<<"-";
            for (auto id:output) std::cout<<" "<<id;
            std::cout<<std::endl;
        }
    };
    clear();
    const int live=int(header.size());
    if (selection) {
        check(live>1 && live<=4096 && header.front()==llama_vocab_bos(vocab),"Expected BOS");
        std::cout<<"HISTORY";
        for (auto id:header) std::cout<<" "<<id;
        std::cout<<std::endl;
        if (!compact) {
            check(live+steps<int(llama_n_ctx(ctx)),"History overflow");
            forward(ctx,header.data(),live);
        }
        probe(compact ? "auto" : "full",live,false);
        return;
    }
    check(live<512 && live<int(llama_n_ctx(ctx)),"FMA header");
    std::cout<<"HEADER";
    for (auto id:header) std::cout<<" "<<id;
    std::cout<<std::endl;
    if (revision) {
        // Same token multiset, with the update either at offset 512 or at the end.
        const int fill=1536-live-int(correction.size());
        const int before=buried ? 512-live : fill;
        check(fill>=before && before>=0 && fill<=int(noise.size()),"Revision size");
        Tokens history=header;
        history.insert(history.end(),noise.begin(),noise.begin()+before);
        history.insert(history.end(),correction.begin(),correction.end());
        history.insert(history.end(),noise.begin()+before,noise.begin()+fill);
        check(history.size()==1536 && llama_vocab_bos(vocab)==header.front(),"Revision history");
        std::cout<<"UPDATE "<<live+before<<" "<<correction.size()<<std::endl;
        auto view = [&](const char * stage,Tokens ids) {
            const int size=int(ids.size());
            check(!compact || size<=192,"Working state overflow");
            std::cout<<"VIEW "<<stage;
            for (auto id:ids) std::cout<<" "<<id;
            std::cout<<std::endl;
            clear();
            if (!compact) {
                auto start=Clock::now();
                forward(ctx,ids.data(),size);
                std::cout<<"PREFILL "<<std::chrono::duration<double,std::milli>(Clock::now()-start).count()<<std::endl;
            }
            probe(stage,size,false,compact ? &ids : nullptr);
            clear();
        };
        if (!compact) {
            view("full",history);
            return;
        }
        view("initial",header);
        Tokens recent{header.front()};
        recent.insert(recent.end(),history.end()-191,history.end());
        view("recent",recent);
        Tokens edges(history.begin(),history.begin()+96);
        edges.insert(edges.end(),history.end()-96,history.end());
        view("edges",edges);
        Tokens marked=header;
        marked.insert(marked.end(),correction.begin(),correction.end());
        view("marked",marked);
        return;
    }
    forward(ctx,header.data(),live);
    probe("short",live,false);
    if (compact) {
        clear();
        probe("replay",live,true);
        return;
    }
    int depth=live;
    for (int next:{512,1536,3072,3968}) {
        check(next-live<=int(noise.size()),"FMA filler too short");
        auto start=Clock::now();
        forward(ctx,noise.data()+depth-live,next-depth);
        range(next);
        std::cout<<"EXTEND "<<depth<<" "<<next<<" "
                 <<std::chrono::duration<double,std::milli>(Clock::now()-start).count()<<std::endl;
        depth=next;
        probe("full",depth,false);
    }
    trim(live);
    probe("trim",live,false);
    clear();
    auto bos=llama_vocab_bos(vocab);
    check(bos==header.front(),"Expected initial BOS");
    forward(ctx,&bos,1);
    probe("empty",1,false);
    clear();
}

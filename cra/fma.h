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

static void fma_run(llama_context * ctx, const llama_vocab * vocab, int steps, bool compact) {
    auto memory = llama_get_memory(ctx);
    auto header = fma_input(vocab,true);
    auto noise = fma_input(vocab,false);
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
    auto probe = [&](const char * stage,int depth,bool replay) {
        for (int i=0;i<count;++i) {
            auto & q=questions[i];
            check(depth+q.size()+steps<=llama_n_ctx(ctx),"FMA context overflow");
            auto start=Clock::now();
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
            if (replay) {
                clear();
                llama_synchronize(ctx);
            } else {
                trim(depth);
            }
            const double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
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
    check(live<512 && live<int(llama_n_ctx(ctx)),"FMA header");
    std::cout<<"HEADER";
    for (auto id:header) std::cout<<" "<<id;
    std::cout<<std::endl;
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

// CPU preprocessing at the inference boundary. No model-specific vocabulary IDs.
#include <map>
#include <set>

static std::string fma_piece(const llama_vocab * vocab, llama_token id) {
    char buf[4096];
    int n = llama_token_to_piece(vocab,id,buf,sizeof(buf),0,false);
    check(n>=0,"Invalid history piece");
    return std::string(buf,n);
}

static std::set<std::string> fma_words(const std::string & text) {
    std::set<std::string> result;
    std::string word;
    for (unsigned char c : text+" ") {
        if (c>='A' && c<='Z') c += 'a'-'A';
        if (c>='a' && c<='z') word += char(c);
        else {
            if (word.size()>=3) result.insert(word);
            word.clear();
        }
    }
    return result;
}

static Tokens fma_select(const llama_vocab * vocab, const Tokens & history, const Tokens & query,
                         std::vector<int> & positions) {
    struct Line {
        int start, end;
        std::set<std::string> words;
        double score;
    };
    std::string text;
    for (auto id:query) text += fma_piece(vocab,id);
    auto terms = fma_words(text);
    text.clear();
    std::vector<Line> lines;
    std::map<std::set<std::string>,int> counts;
    std::map<std::string,int> frequency;
    const int size = int(history.size());
    int start = 1;
    for (int i=1; i<size; ++i) {
        auto piece = fma_piece(vocab,history[i]);
        text += piece;
        if (piece.find('\n')==std::string::npos && i+1<size) continue;
        auto words = fma_words(text);
        ++counts[words];
        for (auto & w:words) ++frequency[w];
        lines.push_back({start,i+1,words,0.0});
        text.clear();
        start=i+1;
    }
    for (auto & line:lines) {
        for (auto & w:line.words) {
            if (terms.count(w)) line.score += 1.0/frequency.at(w);
        }
        if (counts.at(line.words)>3) line.score=0;
        if (line.start==1) line.score=1e9;
    }
    std::sort(lines.begin(),lines.end(),[](const Line & a,const Line & b) {
        return a.score==b.score ? a.start>b.start : a.score>b.score;
    });
    positions.push_back(0);
    for (auto & line:lines) {
        if (line.score<=0 || positions.size()+size_t(line.end-line.start)>192) continue;
        for (int j=line.start;j<line.end;++j) positions.push_back(j);
    }
    std::sort(positions.begin(),positions.end());
    Tokens selected;
    for (int j:positions) selected.push_back(history[j]);
    return selected;
}

static Tokens fma_history(const llama_vocab * vocab) {
    std::string mode;
    std::cin >> mode;
    if (mode=="text") return fma_input(vocab,true);
    int n=0;
    std::cin >> n;
    check(mode=="ids" && n>1 && n<=4096,"Invalid history");
    Tokens ids(n);
    for (auto & id:ids) {
        check(bool(std::cin >> id) && id>=0 && id<llama_vocab_n_tokens(vocab),"Invalid token ID");
    }
    return ids;
}

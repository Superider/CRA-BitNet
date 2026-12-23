// Single-GPU causal completion and deterministic A/B probe for the supported checkpoint.
#include "llama.h"
#include "observer.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#    include <fcntl.h>
#    include <io.h>
#endif

using Clock  = std::chrono::steady_clock;
using Tokens = std::vector<llama_token>;

static void check(bool ok, const char * msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

static Tokens tokenize(const llama_vocab * vocab, const std::string & text) {
    Tokens ids(4096);
    int    n = llama_tokenize(vocab, text.data(), int(text.size()), ids.data(), int(ids.size()), true, false);
    check(n > 0 && n <= 4096, "Expected 1-4096 prompt tokens");
    ids.resize(n);
    return ids;
}

static float * forward(llama_context * ctx, llama_token * ids, int n) {
    for (int i = 0; i < n; i += 32) {
        check(!llama_decode(ctx, llama_batch_get_one(ids + i, std::min(32, n - i))), "Decode failed");
    }
    auto logits = llama_get_logits_ith(ctx, -1);
    check(logits != nullptr, "No logits");
    return logits;
}

static llama_token best(float * p, int nv) {
    return llama_token(std::max_element(p, p + nv) - p);
}

#include "fma.h"
#include "fma05.h"

static void generate(llama_context * ctx, const llama_vocab * vocab, int steps) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::string text(std::istreambuf_iterator<char>(std::cin), {});
    auto        ids = tokenize(vocab, text);
    check(ids.size() + steps <= llama_n_ctx(ctx), "Reduce prompt length or requested token count");
    float * p = forward(ctx, ids.data(), int(ids.size()));
    for (int i = 0; i < steps; ++i) {
        auto token = best(p, llama_vocab_n_tokens(vocab));
        if (llama_vocab_is_eog(vocab, token)) {
            break;
        }
        char piece[4096];
        int  n = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, false);
        check(n >= 0, "Invalid token piece");
        std::cout.write(piece, n).flush();
        if (i + 1 < steps) {
            p = forward(ctx, &token, 1);
        }
    }
}

static void benchmark(llama_context *     ctx,
                      const llama_vocab * vocab,
                      int                 steps,
                      int                 rounds,
                      const char *        output,
                      bool                longer,
                      int                 prefix) {
    const int     nv = llama_vocab_n_tokens(vocab);
    std::ofstream file(output, std::ios::binary);
    check(bool(file), "Cannot open logit file");
    std::vector<Tokens> prompts;
    if (prefix > 0) {
        check(prefix + int64_t(steps) <= llama_n_ctx(ctx), "Validation exceeds context");
        std::string text(std::istreambuf_iterator<char>(std::cin), {});
        check(!text.empty() && text.size() <= 65536, "Invalid validation text");
        Tokens ids(65536);
        const int count = llama_tokenize(vocab, text.data(), int(text.size()), ids.data(), int(ids.size()), true, false);
        check(count >= prefix, "Validation prefix too short");
        ids.resize(prefix);
        prompts.push_back(ids);
    } else if (longer) {
        std::string code;
        for (int k = 0; k < 30; ++k) {
            code += "int tag_" + std::to_string(k) + " = " + std::to_string(k * 7) + ";\n";
        }
        auto ids = tokenize(vocab, code);
        check(ids.size() >= 128, "Unexpected tokenization");
        ids.resize(128);
        prompts.push_back(ids);
    } else {
        for (const char * prompt : { "The capital of France is", "def add(a, b):\n    return ",
                                     "const int Raven = 731;\nconst int Copy = Raven;\n// Copy is ",
                                     "When the controller loses communication with the PLC, the operator should" }) {
            prompts.push_back(tokenize(vocab, prompt));
        }
    }
    // Correctness pass doubles as warm-up. Keep all file and logit copies out of timing.
    std::vector<Tokens> reference;
    for (int r = -1; r < rounds; ++r) {
        for (size_t j = 0; j < prompts.size(); ++j) {
            auto & ids = prompts[j];
            llama_memory_clear(llama_get_memory(ctx), true);
            Tokens predictions(steps + 1);
            auto   start   = Clock::now();
            auto   p       = forward(ctx, ids.data(), int(ids.size()));
            predictions[0] = best(p, nv);
            auto middle    = Clock::now();
            if (r < 0) {
                file.write(reinterpret_cast<char *>(p), nv * sizeof(float));
            }
            for (int i = 0; i < steps; ++i) {
                p                  = forward(ctx, &predictions[i], 1);
                predictions[i + 1] = best(p, nv);
                if (r < 0) {
                    file.write(reinterpret_cast<char *>(p), nv * sizeof(float));
                }
            }
            auto end = Clock::now();
            if (r < 0) {
                reference.push_back(predictions);
                continue;
            }
            check(predictions == reference[j], "Greedy output changed across repetitions");
            printf("%d,%zu,%zu,%.5f,%.5f,", r, j, ids.size(),
                   std::chrono::duration<double, std::milli>(middle - start).count(),
                   std::chrono::duration<double, std::milli>(end - middle).count() / steps);
            for (auto id : predictions) {
                printf("%d ", id);
            }
            puts("");
        }
    }
    file.close();
    check(bool(file), "Failed writing logit file");
}

int main(int argc, char ** argv) try {
    const char * adapter_path = nullptr;
    if (argc >= 6 && std::string(argv[argc - 2]) == "--adapter") {
        adapter_path = argv[argc - 1];
        argc -= 2;
    }
    const bool revision = argc == 5 && (std::string(argv[1]) == "buried" || std::string(argv[1]) == "late");
    const bool content = argc == 7 && std::string(argv[1]) == "fast05";
    const bool fast = content || (argc == 7 && std::string(argv[1]) == "fast04");
    const bool tokenize_only = argc == 4 && std::string(argv[1]) == "encode";
    const bool selection = argc == 5 && std::string(argv[1]) == "select";
    const bool focus = selection || revision || (argc == 5 && std::string(argv[1]) == "focus");
    const bool keys = argc == 5 && std::string(argv[1]) == "keys";
    const bool qualify = argc == 4 && std::string(argv[1]) == "qualify";
    const bool survey = qualify || (argc == 4 && std::string(argv[1]) == "survey");
    const bool observe = argc == 7 && std::string(argv[1]) == "observe";
    const bool validate = argc == 7 && std::string(argv[1]) == "validate";
    const bool probe = validate || observe || (argc == 6 && std::string(argv[1]) == "bench");
    check(fast || tokenize_only || focus || keys || survey || probe || (argc == 4 && std::string(argv[1]) == "generate"), "Use python cra/run.py or cra/bench.py");
    int steps = std::stoi(argv[3]);
    check(steps > 0 && steps <= 1024, "Expected 1-1024 steps");
    llama_backend_init();
    check(llama_supports_gpu_offload(), "No CUDA device available");
    llama_model_kv_override kv[2]{};
    kv[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
    std::strcpy(kv[0].key, "tokenizer.ggml.pre");
    std::strcpy(kv[0].val_str, "llama-bpe");
    auto mp         = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
    mp.use_mmap     = false;
    mp.kv_overrides = std::getenv("CRA_EMBEDDED_TOKENIZER") ? nullptr : kv;
    using Model     = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
    Model model(llama_model_load_from_file(argv[2], mp), llama_model_free);
    check(model != nullptr, "Failed to load model");
    char arch[64] = {};
    check(llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof(arch)) > 0 &&
          (std::strcmp(arch, "bitnet") == 0 || std::strcmp(arch, "bitnet-b1.58") == 0), "Expected BitNet");
    auto vocab = llama_model_get_vocab(model.get());
    check(vocab && llama_vocab_n_tokens(vocab) > 0, "Missing vocabulary");
    if (tokenize_only) {
        std::string hex;
        std::cout << "VOCAB " << llama_vocab_n_tokens(vocab) << std::endl;
        while (std::cin >> hex) {
            check(hex.size()%2==0,"Invalid bytes");
            std::string text;
            for (size_t i=0;i<hex.size();i+=2) text += char(std::stoi(hex.substr(i,2),nullptr,16));
            auto encoded=tokenize(vocab,text);
            check(encoded.front()==llama_vocab_bos(vocab),"Expected BOS");
            std::cout << "TOKENS";
            for (auto id:encoded) std::cout << " " << id;
            std::cout << std::endl;
        }
        model.reset();
        llama_backend_free();
        return 0;
    }
    auto cp      = llama_context_default_params();
    cp.n_threads = cp.n_threads_batch = 8;
    cp.n_ctx                          = std::min(4096, llama_model_n_ctx_train(model.get()));
    if (fast) {
        check(cp.n_ctx>=256,"FMA-04 requires 256 tokens");
        cp.n_ctx=256;
    }
    if (focus) {
        const int limit=std::stoi(argv[4]);
        check((limit==256 || limit==4096) && limit<=int(cp.n_ctx),"Invalid FMA context");
        cp.n_ctx=limit;
    }
    check(cp.n_ctx >= 32, "Expected at least 32 context tokens");
    cp.n_batch = cp.n_ubatch = 32;
    cp.n_seq_max             = 1;
    cp.offload_kqv           = true;
    CraObserver observer;
    if (keys || observe) {
        observer.key_only = keys;
        observer.out.open(keys ? argv[4] : argv[6], std::ios::binary);
        check(bool(observer.out), "Cannot open trace file");
        cp.cb_eval = CraObserver::eval;
        cp.cb_eval_user_data = &observer;
    }
    using Context            = std::unique_ptr<llama_context, decltype(&llama_free)>;
    Context ctx(llama_init_from_model(model.get(), cp), llama_free);
    check(bool(ctx), "Failed to allocate context");
    if (adapter_path) {
        auto * adapter = llama_adapter_lora_init(model.get(), adapter_path);
        check(adapter != nullptr, "Cannot load LoRA");
        float scale = 1.0f;
        check(llama_set_adapters_lora(ctx.get(), &adapter, 1, &scale) == 0, "Cannot activate LoRA");
    }
    if (content) {
        fast04::run<fast05::ContentBasis>(ctx.get(),vocab,argv[4],argv[5],argv[6],fast05::controller);
    } else if (fast) {
        fast04::run<fast04::Basis>(ctx.get(),vocab,argv[4],argv[5],argv[6],fast04::load);
    } else if (focus) {
        fma_run(ctx.get(),vocab,steps,cp.n_ctx==256,revision,std::string(argv[1])=="buried",selection);
    } else if (survey || keys) {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (qualify && !line.empty() && line.back() == '\r') line.pop_back();
            auto ids = tokenize(vocab, qualify ? "Human: " + line + " Give only the short answer.\n\nBITNETAssistant:" : line);
            check(!line.empty() && (qualify ? ids.size() + steps <= llama_n_ctx(ctx.get()) : ids.size() <= 32),
                  "Survey prompt exceeds limit");
            std::string answer;
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            auto p = forward(ctx.get(), ids.data(), int(ids.size()));
            std::cout << "IDS";
            for (int i = 0; i < (keys ? 1 : steps); ++i) {
                auto id = best(p, llama_vocab_n_tokens(vocab));
                char piece[4096];
                const int n = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, false);
                check(n >= 0, "Invalid token piece");
                std::cout << " " << id << ":";
                for (int b = 0; b < n; ++b) {
                    const unsigned byte = (unsigned char) piece[b];
                    std::cout << "0123456789abcdef"[byte >> 4] << "0123456789abcdef"[byte & 15];
                }
                if (qualify) {
                    answer.append(piece, n);
                    const auto first = answer.find_first_not_of(" \t\r\n");
                    if (first != std::string::npos && (answer.find_first_of("\r\n", first) != std::string::npos ||
                        answer.find(". ", first) != std::string::npos || answer.find(".\t", first) != std::string::npos)) {
                        break;
                    }
                }
                if (keys || llama_vocab_is_eog(vocab, id) || i + 1 == steps) {
                    break;
                }
                p = forward(ctx.get(), &id, 1);
            }
            std::cout << std::endl;
        }
    } else if (probe) {
        check(std::stoi(argv[4]) > 0, "Expected at least one repetition");
        const int prefix = validate ? std::stoi(argv[6]) : 0;
        check(!validate || prefix > 0, "Expected positive prefix length");
        benchmark(ctx.get(), vocab, steps, std::stoi(argv[4]), argv[5], std::getenv("CRA_LONG") != nullptr, prefix);
    } else {
        generate(ctx.get(), vocab, steps);
    }
    if (observe || keys) {
        observer.out.close();
        check(!observer.invalid && bool(observer.out), "Invalid projection trace");
    }
    ctx.reset();
    model.reset();
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "CRA-BitNet: %s\n", e.what());
    return 1;
}

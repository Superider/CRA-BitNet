#pragma once
#include "common.cuh"

// A single slot scoped to one serial graph evaluation. No cross-token state.
// Allocate these before any per-projection scratch (CUDA pool frees in LIFO order).
struct cra_workspace {
    ggml_cuda_pool_alloc<short> table;
    ggml_cuda_pool_alloc<float> scales;
    const ggml_tensor * input = nullptr;
    int groups = 0;
    int calls[2] = {};
    int hits[2] = {};
    bool trace = false;
    ~cra_workspace() {
        if (trace && (calls[0] || calls[1])) {
            fprintf(stderr, "CRA_STATS ffn=%d/%d qkv=%d/%d\n", hits[0], calls[0], hits[1], calls[1]);
        }
    }
};

bool cra_project(ggml_backend_cuda_context & ctx, ggml_tensor * dst, cra_workspace & work, int mask);

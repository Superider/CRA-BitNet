// Compile with nvcc -std=c++17 -arch=sm_61 cra/check_prompt.cu -o build-cra/check_prompt.exe
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "../ggml/src/ggml-cuda/cra5.cuh"

static void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

template <typename T>
struct Buffer {
    T * p = nullptr;
    explicit Buffer(size_t count) { check(cudaMalloc(&p, count * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer &) = delete;
    Buffer & operator=(const Buffer &) = delete;
};

int main() {
    std::mt19937 rng(2026);
    constexpr int m = 64;
    size_t compared = 0;
    for (int k : {2560, 6912}) {
        const int groups = (k + 4) / 5;
        std::vector<uint8_t> bytes(m * groups);
        std::vector<int8_t> x(32 * k);
        std::vector<float> scales(32);
        for (auto & b : bytes) { b = rng() % 243; }
        for (auto & v : x) { v = int(rng() % 256) - 128; }
        for (int i = 0; i < 32; ++i) { scales[i] = i == 13 ? 0.0f : (i + 1) * 0.375f; }
        const float ws = 0.03125f;
        Buffer<uint8_t> codes(bytes.size() + 32);
        Buffer<int8_t> acts(x.size());
        Buffer<short> table(32 * groups * 124);
        Buffer<float> scale(32), out(32 * m);
        check(cudaMemcpy(codes.p, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(codes.p + bytes.size(), &ws, sizeof(ws), cudaMemcpyHostToDevice));
        check(cudaMemcpy(acts.p, x.data(), x.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(scale.p, scales.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));
        for (int n = 1; n <= 32; ++n) {
            std::vector<float> ref(m * n), got(m * n);
            const size_t size = ref.size() * sizeof(float);
            cra_tables<124><<<dim3(groups, n), 128>>>(acts.p, table.p, k, groups);
            cra_dot<124><<<dim3(m / 8, n), 256>>>(codes.p, table.p, scale.p, out.p, groups, m,
                                                 reinterpret_cast<const float *>(codes.p + bytes.size()));
            check(cudaMemcpy(ref.data(), out.p, size, cudaMemcpyDeviceToHost));
            check(cudaMemset(out.p, 0xff, size));
            cra_build_tables<124>(0, acts.p, table.p, k, groups, n);
            cra_apply<124>(0, codes.p, table.p, scale.p, out.p, groups, m, n);
            check(cudaMemcpy(got.data(), out.p, size, cudaMemcpyDeviceToHost));
            if (ref != got) {
                std::fprintf(stderr, "Mismatch K=%d N=%d\n", k, n);
                return 1;
            }
            compared += ref.size();
        }
    }
    std::printf("Maximum tile %d, %zu values equal for both K widths, N=1..32\n",
                cra_prompt_width(32), compared);
}

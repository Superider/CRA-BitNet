#include "i2s.cuh"
#include "cra5.cuh"
#include "cra-reuse.cuh"

#include <cstdlib>

template <int stride>
static void cra_run(ggml_backend_cuda_context & ctx,
                    const uint8_t *             weights,
                    const int8_t *              acts,
                    const float *               scales,
                    float *                     dst,
                    int                         k,
                    int                         m,
                    int                         n) {
    const int                   groups = (k + 4) / 5;
    ggml_cuda_pool_alloc<short> table(ctx.pool(), size_t(n) * groups * stride);
    cra_build_tables<stride>(ctx.stream(), acts, table.get(), k, groups, n);
    cra_apply<stride>(ctx.stream(), weights, table.get(), scales, dst, groups, m, n);
}

static constexpr int I2S_QK = 128;

static int ggml_cuda_i2s_mode() {
    static const int mode = []() {
        const char * env = getenv("GGML_CUDA_I2S_MODE");
        if (!env || !env[0]) {
            return 3;
        }
        const int value = atoi(env);
        if (value < 1 || value > 3) {
            return 3;
        }
        return value;
    }();
    return mode;
}

static __device__ __forceinline__ int i2s_code(const uint8_t * packed_row, const int k) {
    const int group = k / I2S_QK;
    const int rem   = k - group * I2S_QK;
    const int plane = rem / 32;
    const int gp    = rem - plane * 32;
    const uint8_t byte = packed_row[group * 32 + gp];
    return (byte >> (6 - 2 * plane)) & 0x03;
}

template <typename dst_t>
static __global__ void dequantize_i2_s_kernel(const uint8_t * packed, dst_t * y, const int64_t k, const float * scale_ptr) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    static constexpr float map[4] = { -1.0f, 0.0f, 1.0f, 0.0f };
    y[i] = ggml_cuda_cast<dst_t>((*scale_ptr) * map[i2s_code(packed, (int) i)]);
}

void dequantize_row_i2_s_cuda(const void * vx, float * y, int64_t k, cudaStream_t stream) {
    const uint8_t * packed = (const uint8_t *) vx;
    const float * scale_ptr = (const float *) (packed + k / 4);
    const int threads = 256;
    const int blocks  = (int) ((k + threads - 1) / threads);
    dequantize_i2_s_kernel<<<blocks, threads, 0, stream>>>(packed, y, k, scale_ptr);
}

void dequantize_row_i2_s_cuda_f16(const void * vx, half * y, int64_t k, cudaStream_t stream) {
    const uint8_t * packed = (const uint8_t *) vx;
    const float * scale_ptr = (const float *) (packed + k / 4);
    const int threads = 256;
    const int blocks  = (int) ((k + threads - 1) / threads);
    dequantize_i2_s_kernel<<<blocks, threads, 0, stream>>>(packed, y, k, scale_ptr);
}

static __global__ void quantize_i8_s_kernel(
        const float * x, int8_t * q, float * scales, int32_t * sums,
        const int K, const int64_t stride) {
    const int tok = blockIdx.x;
    const float * row = x + (int64_t) tok * stride;
    int8_t * dst = q + (int64_t) tok * K;

    float amax = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        amax = fmaxf(amax, fabsf(row[i]));
    }
    __shared__ float sm_amax[256];
    sm_amax[threadIdx.x] = amax;
    __syncthreads();
    for (int stride_r = blockDim.x / 2; stride_r > 0; stride_r >>= 1) {
        if (threadIdx.x < stride_r) {
            sm_amax[threadIdx.x] = fmaxf(sm_amax[threadIdx.x], sm_amax[threadIdx.x + stride_r]);
        }
        __syncthreads();
    }
    amax = sm_amax[0];
    const float scale = amax > 0.0f ? 127.0f / amax : 0.0f;

    int sum = 0;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        int v = (int) roundf(row[i] * scale);
        v = max(-128, min(127, v));
        dst[i] = (int8_t) v;
        sum += v;
    }
    __shared__ int sm_sum[256];
    sm_sum[threadIdx.x] = sum;
    __syncthreads();
    for (int stride_r = blockDim.x / 2; stride_r > 0; stride_r >>= 1) {
        if (threadIdx.x < stride_r) {
            sm_sum[threadIdx.x] += sm_sum[threadIdx.x + stride_r];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        scales[tok] = scale;
        sums[tok]   = sm_sum[0];
    }
}

static __global__ void i2s_gemv_scalar_kernel(
        const uint8_t * weights, const int8_t * acts, const float * act_scales, const int32_t * act_sums,
        float * dst, const int K, const int M, const int N, const float * ws_ptr) {
    const int row = blockIdx.x;
    const int col = blockIdx.y;
    if (row >= M || col >= N) {
        return;
    }
    const uint8_t * packed_row = weights + (int64_t) row * (K / 4);
    const int8_t  * act        = acts + (int64_t) col * K;

    int acc = 0;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        acc += i2s_code(packed_row, k) * (int) act[k];
    }
    __shared__ int sm[256];
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sm[threadIdx.x] += sm[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float scale = act_scales[col];
        const float post  = scale != 0.0f ? (*ws_ptr) / scale : 0.0f;
        dst[(int64_t) col * M + row] = ((float) sm[0] - (float) act_sums[col]) * post;
    }
}

static __device__ __forceinline__ int pack_i2s_plane(const uint8_t * packed_group, const int plane, const int gp0) {
    const int shift = 6 - 2 * plane;
    int packed = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        packed |= ((packed_group[gp0 + i] >> shift) & 0x03) << (8 * i);
    }
    return packed;
}

static __global__ void i2s_gemv_dp4a_kernel(
        const uint8_t * weights, const int8_t * acts, const float * act_scales, const int32_t * act_sums,
        float * dst, const int K, const int M, const int N, const float * ws_ptr) {
    const int row = blockIdx.x;
    const int col = blockIdx.y;
    if (row >= M || col >= N) {
        return;
    }

    const uint8_t * packed_row = weights + (int64_t) row * (K / 4);
    const int8_t  * act        = acts + (int64_t) col * K;
    const int n_groups = K / I2S_QK;

    int acc = 0;
    for (int g = threadIdx.x; g < n_groups * 32; g += blockDim.x) {
        const int group = g / 32;
        const int slot  = g - group * 32; // 0..31 => plane*8 + sub
        const int plane = slot / 8;
        const int sub   = slot - plane * 8;
        const int gp0   = sub * 4;
        const uint8_t * packed_group = packed_row + group * 32;
        const int codes = pack_i2s_plane(packed_group, plane, gp0);
        const int a     = *((const int *) (act + group * I2S_QK + plane * 32 + gp0));
        acc = __dp4a(codes, a, acc);
    }

    __shared__ int sm[256];
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sm[threadIdx.x] += sm[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float scale = act_scales[col];
        const float post  = scale != 0.0f ? (*ws_ptr) / scale : 0.0f;
        dst[(int64_t) col * M + row] = ((float) sm[0] - (float) act_sums[col]) * post;
    }
}

static constexpr int I2S_TILE_M = 32;
static constexpr int I2S_TILE_N = 8;

static __global__ void i2s_gemm_tiled_kernel(
        const uint8_t * weights, const int8_t * acts, const float * act_scales, const int32_t * act_sums,
        float * dst, const int K, const int M, const int N, const float * ws_ptr) {
    const int row0 = blockIdx.x * I2S_TILE_M;
    const int col0 = blockIdx.y * I2S_TILE_N;
    const int tid  = threadIdx.x;
    const int n_groups = K / I2S_QK;

    __shared__ int8_t sm_act[I2S_TILE_N][I2S_QK];
    int acc[I2S_TILE_N];
#pragma unroll
    for (int n = 0; n < I2S_TILE_N; ++n) {
        acc[n] = 0;
    }

    const int row = row0 + (tid % I2S_TILE_M);
    const uint8_t * packed_row = (row < M) ? weights + (int64_t) row * (K / 4) : nullptr;

    for (int g = 0; g < n_groups; ++g) {
        for (int i = tid; i < I2S_TILE_N * I2S_QK; i += blockDim.x) {
            const int n = i / I2S_QK;
            const int k = i - n * I2S_QK;
            const int col = col0 + n;
            sm_act[n][k] = (col < N) ? acts[(int64_t) col * K + g * I2S_QK + k] : 0;
        }
        __syncthreads();

        if (packed_row) {
            const uint8_t * packed_group = packed_row + g * 32;
            for (int slot = 0; slot < 32; ++slot) {
                const int plane = slot / 8;
                const int sub   = slot - plane * 8;
                const int gp0   = sub * 4;
                const int codes = pack_i2s_plane(packed_group, plane, gp0);
#pragma unroll
                for (int n = 0; n < I2S_TILE_N; ++n) {
                    const int a = *((const int *) &sm_act[n][plane * 32 + gp0]);
                    acc[n] = __dp4a(codes, a, acc[n]);
                }
            }
        }
        __syncthreads();
    }

    if (row < M) {
#pragma unroll
        for (int n = 0; n < I2S_TILE_N; ++n) {
            const int col = col0 + n;
            if (col < N) {
                const float scale = act_scales[col];
                const float post  = scale != 0.0f ? (*ws_ptr) / scale : 0.0f;
                dst[(int64_t) col * M + row] = ((float) acc[n] - (float) act_sums[col]) * post;
            }
        }
    }
}

void ggml_cuda_mul_mat_i2s(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_I2_S || src0->type == GGML_TYPE_CRA5);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ggml_n_dims(src0) == 2);
    GGML_ASSERT(src0->ne[2] == 1 && src0->ne[3] == 1);

    if (src0->type == GGML_TYPE_CRA5) {
        const int64_t k = src0->ne[0], m = src0->ne[1], n = ggml_nrows(src1);
        GGML_ASSERT(k > 0 && k % 128 == 0 && k <= INT32_MAX / 128);
        const int64_t groups = (k + 4) / 5;
        GGML_ASSERT(m > 0 && m <= INT32_MAX / groups && (m * groups) % 4 == 0);
        GGML_ASSERT(n > 0 && n <= 65535 && n * groups * 244 <= INT32_MAX && n * m <= INT32_MAX);
    }
    const int K = (int) src0->ne[0];
    const int M = (int) src0->ne[1];
    const int N = (int) ggml_nrows(src1);
    GGML_ASSERT(src1->ne[0] == K);
    GGML_ASSERT(K % 4 == 0);
    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(src1));
    GGML_ASSERT(ggml_is_contiguous(dst));

    cudaStream_t stream = ctx.stream();
    const uint8_t * weights = (const uint8_t *) src0->data;


    const int64_t stride = src1->nb[1] / sizeof(float);
    ggml_cuda_pool_alloc<int8_t>  acts_q(ctx.pool(), (size_t) N * K);
    ggml_cuda_pool_alloc<float>   act_scales(ctx.pool(), (size_t) N);
    ggml_cuda_pool_alloc<int32_t> act_sums(ctx.pool(), (size_t) N);

    quantize_i8_s_kernel<<<N, 256, 0, stream>>>(
            (const float *) src1->data, acts_q.get(), act_scales.get(), act_sums.get(), K, stride);

    if (src0->type == GGML_TYPE_CRA5) {
        const auto launch = getenv("CRA_FULL_TABLE") ? cra_run<244> : cra_run<124>;
        launch(ctx, weights, acts_q.get(), act_scales.get(), (float *) dst->data, K, M, N);
        return;
    }
    const float * ws_ptr = (const float *) (weights + ((int64_t) K * M) / 4);
    const int mode = ggml_cuda_i2s_mode();
    const dim3 grid_vec(M, N, 1);
    const bool can_dp4a = (K % I2S_QK) == 0;

    if (mode >= 3 && N > 1 && can_dp4a) {
        const dim3 grid_mm((M + I2S_TILE_M - 1) / I2S_TILE_M, (N + I2S_TILE_N - 1) / I2S_TILE_N, 1);
        i2s_gemm_tiled_kernel<<<grid_mm, 128, 0, stream>>>(
                weights, acts_q.get(), act_scales.get(), act_sums.get(),
                (float *) dst->data, K, M, N, ws_ptr);
    } else if (mode >= 2 && can_dp4a) {
        i2s_gemv_dp4a_kernel<<<grid_vec, 256, 0, stream>>>(
                weights, acts_q.get(), act_scales.get(), act_sums.get(),
                (float *) dst->data, K, M, N, ws_ptr);
    } else {
        i2s_gemv_scalar_kernel<<<grid_vec, 256, 0, stream>>>(
                weights, acts_q.get(), act_scales.get(), act_sums.get(),
                (float *) dst->data, K, M, N, ws_ptr);
    }

    if (getenv("GGML_CUDA_I2S_DEBUG")) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        float ws = 0.0f,ascale = 0.0f, dst0[4] = {0,0,0,0}, src10[4] = {0,0,0,0};
        int32_t asum = 0;
        CUDA_CHECK(cudaMemcpy(&ws, ws_ptr, sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&ascale, act_scales.get(), sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&asum, act_sums.get(), sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(dst0, dst->data, sizeof(dst0), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(src10, src1->data, sizeof(src10), cudaMemcpyDeviceToHost));
        fprintf(stderr, "i2s mul %s K=%d M=%d N=%d ws=%g ascale=%g asum=%d src1=[%g %g %g %g] dst=[%g %g %g %g]\n",
                src0->name, K, M, N, ws, ascale, asum, src10[0], src10[1], src10[2], src10[3],
                dst0[0], dst0[1], dst0[2], dst0[3]);

        static bool checked = false;
        if (!checked) {
            checked = true;
            std::vector<uint8_t> w_host((size_t) K * M / 4);
            std::vector<float> x_host((size_t) K);
            std::vector<float> y_gpu((size_t) M);
            CUDA_CHECK(cudaMemcpy(w_host.data(), weights, w_host.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(x_host.data(), src1->data, x_host.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(y_gpu.data(), dst->data, y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));

            float amax = 0.0f;
            for (int k = 0; k < K; ++k) {
                amax = fmaxf(amax, fabsf(x_host[k]));
            }
            const float scale = amax > 0.0f ? 127.0f / amax : 0.0f;
            std::vector<int8_t> q((size_t) K);
            int32_t sum = 0;
            for (int k = 0; k < K; ++k) {
                int v = (int) roundf(x_host[k] * scale);
                v = std::max(-128, std::min(127, v));
                q[k] = (int8_t) v;
                sum += v;
            }
            static const int map[4] = { -1, 0, 1, 0 };
            float max_abs = 0.0f;
            int worst = 0;
            for (int row = 0; row < M; ++row) {
                int acc = 0;
                const uint8_t * packed_row = w_host.data() + (size_t) row * (K / 4);
                for (int k = 0; k < K; ++k) {
                    const int group = k / 128;
                    const int rem = k % 128;
                    const int plane = rem / 32;
                    const int gp = rem % 32;
                    const int code = (packed_row[group * 32 + gp] >> (6 - 2 * plane)) & 3;
                    acc += code * (int) q[k];
                }
                const float y = ((float) acc - (float) sum) * (scale != 0.0f ? ws / scale : 0.0f);
                const float err = fabsf(y - y_gpu[row]);
                if (err > max_abs) {
                    max_abs = err;
                    worst = row;
                }
                if (row < 4) {
                    fprintf(stderr, "  cpu-ref row %d cpu=%g gpu=%g err=%g\n", row, y, y_gpu[row], err);
                }
            }
            fprintf(stderr, "  cpu-ref max_abs_err=%g at row %d cpu_scale=%g cpu_sum=%d\n", max_abs, worst, scale, sum);
            (void) map;
        }
    }
}

// mask: 1 = FFN up/gate, 2 = attention Q/K/V. Other nodes keep normal dispatch.
bool cra_project(ggml_backend_cuda_context & ctx, ggml_tensor * dst, cra_workspace & work, int mask) {
    const auto * w = dst->src[0];
    const auto * x = dst->src[1];
    constexpr int capacity = 32;
    const int64_t width = w->ne[0];
    if (w->type != GGML_TYPE_CRA5 || width <= 0 || width % 128 || width > INT32_MAX / 128 || x->ne[0] != width || x->ne[1] > capacity ||
        x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || x->ne[1] <= 0 ||
        !ggml_is_matrix(x) || !ggml_is_matrix(w) || !ggml_is_matrix(dst) ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(dst) ||
        w->ne[1] != dst->ne[0] || x->ne[1] != dst->ne[1]) {
        return false;
    }
    const int family = strncmp(x->name, "ffn_norm-", 9) == 0 ? 0 :
                       strncmp(x->name, "attn_norm-", 10) == 0 ? 1 : -1;
    if (family < 0 || !(mask & (1 << family))) {
        return false;
    }
    const int m = int(w->ne[1]), n = int(x->ne[1]);
    const int k = int(width), groups = (k + 4) / 5;
    if (w->ne[1] != m || m <= 0 || int64_t(m) * groups > INT32_MAX || (m * groups) % 4 || int64_t(m) * n > INT32_MAX ||
        int64_t(groups) * capacity * 124 > INT32_MAX || (work.groups && work.groups != groups)) {
        return false;
    }

    work.calls[family]++;
    if (!work.table.get()) {
        work.groups = groups;
        work.table.alloc(ctx.pool(), capacity * groups * 124);
        work.scales.alloc(ctx.pool(), capacity);
    }
    // Equality of immutable graph nodes, never equality of recyclable device pointers.
    if (work.input != x) {
        ggml_cuda_pool_alloc<int8_t> q(ctx.pool(), size_t(n) * k);
        ggml_cuda_pool_alloc<int32_t> sums(ctx.pool(), n);
        quantize_i8_s_kernel<<<n, 256, 0, ctx.stream()>>>(
            static_cast<const float *>(x->data), q.get(), work.scales.get(), sums.get(), k, k);
        cra_build_tables<124>(ctx.stream(), q.get(), work.table.get(), k, groups, n);
        work.input = x;
    } else {
        work.hits[family]++;
    }
    const auto * codes = static_cast<const uint8_t *>(w->data);
    cra_apply<124>(ctx.stream(), codes, work.table.get(), work.scales.get(), static_cast<float *>(dst->data),
                   groups, m, n);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

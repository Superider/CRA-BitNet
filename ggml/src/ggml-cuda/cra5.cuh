// CRA5. One table per five activations. Table construction does not access weights.
// Output is signed, so the I2_S zero-point subtraction is already included.
template <int stride> __global__ void cra_tables(const int8_t * acts, short * table, int k, int groups) {
    const int g = blockIdx.x, col = blockIdx.y, index = threadIdx.x;
    if (index >= (stride == 124 ? 122 : 243)) {
        return;
    }
    int sum = 0, pattern = index;
#pragma unroll
    for (int i = 0; i < 5; i++) {
        int pos = g * 5 + i;
        if (pos < k) {
            sum += (pattern % 3 - 1) * int(acts[col * k + pos]);
        }
        pattern /= 3;
    }
    table[(col * groups + g) * stride + index] = short(sum);
}

// The weight path reads a byte as one index. No trit unpacking or weight buffer.
template <int stride>
__global__ void cra_dot(const uint8_t * codes,
                        const short *   table,
                        const float *   scales,
                        float *         dst,
                        int             groups,
                        int             m,
                        const float *   ws) {
    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32, col = blockIdx.y;
    if (row >= m) {
        return;
    }
    int sum = 0;
#pragma unroll 4
    for (int g = lane; g < groups; g += 32) {
        int c   = min(242, int(__ldg(codes + row * groups + g)));
        int idx = stride == 124 ? min(c, 242 - c) : c;
        int v   = __ldg(table + (col * groups + g) * stride + idx);
        sum += stride == 124 && c > 121 ? -v : v;
    }
    for (int d = 16; d; d >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, d);
    }
    if (lane == 0) {
        dst[col * m + row] = float(sum) * (scales[col] != 0 ? *ws / scales[col] : 0.0f);
    }
}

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
    cra_tables<stride><<<dim3(groups, n), stride == 124 ? 128 : 256, 0, ctx.stream()>>>(acts, table.get(), k, groups);
    cra_dot<stride><<<dim3((m + 7) / 8, n), 256, 0, ctx.stream()>>>(
        weights, table.get(), scales, dst, groups, m, reinterpret_cast<const float *>(weights + groups * m));
}

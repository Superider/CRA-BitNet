// CRA5. One table per five activations. Table construction does not access weights.
// Output is signed, so the I2_S zero-point subtraction is already included.
template <int stride, int T = 1> __global__ void cra_tables(const int8_t * acts, short * table, int k, int groups) {
    const int g = blockIdx.x, col = blockIdx.y, index = threadIdx.x;
    if (stride == 124 && T == 1 && (index == 122 || index == 123)) {
        table[(col * groups + g) * stride + index] = 0;
    }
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
    table[(((col / T) * groups + g) * stride + index) * T + col % T] = short(sum);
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

// Single-token CRA5. Each of eight warps updates eight rows per table slice.
static __global__ void cra_decode64(const uint8_t * codes, const short * table, const float * scales,
                                    float * dst, int groups, const float * ws) {
    __shared__ short tile[32 * 124];
    const int row = blockIdx.x * 64 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    int sums[8] = {};
    for (int start = 0; start < groups; start += 32) {
        const int count = min(32, groups - start);
        for (int i = threadIdx.x; i < count * 124; i += 256) {
            // Each symmetric table has two padding entries.
            tile[i] = __ldg(table + start * 124 + i);
        }
        __syncthreads();
        if (lane < count) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int c = min(242, int(__ldg(codes + (row + 8 * r) * groups + start + lane)));
                const int value = tile[lane * 124 + min(c, 242 - c)];
                sums[r] += c > 121 ? -value : value;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        for (int d = 16; d; d >>= 1) {
            sums[r] += __shfl_down_sync(0xffffffff, sums[r], d);
        }
        if (lane == 0) {
            dst[row + 8 * r] = float(sums[r]) * (*scales != 0 ? *ws / *scales : 0.0f);
        }
    }
}

static bool cra_use_decode64(int stride, int m, int n) {
    static const bool enabled = [] {
        const char * s = getenv("CRA_DECODE_TILE");
        return s && s[0] == '6' && s[1] == '4' && !s[2];
    }();
    return enabled && stride == 124 && n == 1 && m >= 64 && m % 64 == 0;
}

// CRA-02B. A warp computes one output row for T prompt tokens. The control
// (packed=false) shares code reads but leaves each token's table separate.
template <int T, bool packed>
__global__ void cra_prompt(const uint8_t * codes, const short * table, const float * scales,
                           float * dst, int groups, int m, const float * ws) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32, col = blockIdx.y * T;
    if (row >= m) {
        return;
    }
    struct alignas(2 * T) Values { short v[T]; };
    int sums[T] = {};
#pragma unroll 2
    for (int g = lane; g < groups; g += 32) {
        const int c = min(242, int(__ldg(codes + row * groups + g)));
        const int index = min(c, 242 - c);
        Values values;
        if (packed) {
            values = reinterpret_cast<const Values *>(table)[(blockIdx.y * groups + g) * 124 + index];
        } else {
#pragma unroll
            for (int j = 0; j < T; ++j) {
                values.v[j] = __ldg(table + ((col + j) * groups + g) * 124 + index);
            }
        }
#pragma unroll
        for (int j = 0; j < T; ++j) {
            sums[j] += c > 121 ? -int(values.v[j]) : int(values.v[j]);
        }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
#pragma unroll
        for (int j = 0; j < T; ++j) {
            sums[j] += __shfl_down_sync(0xffffffff, sums[j], d);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const float s = scales[col + j];
            dst[(col + j) * m + row] = float(sums[j]) * (s != 0 ? *ws / s : 0.0f);
        }
    }
}

// 0 = baseline, -4 = strided control. Never pad the workspace or a partial tile.
static int cra_prompt_width(int n) {
    if (n < 2 || n > 32 || n % 2) {
        return 0;
    }
    static const int mode = [] {
        const char * s = getenv("CRA_PROMPT");
        return s ? atoi(s) : 0;
    }();
    if (mode == -4) {
        return n % 4 ? 0 : -4;
    }
    if (mode == 8 && n % 8 == 0) {
        return 8;
    }
    if ((mode == 8 || mode == 4) && n % 4 == 0) {
        return 4;
    }
    return mode == 8 || mode == 4 || mode == 2 ? 2 : 0;
}

template <int stride>
static void cra_build_tables(cudaStream_t stream, const int8_t * acts, short * table, int k, int groups, int n) {
    const dim3 grid(groups, n);
    const int width = stride == 124 ? cra_prompt_width(n) : 0;
    switch (width) {
        case 8: cra_tables<124, 8><<<grid, 128, 0, stream>>>(acts, table, k, groups); break;
        case 4: cra_tables<124, 4><<<grid, 128, 0, stream>>>(acts, table, k, groups); break;
        case 2: cra_tables<124, 2><<<grid, 128, 0, stream>>>(acts, table, k, groups); break;
        default: cra_tables<stride><<<grid, stride == 124 ? 128 : 256, 0, stream>>>(acts, table, k, groups);
    }
}

template <int stride>
static void cra_apply(cudaStream_t stream, const uint8_t * codes, const short * table, const float * scales,
                      float * dst, int groups, int m, int n) {
    const float * ws = reinterpret_cast<const float *>(codes + groups * m);
    if (cra_use_decode64(stride, m, n)) {
        cra_decode64<<<m / 64, 256, 0, stream>>>(codes, table, scales, dst, groups, ws);
        return;
    }
    const int width = stride == 124 ? cra_prompt_width(n) : 0;
    const dim3 grid((m + 7) / 8, n / (width ? abs(width) : 1));
    switch (width) {
        case 8: cra_prompt<8, true><<<grid, 256, 0, stream>>>(codes, table, scales, dst, groups, m, ws); break;
        case 4: cra_prompt<4, true><<<grid, 256, 0, stream>>>(codes, table, scales, dst, groups, m, ws); break;
        case 2: cra_prompt<2, true><<<grid, 256, 0, stream>>>(codes, table, scales, dst, groups, m, ws); break;
        case -4: cra_prompt<4, false><<<grid, 256, 0, stream>>>(codes, table, scales, dst, groups, m, ws); break;
        default: cra_dot<stride><<<grid, 256, 0, stream>>>(codes, table, scales, dst, groups, m, ws);
    }
}

#pragma once

#include "common.cuh"
#include "convert.cuh"

// BitNet I2_S CUDA kernels.
// Mode is selected with GGML_CUDA_I2S_MODE:
//   1 = scalar correctness GEMV
//   2 = dp4a decode, scalar prefill
//   3 = dp4a decode + tiled prefill (default)

void ggml_cuda_mul_mat_i2s(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

void dequantize_row_i2_s_cuda(const void * vx, float * y, int64_t k, cudaStream_t stream);
void dequantize_row_i2_s_cuda_f16(const void * vx, half * y, int64_t k, cudaStream_t stream);

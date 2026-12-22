# CRA5 v2 format and CUDA execution

The [converter](convert.py) defaults to one pinned GGUF v3 file. [TRA-C3](TRA-C3.md) also supports explicitly verified compatible BitNet I2_S layouts. Both expected SHA-256 digests and byte counts are in [converted.json](results/converted.json). All offsets are relative to the aligned tensor data area. This fork reserves local type 43 for CRA5 and uses the name marker `cra5v002`. Neither identifier implies interoperability with other GGUF readers. Earlier laboratory files that reused type 36 are incompatible.

## Encoding

Each I2_S group stores 128 weights in 32 bytes. Extract bit pairs at shifts 6, 4, 2, 0 across each full 32-byte plane in that order. A digit d in {0,1,2} means weight d - 1. Reject digit 3. Pack each row independently, with its first column in the least significant trit.

```text
c = d0 + 3*d1 + 9*d2 + 27*d3 + 81*d4
row_bytes = ceil(K/5)
tensor_bytes = M * row_bytes + 32
```

Pad the final group with digit 1. Rows of width 2560 and 6912 take 512 and 1383 bytes respectively. Codes 243 to 255 are invalid. Copy the original 32-byte tensor trailer, including its leading FP32 weight scale, and align the next tensor to 32 bytes. Other tensors retain their original bytes. Only offline conversion unpacks and reconstructs the I2_S payload.

## Direct lookup

The [CUDA path](../ggml/src/ggml-cuda/cra5.cuh) shares activation quantization with [I2_S](../ggml/src/ggml-cuda/i2s.cu). For each token and group of five INT8 activations, construct a signed INT16 table of possible dot products. Out-of-row activations contribute zero.

```text
T[c] = sum_i x[i] * (floor(c / 3^i) mod 3 - 1)
T[242 - c] = -T[c]
```

Table construction enumerates patterns independently of model weights. The default stores indices 0 through 121 with a padded stride of 124. Each warp reads packed bytes for one output row, indexes the table with min(c, 242-c), negates for c > 121 and reduces INT32 sums. The final multiplier is the weight scale divided by the activation quantization multiplier, with a zero guard. The comparison implementation stores 243 entries with stride 244.

At K=6912 the symmetric table needs 342,984 bytes per token, about 10.47 MiB for a 32-token batch. This is transient scratch space in addition to the model buffers. The table is rebuilt for each projection and input batch. Smaller weight reads do not guarantee lower latency, particularly when processing many prompt tokens.

For example, weights [-1, 0, 1, 0, 1] give digits [0, 1, 2, 1, 2] and code 210. The kernel reads entry 32 and negates it, obtaining -x0 + x2 + x4. No individual weight is materialized by the dot product.

# CRA-01B integration readiness

CRA and PMA remain independently runnable. This milestone validates a read-only observation interface and an offline sparse edit reference. No model or KV state is shared. No inference-time learning is enabled.

## Reproduce

Use the [Windows build](../README.md) on this branch. With the original model in $m and its converted copy at the default location, run from the checkout root.

```powershell
python -m unittest discover -s cra -v
python cra/check_sites.py $m --gpu 0
python cra/audit.py $pathToPma --cra v0.1.0 --pma 82bc78e100b84ae3c76b71b600746f83ce434692
```

The last command requires a separate local PMA Git checkout containing the named commit and a recent Git with merge-tree --write-tree. It reads committed objects through alternates in a temporary bare repository. Exit 1 indicates conflicts. Neither checkout is merged or fetched. Use --cra HEAD --pma HEAD for current tips.

## Git compatibility

| Snapshot | Commit |
| --- | --- |
| Common ancestor | 390c307752ab78fd8189f359d6954c9ba1be74af |
| CRA v0.1.0 | da488cacde1c9a32df992383ab99be42ae8a6368 |
| PMA committed baseline | 82bc78e100b84ae3c76b71b600746f83ce434692 |

PMA-03A was still in progress and excluded from the simulated merge. Of 20 paths changed on both sides, 12 were identical, one merged automatically (src/models/bitnet.cpp) and seven conflicted.

| Conflict | Resolution for a future integration branch |
| --- | --- |
| CMakeLists.txt | Keep opt-in targets independent. Build each alone and together. |
| README.md | Retain both sets of research instructions under separate paths. |
| ggml/src/ggml.c | Preserve both tensor size rules, including row padding and scale trailers. |
| ggml/src/ggml-cuda/ggml-cuda.cu | Keep CRA5 CUDA dispatch and fusion exclusions. Restrict hybrid CPU routing to I2_S. |
| ggml/src/ggml-cuda/i2s.cu | Share activation quantization. Preserve both the lookup branch and native I2_S kernels. |
| ggml/src/ggml-cuda/mmq.cu and mmvq.cu | Preserve guards against routing either format to unsupported generic kernels. |

Review the automatically merged graph for per-layer placement, squared ReLU and optional plastic state. Keep the existing CPU-only I8 bank guard. CRA5 requires full GPU offload. The old output bank and CRA5 cannot run together unchanged. Keep local type 43 reserved when updating upstream.

## Projection interface

The diagnostic runner installs a read-only ggml scheduler callback only in observe mode. Pair tensors by graph invocation, layer and site. All names carry a hyphen and the zero-based layer index. The observer copies the final FP32 row of each selected tensor before the scheduler can reuse its storage.

| Projection | Input | Output | Widths |
| --- | --- | --- | --- |
| Attention output | attn_sub_norm | attn_out | 2560 to 2560 |
| FFN up | ffn_norm | ffn_up | 2560 to 6912 |
| FFN gate | ffn_norm | ffn_gate | 2560 to 6912 |
| FFN down | ffn_sub_norm | ffn_down | 6912 to 2560 |

On GTX 1060 CUDA0, the 128-token code prefix used four chunks of 32 followed by one decode step, repeated twice. All seven names appeared at each of 30 layers. I2_S and CRA5 agreed exactly on 9,292,800 sampled FP32 values, including repetitions. All four runs (both formats with observation disabled and enabled) agreed on 256,512 recorded logits per run. This covers one prefix and one decode step. Copies synchronize the GPU, so exclude observation from throughput measurements.

## Tile and state ownership

[tiles.py](tiles.py) addresses a logical row and column in a single immutable projection. The caller owns one overlay per slot, layer and projection. Only changed bytes are stored. Reset discards changes. Tests independently unpack edited matrices at both supported widths, checking adjacent weights, padded tails and row restoration. The Python reference does not alter live GPU weights.

For future adapters, own state per sequence and model revision. Reset on explicit session reset, with KV clearing controlled separately for retention tests. Default to disabled and require identical results with a zero adapter. Compare I2_S and CRA5 with memory off first, then repeat with identical enabled adapters and held-out recall and interference tests. Publish the exact tested commits for each pairing. Until then the combined engine is unvalidated.

## Next experiment

Profile unobserved CRA5 prefill and decode separately. FFN up and gate share the named input ffn_norm. Verify the actual activation buffer, scale and lifetime before sharing a table. Check Q/K/V separately. A reused pointer alone cannot identify a graph invocation. Require unchanged logits and measure both prompt and decode times.

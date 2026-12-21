# CRA-03A | Native reversible adapters

This branch accepts a trusted GGUF LoRA for the supported Microsoft BitNet checkpoint. It uses the existing llama.cpp graph path to add a low-rank update to the output of a frozen projection. The same file works on the original I2_S model and the compressed CRA5 model. The base checkpoint hashes remain pinned. Adapter files are supplied separately and are not authenticated by the launcher.

## Running an adapter

Use the [normal build](../README.md). Set `$a` to an appropriate adapter and `$m` to the original GGUF. The prompt below is for the synthetic PMA-03B experiment. An arbitrary adapter will not know that answer.

```powershell
python cra/run.py "What is the value of Willow?" --reuse both --prompt-tile 8 --adapter $a --tokens 8 --verbose
python cra/run.py "What is the value of Willow?" --original --model $m --adapter $a --tokens 8
python cra/bench_adapter.py $a --gpu 0
```

Omit `--adapter` to restore baseline behavior in a new process. The runner uses a single adapter at unit scale for the entire process. There is no identifier-specific file selection, training or model rewrite at inference. The runtime does not import the PMA training repository.

## Boundary between repositories

PMA exports two FP32 tensors under `blk.29.ffn_down.weight` with suffixes `.lora_a` and `.lora_b`. For rank 32, A is 32 by 6912 and B is 2560 by 32 in row-major host memory. GGUF metadata uses bitnet-b1.58, adapter type lora and alpha 32. The delta is B(Ax) at the last down projection. The model loader reported both tensors on CUDA0 with a 1.16 MiB adapter buffer. The original PMA .adapt binary requires conversion.

The diagnostic `keys` mode captures the final row of ffn_sub_norm-29 for offline fitting only. The `survey` mode clears KV between one-line prompts, prints greedy token IDs and hex pieces, and uses no activation callback. Both diagnostic modes accept at most 32 prompt tokens. Normal generation and timing also run without the capture callback.

## Timing

The [paired benchmark](results/adapter-packed8.json) used the unguarded joint rank-32 adapter, a GTX 1060 6 GB on CUDA0, eight host threads, the CRA-02B optimized path, one 128-token code prefix and 32 decode steps. Order was off, on, on, off with a warm-up and a timed repetition per process. The other GPU was running research during the test. CPU contention, clocks and workload variation limit precision.

| Metric | Adapter off | Adapter on | Retained |
| --- | ---: | ---: | ---: |
| Prompt tokens/s | 167.66 | 156.46 | 93.3% |
| Decode tokens/s | 20.63 | 19.53 | 94.6% |

The earlier PMA host callback benchmark used a different harness. This comparison establishes native overhead on this workload only. The runner verifies deterministic replay within each mode. Different trained weights may intentionally change output.

The PMA experiment evaluates the same saved adapter in separate processes with cold prompts. It tests supervised consolidation, not learning directly from a conversation. There is no live update mechanism or automatic pruning in this branch.

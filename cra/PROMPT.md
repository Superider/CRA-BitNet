# CRA-02B | Sharing packed weights across prompt tokens

On a GTX 1060 6 GB, the eight-token kernel processed a fixed 128-token code prompt at **143.65 tokens/s** in the layout sweep, up from 39.74 with CRA-02. The measured speedup is specific to prefill and this device. The checkpoint and single-token kernel are unchanged.

## Run

Build and convert as described in the [README](../README.md). In PowerShell, with `$m` set to the original checkpoint, run the following commands from this checkout.

```powershell
python cra/run.py "Write a Python function that returns the sum of two integers." --reuse both --prompt-tile 8 --tokens 64
python cra/bench_reuse.py $m --prompt-tiles --steps 16
python cra/bench_reuse.py $m --prompt-tiles --short --steps 4 --orders 1
python cra/bench.py $m --long --packed8
```

Both options are opt-in. `--reuse both` shares activation tables across Q/K/V and FFN up/gate within a graph. `--prompt-tile 8` shares each packed weight byte across up to eight input tokens and can be used separately. Defaults remain off for reproducibility. Use a fresh process per setting. Benchmark outputs go to build-cra.

## What changed

[The CUDA kernel](../ggml/src/ggml-cuda/cra5.cuh) assigns one warp to one output row and T input tokens. Each lane reads one code for five ternary weights, computes one symmetric lookup index, then reads T signed 16-bit values at that index. It maintains T independent 32-bit sums and applies each token's original quantization scale. No expanded weight tensor is created.

The control reads four separate tables for each code. The packed layout stores entries in [token block, group, index, token within block] order. This gives each lane a contiguous 16-byte read at T=8. CUDA 12.5 disassembly on SM 6.1 showed LDG.E.128 for eight tokens and LDG.E.64 for four. Table size stays the same.

The dispatcher chooses the largest divisor of the current activation batch from 8, 4, 2 up to the requested width. Odd batches, single-token decode, batches above 32 and the full-table comparison use the original kernel. No tail padding is needed. Some final-layer operations see only one row even during prefill.

## Layout sweep

| Path | Prefill tokens/s | Decode tokens/s | Prompt + 16 steps |
| --- | ---: | ---: | ---: |
| CRA-02 | 39.74 | 18.33 | 4.094 s |
| Four tokens, separate tables | 40.38 | 18.44 | 4.038 s |
| Two tokens, packed | 61.47 | 17.51 | 2.996 s |
| Four tokens, packed | 104.38 | 17.54 | 2.139 s |
| Eight tokens, packed | 143.65 | 17.57 | 1.802 s |

[Raw sweep](results/prompt-long.json). Two orders, forward and reverse. Each used one untimed logit pass then one timed pass. The eight-token prefill observations were 147.23 and 140.24 tokens/s. Sharing reads alone helped little. Packing the lookup entries was essential. Decode measured 4.1% slower in this sweep even though its dispatch did not change. Clocks and system load were uncontrolled.

[Four short prompts](results/prompt-short.json) of 6, 10, 18 and 13 tokens used two-token packing or fallback, never eight-token packing. One order with four decode steps gave 37.74 versus 48.02 prefill tokens/s and 532 versus 476 ms mean total time for CRA-02 versus width limit 8. Each layout matched I2_S exactly on all 2,180,352 recorded logits and 17 greedy choices per long trial and 2,565,120 logits and 20 choices per short trial.

## Paired checkpoint comparison

[Three paired runs](results/prompt-paired.json) using the same 128-token code prompt, 64 decode steps, alternating A/B, B/A, A/B, CUDA0, Windows Release, CUDA 12.5, eight host threads, 4096 context and batch 32. Both formats use one executable. A is the included I2_S CUDA implementation. B combines symmetric CRA5, both table reuses and prompt width 8. Rates pool elapsed time. Loading and warm-up are excluded.

| Metric | I2_S | CRA5 with both optimizations |
| --- | ---: | ---: |
| Prefill tokens/s | 57.34 | 148.42 |
| Decode tokens/s | 15.51 | 17.94 |
| Total | 6.358 s | 4.431 s |
| CUDA model buffer | 498.59 MiB | 399.26 MiB |

The combined path took 30.3% less time on this workload. Each CRA5 correctness pass matched all 8,336,640 recorded logits from the first I2_S pass. All 195 timed greedy decisions matched. This compares the entire CRA5 path against I2_S. The decode difference cannot be attributed to prompt tiling. Repeating one prompt on a single device does not establish performance on other models, long contexts or other GPUs.

The [extended validation report](VALIDATION.md) covers longer inputs and sustained decode.

## Kernel evidence

[Nsight Systems 2024.2.3](results/prompt-profile.json) measured separate 128+8 runs. The total duration of prefill projection dot kernels fell from 2973.0 to 534.7 ms. The new path handled 828 of 840 calls. The other 12 used the single-row fallback. Table construction rose from 115.4 to 144.9 ms. All 1,680 decode calls in each trace used the original dot kernel. These GPU durations exclude unrelated work and are separate from wall-clock timings.

To reproduce the trace, follow [CRA-02 profiling](REUSE.md) with CRA_REUSE fixed at 3 and CRA_PROMPT set to 0 then 8. Use distinct output prefixes. Run `python cra/profile_reuse.py --prompt baseline.sqlite packed8.sqlite` with the two export paths.

## Batch boundaries

The standalone GPU test compares the dispatcher with the original symmetric dot kernel for K=2560 and 6912, all batch sizes 1 through 32, random activation bytes and codes, and a zero activation scale. Each setting matched 67,584 output values. Use a VS 2022 x64 developer PowerShell with CUDA 12.5 on PATH.

```powershell
nvcc -std=c++17 -arch=sm_61 cra/check_prompt.cu -o build-cra/check_prompt.exe
$env:CUDA_VISIBLE_DEVICES = '0'
foreach ($w in -4,2,4,8) {
    $env:CRA_PROMPT = "$w"
    .\build-cra\check_prompt.exe
}
```

The negative width selects the four-token strided control only in the research backend. The Python launcher limits the public option to 0, 2, 4 or 8.

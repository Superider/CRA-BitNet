# CRA-02 | Reusing activation tables

**Decision** Keep reuse opt-in. It helped on the tested 128-token code prompt, especially during decode. Most prefill time is spent consuming the packed weights and lookup tables.

## Reproduction

Use the [Windows build and conversion instructions](../README.md) on this branch. Set $m to the original I2_S checkpoint.

```powershell
python cra/run.py "The capital of France is" --reuse both --gpu 0 --tokens 8
python cra/check_reuse.py --gpu 0
python cra/bench_reuse.py $m --gpu 0
python cra/bench_reuse.py $m --gpu 0 --short --steps 8 --orders 1
```

The CLI accepts off (default), ffn, qkv or both. The original I2_S path is unchanged. The counter check is specific to the serial Pascal execution path. It validates four prompt chunks and two decode steps over two passes for each mode, including fallback to the full table. The timings below exclude diagnostics.

## Results

GeForce GTX 1060 6 GB on CUDA0, CUDA 12.5, SM 6.1, Windows Release build, eight CPU threads, one sequence, 4096-token context, microbatch 32. Same [timing conventions](RESULTS.md) as the original study. The I2_S control ran first. The four CRA5 modes then ran in the listed order and reverse order, each with an untimed correctness pass followed by one timed repetition. Throughput pools elapsed time. Individual timings and generated token IDs are in the [long results](results/reuse-long.json).

| 128-token prompt + 32 steps | Prefill tokens/s | Decode tokens/s | Total ms |
| --- | ---: | ---: | ---: |
| CRA5 off | 39.71 | 17.78 | 5023 |
| FFN only | 39.98 | 17.79 | 5000 |
| Q/K/V only | 40.09 | 18.50 | 4923 |
| Both | 40.36 | 18.63 | 4889 |

Combined reuse increased prefill throughput by 1.6% and decode by 4.7% relative to CRA5 off, cutting total time by 2.7%. The single I2_S control measured 57.87 prefill and 14.60 decode tokens/s. Compare modes within this experiment. Clocks and system load were not controlled, and two observations per mode are insufficient to establish a stable effect size.

On [four short prompts](results/reuse-short.json) with eight decode steps each, mean total latency went from 778 to 752 ms with both enabled. FFN alone was fastest there at 732 ms. The short run used only one order. Every CRA5 trial matched all I2_S reference logits and greedy choices (4,232,448 logits and 33 choices per long trial, 4,617,216 logits and 36 choices per short trial). This is equivalence on five fixed prompts.

## Lifetime and scope

A single graph-local workspace stores the quantized activation scales and symmetric signed lookup table. The graph scheduler checks the actual input tensor identity within the current serial execution. An eligible new input replaces the slot. No table is carried between graph passes. Each projection retains its own weight scale and output. Scratch for the slot is 4,063,360 bytes at capacity (32 rows, 512 groups, stride 124 plus 32 FP32 scales), excluding alignment and temporary quantization buffers.

Only supported 2560-wide contiguous CRA5 projections consuming ffn_norm or attn_norm are eligible. Concurrent stream schedules, other matrix shapes and the full-table path keep ordinary dispatch. The per-pass hit counts were 30 of 60 FFN and 60 of 90 Q/K/V projections. The remaining 60 attention-output and FFN-down projections have different inputs. This reduces quantization and table construction from 210 to 120 calls each. There are still 210 dot products.

## CUDA profiling

Separate Nsight Systems 2024.2.3 CUDA-only traces used 128 prompt tokens and eight decode steps. [Kernel totals](results/reuse-profile.json) omit warm-up and other kernels. Durations below sum GPU execution times, separate from host timings.

| Kernel | Prefill off / both (ms) | Eight decode steps off / both (ms) |
| --- | ---: | ---: |
| Activation quantization | 6.77 / 3.56 | 10.79 / 6.46 |
| Table construction | 167.13 / 107.07 | 12.15 / 8.24 |
| Compressed dot product | 2705.88 / 2711.38 | 165.99 / 169.92 |

The dot product accounted for 94% of baseline prefill time among these three kernels. The next experiment should test whether reusing packed weight reads across prompt tokens can reduce this cost, while preserving the single-token kernel.

To reproduce the traces with nsys on PATH, use a fresh PowerShell session in the repository with CUDA on PATH. Choose unused output names on repeat runs.

```powershell
$env:CUDA_VISIBLE_DEVICES = '0'
$env:CRA_LONG = '1'
$env:OMP_NUM_THREADS = '8'
foreach ($mode in 0,3) {
    $env:CRA_REUSE = "$mode"
    nsys profile --trace=cuda --sample=none --cpuctxsw=none --export=sqlite -o "build-cra/ns$mode" .\build-cra\bin\cra-bitnet.exe bench build-cra/bitnet.cra5 8 1 "build-cra/ns$mode.bin"
}
python cra/profile_reuse.py build-cra/ns0.sqlite build-cra/ns3.sqlite
```

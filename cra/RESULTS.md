# GTX 1060 results

**The compressed path saves 99.33 MiB of CUDA model buffers and improves decode by 9.8% on the 128-token prompt. The same request takes 9.7% longer overall with 64 decode steps.** The additional prompt time outweighs the decode savings for that workload.

## Three paired runs

| Metric | I2_S | CRA5 symmetric |
| --- | ---: | ---: |
| Prompt throughput, tokens/s | 62.25 | 43.29 |
| Decode throughput, tokens/s | 17.00 | 18.65 |
| Prompt including first greedy choice | 2.056 s | 2.957 s |
| Time per decode step | 58.84 ms | 53.61 ms |
| Prompt + 64 steps | 5.822 s | 6.388 s |
| Decode range, tokens/s | 16.41-17.50 | 18.47-18.98 |

The measured prompt penalty is 901 ms and decode saves 5.23 ms per step. If those rates held, the crossover would be about 173 steps after that prompt. This is an extrapolation. Context depth can change both rates.

The executable processed one fixed 128-token code prefix each time, in order A/B, B/A, A/B with A = I2_S. All 195 timed CRA5 greedy decisions matched the baseline (first prediction plus 64 per run). Each CRA5 correctness pass compared 8,336,640 FP32 logits to the first I2_S pass, with zero differences. Repeating one prompt measures timing variability, not task diversity. [Raw long runs](results/long.json)

## Short prompts

| Mode | Prefill tokens/s | Decode tokens/s | Mean prompt + 16 steps |
| --- | ---: | ---: | ---: |
| I2_S, pooled start and end | 43.66 | 16.51 | 1.238 s |
| CRA5 full table | 32.60 | 14.44 | 1.468 s |
| CRA5 symmetric | 39.21 | 18.60 | 1.160 s |

Four fixed prompts of 6, 10, 18 and 13 tokens were repeated three times per process. The symmetric path finished about 6.3% sooner than pooled I2_S here. The full table was slower, which is why the symmetric variant is the default. Each variant matched all 204 timed decisions and all 8,721,408 logits from the untimed baseline pass. The two I2_S runs bookending this test achieved 16.02 and 17.03 decode tokens/s. Treat these as observations on one machine. [Raw short runs](results/short.json)

## Memory

| Item | I2_S | CRA5 |
| --- | ---: | ---: |
| Ternary payload | 521,011,200 bytes | 416,855,040 bytes |
| Whole checkpoint | 1,187,801,280 bytes | 1,083,645,120 bytes |
| CUDA model buffer | 498.59 MiB | 399.26 MiB |
| CUDA KV buffer | 300 MiB | 300 MiB |
| CUDA compute buffer | 642.22 MiB | 642.22 MiB |

The [conversion record](results/converted.json) covers 2,084,044,800 weights in 210 matrices. Model buffers exclude the host-side embedding, KV, compute and transient lookup allocations. These are component sizes, not peak process VRAM. See [table storage](FORMAT.md).

## Method and limitations

Windows x64, GeForce GTX 1060 6 GB, CUDA 12.5, SM 6.1, VS 2022 Release, eight host threads, 4096-token context, one sequence, 32-token batch and microbatch, no mmap, llama-bpe override, all 31/31 layers offloaded including output. I2_S uses mode 3. Both paths use the same build, model graph, prompts and greedy selector. Code and commands are in the [README](../README.md) and [driver](driver.cpp).

Each process runs an untimed correctness pass before timing. The driver clears KV before each prompt, times from pre-tokenized input through the first greedy selection, then times a fixed number of decode calls including greedy selection. It checks timed tokens against the warm-up. Hashing, loading, tokenization, logit file I/O and printing are outside timing. Throughput is total tokens divided by total elapsed time per mode. The harness rejects token mismatches, non-finite logits or differences above 1e-5.

This is a small single-device comparison against the included CUDA I2_S baseline. It does not measure a CPU baseline, general model quality, long-context behavior, server performance or speed on newer GPUs.

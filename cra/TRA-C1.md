# TRA-C1 | Exact computational reuse in CRA5

2026-12-22. Feasibility study on CRA-03A (0e7a9a982). No runtime edits. The existing decoder indexes activation tables with packed bytes. A code repeated at a different input offset generally refers to different activations. Count only reuse at identical offsets within a common input, before applying output scales.

1. Profile the 128+8 CRA5 workload with both reuse paths, prompt width 8, CUDA1, eight CPU threads. Inspect the timed decode projection share separately from clean unprofiled host timings. Keep traces and logs locally under build-cra/tra-c1-01.
2. Census all 210 packed projections. Compare aligned nonoverlapping groups of 1, 2 and 3 bytes across output rows. Report exact duplicates and whole-pattern sign symmetry. Compare local 32 and 256 row blocks, whole projections and pooled projections sharing activation inputs. Preserve leftover bytes on the native path. Verify integer equivalence with seeded synthetic inputs.
3. Estimate the opportunity and cost. A dictionary of two or three codes must beat current lookup work including routing. Model both ideal free distribution and explicit intermediate traffic. Single-code sums already exist in CRA5. Distinguish this from repeated table reads. Use 20 decode tokens/s as a screening target. Advance a proposed layout only with a plausible work and storage budget. These estimates cannot demonstrate speedup.

### C1.1 | Decode profile

Set CUDA_PATH to CUDA 12.5. Run python cra/profile_c1.py PATH_TO_NSYS tra-c1-01/trace02 with Nsight Systems 2024.2.3 and an existing build-cra/tra-c1-01 parent. Five clean repetitions follow warm-up. A separate profiled process repeats one timed round and checks the logit digest. Each output directory must be new.

### C1.2 | Pattern census

Run python cra/census_c1.py tra-c1-01 with NumPy and assertions enabled. The output directory must exist without census.json. The script checks folded and direct sums using random bounded antisymmetric lookup tables, seed 3102. It also checks the counting algorithm against a small independent tuple implementation. All groups align to byte zero. Whole-pattern negation replaces every code c by 242-c.

### C1.3 | Cost model and reproduction

Use the existing Release build and hash-checked CRA5 model. Run the longer control with the same environment as profile_c1.py (CUDA_VISIBLE_DEVICES=1, CRA_LONG=1, OMP_NUM_THREADS=8, GGML_CUDA_I2S_MODE=3, CRA_REUSE=3, CRA_PROMPT=8). Save stdout and stderr as long.stdout and long.stderr in the run directory.

    build-cra/bin/cra-bitnet.exe bench build-cra/bitnet.cra5 32 5 build-cra/tra-c1-01/long.bin
    python cra/budget_c1.py build-cra/tra-c1-01

The budget verifies overlapping warm-up logits byte for byte. It reports per-step clean timings, the source of projection times and SHA-256 of input files. An unavailable trace uses the historical packed8 profile. Use new output paths for every run.

For N occurrences of width W and U distinct patterns after sign folding, count the reusable fraction W(N-U) divided by all packed bytes, including untouched tails. Reversing all trits negates the sum. Count an INT16 signed result per unique pattern, an INT16 index including sign per occurrence, and a separate dictionary per coordinate and row scope. At most 13,824 rows need indexing. A three-code sum is bounded by 1,920 and the maximum row sum by 884,736 before scaling.

| Logical bytes excluding tails | Native | Materialized dictionary |
| --- | ---: | ---: |
| Persistent weights and routing | WN | WU + 2N |
| Operand reads and intermediate writes | 3WN | (3W + 2)U + 4N |

Each code uses a byte and a two-byte table read. The dictionary writes two bytes per distinct sum, then each occurrence reads its index and sum. Ignore metadata, alignment, cache effects and final output stores. These are logical accesses. Physical DRAM traffic and runtime depend on the kernel. Even with one-byte indices in a 32-row block, pairs would need over 62.5% reuse for traffic savings. With two-byte indices they need over 75%. Neither estimate rules out a different fused algorithm.

For sensitivity only, multiply the historical or fresh per-token dot duration by the reusable fraction and subtract it from clean latency. This optimistic scenario assumes proportional dot cost and free distribution. It is neither a measured speed nor a universal upper bound. Single-byte table entries are already computed and excluded from speed estimates.

### Run 01 | 2026-12-22

[Full census](results/tra-c1-01/census.json) | [Budget, timings and raw hashes](results/tra-c1-01/budget.json) | [ZIP inventory](results/tra-c1-01/inventory.json)

Original CRA-03A binary and checkpoint, GTX 1060 6 GB on physical CUDA1, 4096 context, all 31 layers offloaded. The short control and census ran from CRA-03A using temporary output storage while branch access was pending. This independent CRA clone contains the same scripts, model, executable and raw files. The 32-step control ran in the clone. The verified local archive is build-cra/tra-c1-01.zip. Copy it separately when migrating. Model and binary are excluded from the ZIP and Git. Rebuild from the CRA instructions.

The initial Nsight 2024.2.3 attempt failed after clean timing because the Windows trace provider required administrator access. Approval retries timed out. The failed log is retained. The cost model uses [historical CUDA0 packed8](results/prompt-profile.json) with 167.6069 ms over 1,680 dot calls in eight steps. It cannot establish the current CUDA1 bottleneck distribution. No new dictionary kernel ran.

All four CPU tests passed with python -m unittest discover from the cra directory. Use that directory to avoid importing the unrelated top-level convert module. The long and short control warm-ups agreed byte for byte over the first 1,154,304 logits.

## Decision | Keep CRA5 decode

**Do not implement a materialized pair or triple dictionary on this layout.** Arithmetic can remain exact. Too few sums repeat locally to cover the proposed routing cost. The baseline already clears the absolute 20 tokens/s screen. Any improvement must beat a matched CRA5 control.

| CUDA1 control | Clean steps | Mean ms per token | Tokens/s |
| --- | ---: | ---: | ---: |
| 128 + 8 | 5 x 8 | 47.64 | 20.99 |
| 128 + 32 | 5 x 32 | 47.46 | 21.07 |

Same 128-token code prompt, one warm-up per process. These are pooled rates on short requests without clock control. They are unsuitable for comparing other cards or long contexts.

### What can be reused?

The 210 matrices contain 416,855,040 packed bytes. The table reports the fraction of all byte lookups covered by repeated complete patterns at identical activation offsets. The cost ratios include native tails. Each pair represents ten trits, each triple fifteen, including any final zero padding.

| Pattern | Row scope | Exact | Including sign | Logical traffic ratio | Persistent size ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| Pair | 32 | 2.05% | 2.22% | 1.97 | 1.98 |
| Pair | 256 | 3.45% | 4.05% | 1.95 | 1.96 |
| Pair | Projection | 9.36% | 14.02% | 1.81 | 1.86 |
| Pair | Shared inputs | 12.56% | 19.46% | 1.74 | 1.81 |
| Triple | 32 | 1.79% | 1.83% | 1.64 | 1.65 |
| Triple | 256 | 2.54% | 2.62% | 1.63 | 1.64 |
| Triple | Projection | 3.10% | 3.32% | 1.62 | 1.63 |
| Triple | Shared inputs | 3.15% | 3.40% | 1.62 | 1.63 |

Pooling combines Q/K/V or gate/up within the same layer. Attention output and FFN down stay independent. Even at maximum scope 167,831,884 distinct signed representatives remain for 208,389,120 pairs. A further 76,800 bytes stay on the ordinary path. Under the free-distribution scenario the 32-row pair saves 0.46 ms per token and shared inputs save 4.08 ms. Neither accounts for distribution and setup. These estimates combine different cards and are illustrative only.

All 1,367,040 row checks matched using synthetic integer tables across both widths. This verifies the offline sign and summation logic. No expanded weight tensor is needed. It does not validate logits for an unbuilt kernel or establish a throughput improvement.

### Remaining opportunity

Single codes have 61.35% sign-folded reuse within 256 rows. CRA already materializes these values in its symmetric activation table. The open question is whether a warp can read that table more efficiently. Before writing a kernel, measure actual cache traffic and stalls on the target GPU. Compare a fused layout only if profiling shows table access dominates. The census leaves overlapping patterns, row permutations and alternative scheduling untested.

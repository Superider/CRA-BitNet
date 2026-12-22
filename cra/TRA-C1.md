# TRA-C1 | Exact computational reuse in CRA5

2026-12-22. Feasibility study on CRA-03A (0e7a9a982). No runtime edits. The existing decoder indexes activation tables with packed bytes. A code repeated at a different input offset generally refers to different activations. Count only reuse at identical offsets within a common input, before applying output scales.

1. Profile the 128+8 CRA5 workload with both reuse paths, prompt width 8, CUDA1, eight CPU threads. Inspect the timed decode projection share separately from clean unprofiled host timings. Keep traces and logs locally under build-cra/tra-c1-01.
2. Census all 210 packed projections. Compare aligned nonoverlapping groups of 1, 2 and 3 bytes across output rows. Report exact duplicates and whole-pattern sign symmetry. Compare local 32 and 256 row blocks, whole projections and pooled projections sharing activation inputs. Preserve leftover bytes on the native path. Verify integer equivalence with seeded synthetic inputs.
3. Estimate the opportunity and cost. A dictionary of two or three codes must beat current lookup work including routing. Model both ideal free distribution and explicit intermediate traffic. Single-code sums already exist in CRA5. Distinguish this from repeated table reads. Use 20 decode tokens/s as a screening target. Advance a proposed layout only with a plausible work and storage budget. These estimates cannot demonstrate speedup.

### C1.1 | Decode profile

Set CUDA_PATH to CUDA 12.5. Run python cra/profile_c1.py PATH_TO_NSYS tra-c1-01/trace02 with Nsight Systems 2024.2.3 and an existing build-cra/tra-c1-01 parent. Five clean repetitions follow warm-up. A separate profiled process repeats one timed round and checks the logit digest. Each output directory must be new.

### C1.2 | Pattern census

Run python cra/census_c1.py tra-c1-01 with NumPy and assertions enabled. The output directory must exist without census.json. The script checks folded and direct sums using random bounded antisymmetric lookup tables, seed 3102. It also checks the counting algorithm against a small independent tuple implementation. All groups align to byte zero. Whole-pattern negation replaces every code c by 242-c.

# TRA-C2 | Fused computational tiles

## C2.1 | Test the lookup cost first

2026-12-22, codex/tra-c2, runtime unchanged from 0e7a9a982. [TRA-C1](TRA-C1.md) rejected materialized dictionaries. A warp currently reads 32 consecutive codes but uses them to read 32 distinct 248-byte table regions. Test whether staging a tile for multiple output rows warrants implementation.

Use CUDA1 and the actual 210 packed matrices exported by python cra/export_c2.py build-cra/tra-c2-01. Only the local ignored directory holds the payload. Use deterministic synthetic activations, bounded integer tables and fixed unit scales. No model loading, sampling, KV or chat. Compare the production dot kernel against a diagnostic control with identical lookup values replicated every 32 groups. The control restricts addresses to a small hot region. It is valid only on periodic inputs. Request hardware counters on the production kernel using nvprof. If unavailable, report the limitation and use CUDA events for the controlled timing comparison. Avoid inferring DRAM traffic from timing alone.

Require exact output agreement on every row. Alternate launch order over ten paired sweeps after warm-up. If the restricted-address control saves at least 5% in pooled dot time, prototype a fused shared-memory path. Require exact results on nonperiodic inputs and at least 5% faster pooled dot time before proposing integration. Leave production code and the web path unchanged.

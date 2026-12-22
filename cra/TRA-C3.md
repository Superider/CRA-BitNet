# TRA-C3 | Shape-driven CRA5 decode

Base f9a6695e3, local branch codex/tra-c3. [C2](TRA-C2.md) improved isolated projections. Here the primary metric is end-to-end decode on the same binary, same packed bytes and same prompt with the new switch off and on.

## Registered checks

- Keep greedy generation, graph semantics, table reuse, weight scales and prompt kernels unchanged. Opt in only on symmetric single-token CRA5. Select by layout and dimensions. Keep native paths for other batches, full tables and small or partial output tiles.
- Validate unusual projection widths, partial activation groups, row boundaries and zero scales against the original CUDA dot. Exercise an independent synthetic BitNet shape through conversion and full inference. Synthetic tests cover mechanics only.
- Compare CRA5 with and without fused decode on CUDA1, eight host threads, both reuse options, prompt tile 8, one slot. Use the fixed 128+64 code workload with three pairs, alternating first mode. Check a short mixed suite, uneven prompt and 4096 boundary separately. Require identical finite logits and greedy IDs. Report pooled decode and prefill separately. A 5% pooled gain with exact results warrants retaining the option. No automatic default change.
- Eligibility depends on the source encoding. This experiment targets contiguous 2D I2_S projection rows in the supported 128-weight interleave, one FP32 tensor scale and a 32-byte trailer, with a graph and tokenizer this fork can load. Other encodings require their own readers. Hash checks and provenance remain explicit.

## C3.1 | CUDA integration

Set CRA_DECODE_TILE=64 before startup. The symmetric 124-entry stride and a single input vector with complete 64-row blocks select the new kernel. It stages 32 groups in 7,936 bytes of shared memory. Other shapes retain the existing dispatch. Workspace size follows the first eligible input, and a different group count in the same graph falls back to independent table construction. The activation table pads its last two entries with zero to make cooperative reads defined. Exact pointer identity is still required for reuse.

Compile cra/check_c3.cu as described in its header. Set CRA_PROMPT=8, run with argument 1 for CRA_DECODE_TILE=64 and 0 for the off and malformed settings. CUDA1, SM 6.1, seed 3104. Across eleven input widths from 128 to 8192, nine row counts, zero and nonzero scales, full and symmetric tables and multi-token inputs, [enabled](results/tra-c3-01/test-64.txt) matched independent CPU sums for 23,936 fused and 142,384 fallback values. [Off](results/tra-c3-01/test-0.txt) and [invalid](results/tra-c3-01/test-64bad.txt) matched all 166,320 each. The tested 128-element alignment is an input format property.

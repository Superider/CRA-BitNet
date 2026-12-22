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

## C3.2 | Compatible model path

Use the standard build from the README. The default conversion and launch still require the original published digests. For another trusted GGUF, verify its provenance and encoding first. Then use its expected SHA-256 and the digest returned by conversion.

    python cra/convert.py other.gguf build-cra/other.cra5 --source-sha256 SOURCE_DIGEST
    python cra/run.py "Test" --model build-cra/other.cra5 --model-sha256 OUTPUT_DIGEST --decode-tile 64 --gpu 0

A digest identifies bytes. It cannot certify the packing convention. Supported inputs have GGUF v3, default 32-byte alignment, a model name, architecture bitnet or bitnet-b1.58, type 36 I2_S block weights, and F16 or F32 auxiliary tensors. K must be divisible by 128. The packed payload length in bytes must allow an aligned FP32 scale. The underlying BitNet graph and tokenizer must be implemented in this fork. The CLI honors declared pretokenizers and uses the historical llama-bpe fix for GPT2 metadata without one. Context is capped at 4096 or the trained limit if smaller. Pinned evaluation tools, PMA callbacks and the web demonstration retain their existing reference configurations. No claim of support for arbitrary quantizations, alternate scale conventions or all BitNet checkpoints.

The converter rewrites only the model name metadata and directory offsets/types. It preserves other metadata including tokenizer strings. [Reconversion](results/tra-c3-01/conversion.json) exactly reproduced the existing CRA5 SHA-256. The alternate fixture has two layers, width 384, three attention heads, one KV head, FFN width 896 and 14 ternary projections. Its tokenizer comes from the reference. Weights are seeded synthetic data, never trained. See [fixture hashes](results/tra-c3-01/synthetic.json). Six offline tests passed including metadata resizing, fallback selection and incompatible layouts.

## C3.3 | Reproduce the full graph tests

From the root after building, create an empty working folder under build-cra. Run the following with the verified reference GGUF path in $m. Keep generated model files outside Git.

    $r = "build-cra/tra-c3-local"
    New-Item -ItemType Directory $r
    python cra/synthetic_c3.py $m $r > "$r/synthetic.json"
    python cra/bench_c3.py $m $r --gpu 1

Use Python 3.12, NumPy and a shell with UTF-8 output redirection (PowerShell 7). The harness runs the two synthetic and trained four-prompt suites, the primary code prompt and two long prefixes from validate.py. It checks full GPU offload dynamically, compares full warm-up logit file hashes and independently checks argmax IDs. Each separate process warms up and then replays once without writing logits. The C++ driver also checks every timed greedy ID against warm-up. The benchmark uses the historical llama-bpe override for these two fixtures. It accepts only the paired reference and synthetic files. For other models use the general-purpose CLI above.

Run 01 used a fresh Ninja build directory build-c3 and --exe build-c3/bin/cra-bitnet.exe. The raw folder is build-cra/tra-c3-01/paired. An earlier incremental smoke build verified synthetic dispatch and supplied no timings to this study. The paired runs use the clean CMake build with the updated CUDA objects. The helper read the trained model and synthetic artifacts from build-cra.

## C3.4 | Check another model

Run a three-way parity check on a trusted source and its conversion before relying on a new checkpoint. Use a new output folder and a UTF-8 prompt long enough for the requested token prefix.

    "The controller should keep its previous settings after a power failure." | python cra/verify_c3.py other.gguf build-cra/other.cra5 build-cra/other-check --source-sha256 SOURCE_DIGEST --model-sha256 OUTPUT_DIGEST --prefix 8 --steps 8 --gpu 0

The checker uses the selected files' metadata, CLI preprocessing and actual offloaded layer counts. It compares I2_S, standard CRA5 and the requested tiled path. Logit width is inferred from the recorded data, and greedy IDs are checked. This tests the selected prompt only. A model with no eligible single-token projections may pass via fallback. Examine its output row counts before attributing results to a particular kernel. Keep the local output directory private if the prompt contains sensitive material.

Run python cra/archive_c3.py $r to verify all registered warm-up hashes again, record the environment and create a ZIP with the raw logit files and logs. Keep that ZIP local. The script skips model files and executables. The run index contains the archive and per-file digests.

## Run 01 | 2026-12-22

**Decision. Keep 64-row decode opt-in.** All three code-prompt pairs improved. The pooled gain was 15.53%, exceeding the registered 5% criterion. On this device, the independent tiny graph showed negligible change. Performance does not automatically transfer across models.

| Case | Baseline CRA5 decode | Fused decode | Gain | Logits checked |
| --- | ---: | ---: | ---: | ---: |
| [Code 128 + 64](results/tra-c3-01/paired/code.json) | 21.57 | 24.92 | 15.53% | 8,336,640 |
| [Four short prompts, 8 steps each](results/tra-c3-01/paired/mixed.json) | 21.71 | 24.90 | 14.71% | 4,617,216 |
| [Shift notes 1551 + 16](results/tra-c3-01/paired/notes.json) | 20.96 | 24.03 | 14.65% | 2,180,352 |
| [Configuration 3968 + 128](results/tra-c3-01/paired/config.json) | 20.60 | 24.23 | 17.61% | 16,545,024 |
| [Synthetic graph, four prompts](results/tra-c3-01/paired/synthetic.json) | 251.92 | 252.51 | 0.23% | 4,617,216 |

Rates are decode tokens/s from complete forward passes and greedy selection. The printed gain uses unrounded timings. The primary code pair prefill rates were 168.02 and 168.52 tokens/s pooled over three observations per path. This experiment changes single-token work only. Each secondary case had one observation per path. Keep clock variation, workload, hardware and sample size in mind. The last configuration step reached the 4096 context boundary. The 24.23 rate averages all 128 steps.

The matched trained CRA5 paths agreed on 31,679,232 recorded logits and 247 greedy decisions, counting each workload once. The mixed and synthetic suites additionally matched native I2_S. The synthetic model has a separate 4,617,216 logits and 36 decisions in the table. [Independent alternate-checkpoint verifier](results/tra-c3-01/comparison.json) also matched 1,154,304 logits on the synthetic graph with an eight-token prefix. The supplied text was "An unfamiliar two layer BitNet test graph for the generic loader." Its purpose is to exercise the command, not measure accuracy.

[Evidence index](results/tra-c3-01/index.json) records SHA-256 digests for the local archive build-cra/tra-c3-01.zip, 481,636,914 bytes, 73 verified entries. This is a same-disk copy. Back it up separately before migration. No binaries, raw logits or model weights are included in Git.

For the next portability check, use an independently trained compatible checkpoint with different dimensions and tokenizer metadata, then a second GPU architecture. Repeat the matched timings and verify the actual prompts for each model.

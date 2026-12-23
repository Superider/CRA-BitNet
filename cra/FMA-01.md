# FMA-01 | Losing the task with intact history

Base 62a29290f. Diagnostic run on the 4096-token BitNet. Test the current objective, exact binding, use of that binding, and simple arithmetic with the operands supplied. No clocks, retrieval service, training or answer labels in the driver. Question order is fixed. Each branch rolls back its own query before the next one.

## Locked design

First run the original Microsoft I2_S GGUF (CUDA mode 2) then optimized CRA5 (reuse both, prompt 8, decode 64). Two equal-depth streams put the identical LIVE header first. One adds unrelated prose and one adds explicitly marked ARCHIVE records for the same names with conflicting values. Use the same GPU for a given stream across engines. Match prefix token lengths at the bare header, 512, 1536, 3072 and 3968. No context sliding. Record exact token ranges and verify the expected occupied position range. Distinct GPUs and different fillers limit causal claims. Repeat selected conditions across cards if needed.

Measure eight LIVE reads, eight LIVE plus one operations, one active ticket question and four self-contained arithmetic controls at each depth. Score the first signed integer in eight greedy tokens, reporting missing answers separately. A numeric prefix tests answer selection. These probes cannot measure free-form looping or long autonomous work. Count losses versus the short header, gains, archive intrusions and successful calculations conditional on successful reads. These eight bindings share one history. Descriptive counts only.

## KV removal ladder

At 3968, drop the appended KV positions and rerun against the original LIVE prefix. Any discrepancy from the short control needs investigation. Clear the entire cache and probe the same questions with BOS only. Test a second run with 256-token capacity, retaining just the exact LIVE prefix as token IDs outside the cache. Rebuild from those IDs on demand after clearing. Compare normal compact decoding with clearing and re-evaluating the compact sequence before every next token. The latter retains zero KV across steps but still uses temporary attention storage. Measure agreement, cache allocation and query cost. This is a known relevant prefix, an optimistic control. It assumes perfect selection and the archived data never changes the truth. No general KV replacement claim.

Preserve raw bytes, token IDs, counts, latency, launch settings, binary and checkpoint digests. No change to the web service or production decoding paths.

## Instrumented driver

Build cra-bitnet with CUDA. Use the --exe argument if built outside build-c3/bin.
For each engine (native, then c3) run the following pair. Supply --source PATH to the native runs.
The c3 checkpoint is build-cra/bitnet.cra5. Use a new output directory for repeats.

    python cra/fma_run.py ENGINE neutral 0 build-cra/fma01-01
    python cra/fma_run.py ENGINE archive 1 build-cra/fma01-01
    python cra/fma_run.py c3 compact 1 build-cra/fma01-01

The focus command tokenizes each segment separately, uses batches of at most 32 and emits the raw bytes and generated IDs for every branch. The compact arm tokenizes filler during setup but never evaluates it. Timings include the query and rollback or replay, excluding shared prefill, model load and tokenization.

## Analysis

Run python cra/fma_score.py build-cra/fma01-01 cra/results/fma01-01 after the five launches. Use a new destination. The scorer checks hashes and exact input payloads, full GPU placement, context capacity, all stage boundaries, order and question count. It compares each answer to the same question in the short arm. The cursor position and occupied range are checked in the driver. The tests run with python -m unittest test_fma from cra/.

A secondary diagnostic was added after seeing short native replies that began with operands. The equations column counts complete correct x + 1 = y responses at the start of an apply answer, optionally with ms. This never overrides the original first-number score. apply_given_read uses the read column as denominator. archive_reads is an exact match to the requested key's own obsolete value, not a classifier of all interference. Missing means no integer in the emitted bytes.

## Step 1 | Native baseline

The original GGUF ran first on both cards at commit a8ccc0913. All 31 reported layers offloaded. Each run used a 300 MiB GPU KV buffer. Both started at 8/8 correct reads and 1/1 ticket. At 3968 tokens the ticket was still correct with both fillers. Direct reads fell to 2/8 with prose and 0/8 with archive. Neither stream degraded monotonically. Removing just the suffix restored all 21 greedy sequences on each card. Removing everything except BOS lost the ticket and all eight bindings. The four self-contained calculations improved from 2/4 to 4/4 after that clear. The loss is selective even within this tiny task.

## Step 2 | Matched optimized run

All 294 paired greedy sequences matched between native and optimized C3, including the errors. The following numbers apply to both paths. The ticket remained correct across both filled histories.

| Tokens before question | Reads with prose /8 | Reads with archive /8 | Arithmetic with prose /4 | Arithmetic with archive /4 |
| ---: | ---: | ---: | ---: | ---: |
| 93 | 8 | 8 | 2 | 2 |
| 512 | 6 | 7 | 4 | 2 |
| 1536 | 1 | 3 | 0 | 0 |
| 3072 | 4 | 5 | 0 | 0 |
| 3968 | 2 | 0 | 0 | 0 |
| Trim to 93 | 8 | 8 | 2 | 2 |
| Clear to BOS | 0 | 0 | 4 | 4 |

At 3968 the archive stream yielded eight incorrect values with zero exact same-key archive matches. Simple copying from the most recent record cannot explain these errors. The arithmetic-with-retrieval score was already 0/8 at the short baseline, where one complete correct equation appeared. Its floor and the eight-token limit prevent a useful estimate of reasoning loss.

## Step 3 | Remove persistent KV

C3 at 256 context used 18.75 MiB of GPU KV allocation versus 300 MiB at 4096, a 16-fold reduction in that buffer. With the known 93-token brief, normal compact decoding matched all 21 short outputs exactly. Clearing KV and replaying before each token matched all 21 first numbers and 17/21 full token sequences. Average elapsed time per probe rose from 759 ms to 7552 ms (9.95x). Shared setup is excluded. Replay changes batching and execution order. The cause of the four continuation differences was not isolated.

Retain this as a cost control. Per-token replay is too expensive here. Prefer testing a small state rebuilt once per question with temporary decoding KV. The long history was excluded by construction. There is no evidence here for automatic selection, learned retention or eliminating attention scratch space.

[Scores](results/fma01-01/scores.csv) | [630 responses with IDs and bytes](results/fma01-01/answers.csv) | [Run evidence](results/fma01-01/evidence.json) | [Corrections](FMA-02.md)

The text_json column uses JSON string escaping to keep each CSV row on one line, including whitespace. The raw column contains exact hexadecimal bytes.

## Preservation

Use python cra/archive_fma.py build-cra/fma01-01 cra/results/fma01-01 after scoring. Raw inputs, complete engine logs, outputs and run metadata stay in the local ZIP beside the run directory. The utility reads every member back and checks its SHA-256. The public [manifest](results/fma01-01/archive.json) excludes machine paths from engine logs. Only create archives in fresh locations.

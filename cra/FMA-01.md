# FMA-01 | Losing the task with intact history

Base 62a29290f. Diagnostic run on the 4096-token BitNet. Test the current objective, exact binding, use of that binding, and simple arithmetic with the operands supplied. No clocks, retrieval service, training or answer labels in the driver. Question order is fixed. Each branch rolls back its own query before the next one.

## Locked design

First run the original Microsoft I2_S GGUF (CUDA mode 2) then optimized CRA5 (reuse both, prompt 8, decode 64). Two equal-depth streams put the identical LIVE header first. One adds unrelated prose and one adds explicitly marked ARCHIVE records for the same names with conflicting values. Use the same GPU for a given stream across engines. Match prefix token lengths at the bare header, 512, 1536, 3072 and 3968. No context sliding. Record exact token ranges and verify the expected occupied position range. Distinct GPUs and different fillers limit causal claims. Repeat selected conditions across cards if needed.

Measure eight LIVE reads, eight LIVE plus one operations, one active ticket question and four self-contained arithmetic controls at each depth. Score the first signed integer in eight greedy tokens, reporting missing answers separately. A numeric prefix tests answer selection. These probes cannot measure free-form looping or long autonomous work. Count losses versus the short header, gains, archive intrusions and successful calculations conditional on successful reads. These eight bindings share one history. Descriptive counts only.

## KV removal ladder

At 3968, drop the appended KV positions and rerun against the original LIVE prefix. Any discrepancy from the short control needs investigation. Clear the entire cache and probe the same questions with BOS only. Test a second run with 256-token capacity, retaining just the exact LIVE prefix as token IDs outside the cache. Rebuild from those IDs on demand after clearing. Compare normal compact decoding with clearing and re-evaluating the compact sequence before every next token. The latter retains zero KV across steps but still uses temporary attention storage. Measure agreement, cache allocation and query cost. This is a known relevant prefix, an optimistic control. It assumes perfect selection and the archived data never changes the truth. No general KV replacement claim.

Preserve raw bytes, token IDs, counts, latency, launch settings, binary and checkpoint digests. No change to the web service or production decoding paths.
